"""Ring 5 (runtime): Hermes Agent Tool Schemas, Handlers & Session Hooks."""
from __future__ import annotations

import asyncio
import concurrent.futures
import re
import sqlite3
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import AliasChoices, BaseModel, Field, ValidationError

from atlas_memory.runtime.ipc_client import AtlasTransportError, send_uds_payload
from atlas_memory.spec import text as native_json
from atlas_memory.spec.models import DEFAULT_SOCKET_PATH, HERMES_DEFAULT_SESSION, ActionPlan, MemoryRecord
from atlas_memory.spec.text import format_flat_kv
from atlas_memory.substrate.hot_buffer import HermesSessionHook
from atlas_memory.telemetry.logging_sink import log_event
from atlas_memory.telemetry.presentation import format_executive_telemetry_summary

"""
AtlasPluginHooks — hermes plugin lifecycle hooks integration for ATLAS.

Provides AtlasPluginHooks wrapping AtlasMemoryProvider/HermesSessionHook
in a pure-sync contract consumable by Hermes Agent lifecycle events.
"""





class DedicatedAsyncBridge:
    """Wątkowo-bezpieczny most asynchroniczny z wyizolowaną pętlą zdarzeń.

    Eliminuje konflikty krzyżowania pętli (RuntimeError: Task got Future attached to a different loop),
    zapewniając deterministyczny czas wykonania oraz możliwość odłączonego zlecania (fire-and-forget).
    """

    _instance: "DedicatedAsyncBridge" | None = None
    _lock = threading.Lock()

    @classmethod
    def get_instance(cls) -> "DedicatedAsyncBridge":
        with cls._lock:
            if cls._instance is None or cls._instance._closed or cls._instance._thread is None or not cls._instance._thread.is_alive():
                cls._instance = cls()
            return cls._instance

    def __init__(self) -> None:
        self._loop: asyncio.AbstractEventLoop | None = None
        self._ready = threading.Event()
        self._closed = False
        self._last_status: dict[str, Any] = {"dispatched_tasks": 0, "last_task_time": 0.0}
        self._thread = threading.Thread(target=self._runner, name="atlas-async-bridge", daemon=True)
        self._thread.start()
        self._ready.wait(timeout=5.0)

    def _runner(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        self._ready.set()
        try:
            loop.run_forever()
        finally:
            loop.close()

    def run_coroutine(self, coro: Any, timeout: float = 10.0) -> Any:
        """Uruchamia korutynę synchronicznie w izolowanej pętli mostu bez kolizji z pętlą bieżącą."""
        if self._closed or self._loop is None:
            raise RuntimeError("DedicatedAsyncBridge is closed or uninitialized")
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        try:
            return future.result(timeout=timeout)
        except (TimeoutError, concurrent.futures.TimeoutError):
            future.cancel()
            log_event(
                "hermes.plugin_hooks",
                "ERROR",
                "[ASYNC_TASK_TIMEOUT] Coroutine timed out after %.2fs; cancelled task: %r",
                timeout,
                coro,
                fields={
                    "subsystem": "hermes.plugin_hooks",
                    "error_code": "ASYNC_TASK_TIMEOUT",
                    "timeout": timeout,
                    "coroutine": repr(coro),
                },
            )
            raise

    def submit_fire_and_forget(self, coro_or_func: Any) -> bool:
        """Zleca zadanie asynchronicznie w tle (fire-and-forget) z rejestracją telemetrii."""
        if self._closed or self._loop is None:
            return False
        self._last_status["dispatched_tasks"] += 1
        self._last_status["last_task_time"] = time.time()

        def _on_done(fut: Any) -> None:
            try:
                exc = fut.exception()
                if exc:
                    log_event(
                        "hermes.plugin_hooks",
                        "ERROR",
                        "[ASYNC_UNHANDLED_EXCEPTION] Background task failed: %r",
                        exc,
                        fields={
                            "subsystem": "hermes.plugin_hooks",
                            "error_code": "ASYNC_UNHANDLED_EXCEPTION",
                            "error_type": type(exc).__name__,
                            "error_repr": repr(exc),
                        },
                    )
            except (asyncio.InvalidStateError, RuntimeError, OSError, ValueError, TypeError) as e:
                log_event("hermes.plugin_hooks", "ERROR", "Failed to inspect background task: %r", e)

        if asyncio.iscoroutine(coro_or_func):
            future = asyncio.run_coroutine_threadsafe(coro_or_func, self._loop)
            future.add_done_callback(_on_done)
        elif callable(coro_or_func):

            def _wrapped() -> None:
                try:
                    coro_or_func()
                except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                    log_event(
                        "hermes.plugin_hooks",
                        "ERROR",
                        "[ASYNC_UNHANDLED_EXCEPTION] Background callable failed: %r",
                        exc,
                        fields={
                            "subsystem": "hermes.plugin_hooks",
                            "error_code": "ASYNC_UNHANDLED_EXCEPTION",
                            "error_type": type(exc).__name__,
                            "error_repr": repr(exc),
                        },
                    )

            self._loop.call_soon_threadsafe(_wrapped)
        return True

    def shutdown(self) -> None:
        with self._lock:
            self._closed = True
            if self._loop and self._loop.is_running():
                self._loop.call_soon_threadsafe(self._loop.stop)
        if self._thread is not threading.current_thread():
            self._thread.join(timeout=2.0)


def _run_coro_sync(coro: Any, timeout: float = 10.0) -> Any:
    """Helper do bezpiecznego uruchamiania korutyn w synchronicznym kodzie bez konfliktów pętli."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError as exc:
        log_event("hermes.plugin_hooks", "DEBUG", "No active event loop on hook teardown: %s", exc)
        loop = None

    if loop and loop.is_running():
        # Aktywna pętla w procesie -> bezpieczne rzutowanie do dedykowanego mostu wątkowego
        bridge = DedicatedAsyncBridge.get_instance()
        return bridge.run_coroutine(coro, timeout=timeout)
    else:
        # Brak aktywnej pętli w bieżącym wątku -> bezpośrednie uruchomienie
        return asyncio.run(coro)


class AtlasPluginHooks:
    """
    Plugin hooks adapter for ATLAS Memory Provider.
    Delegates session lifecycle events to HermesSessionHook and Provider.
    """

    def __init__(self, provider: Any, session_hook: Any | None = None) -> None:
        self.provider = provider
        self._session_hook = session_hook

    def _extract_context(self, messages: list[dict[str, Any]] | None = None) -> tuple[str, int]:
        """Extracts session_id and turn_count from messages list."""
        if not messages or not isinstance(messages, list):
            return "", 0
        session_id = ""
        if messages:
            session_id = messages[0].get("session_id", "")
        return session_id, len(messages)

    def _get_session_hook(self) -> Any | None:
        if self._session_hook is not None:
            return self._session_hook
        if self.provider is not None:
            # V330-C S2 (F-12b): dożywotni per-provider hook (cache na providerze),
            # nie fresh-instance-per-call — stan sesji musi przetrwać start→end.
            return get_or_create_session_hook(self.provider)
        return None

    def on_session_start(self, session_id: str = "") -> bool:
        """
        Sync watchdog hook triggered at the start of a Hermes session (V106 FIX-C).
        Checks `Path(provider._socket_path).exists()`; if absent, calls `provider._ensure_daemon_running(timeout_s=3.0)`.
        """
        return on_session_start(self.provider, session_id=session_id)

    def on_session_end(
        self,
        messages: list[dict[str, Any]] | None = None,
        trigger_sleep_cycle: bool = True,
        await_completion: bool = True,
    ) -> None:
        """
        Sync hook triggered at the end of a Hermes session.
        Gwarantuje sub-5ms budżet dispatchu przy await_completion=False (fire-and-forget).
        """
        t0 = time.perf_counter()
        session_id, turn_count = self._extract_context(messages)
        log_event(
            "hermes",
            "INFO",
            "AtlasPluginHooks.on_session_end invoked (session_id=%s, turn_count=%d, trigger_sleep_cycle=%s)",
            session_id,
            turn_count,
            trigger_sleep_cycle,
        )

        try:
            hook = self._get_session_hook()
            if hook is not None:
                if trigger_sleep_cycle and not await_completion:
                    # Odłączone zlecenie fire-and-forget (sub-5ms)
                    bridge = DedicatedAsyncBridge.get_instance()
                    coro = hook.on_session_end(
                        session_id=session_id,
                        trigger_sleep_cycle=True,
                    )
                    bridge.submit_fire_and_forget(coro)
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    log_event("hermes", "DEBUG", "on_session_end dispatched sleep consolidation in %.2f ms", elapsed_ms)
                    return None
                else:
                    # Synchroniczne oczekiwanie (np. w testach lub przy braku cyklu snu)
                    stats = _run_coro_sync(
                        hook.on_session_end(
                            session_id=session_id,
                            trigger_sleep_cycle=trigger_sleep_cycle,
                        ),
                        timeout=10.0,
                    )
                    proposed = getattr(stats, "proposed_skills", []) or []
                    log_event("hermes", "INFO", "Sleep cycle executed=%s, proposed_skills=%s", trigger_sleep_cycle, format_flat_kv(proposed))
                    return None
            elif hasattr(self.provider, "on_session_end"):
                if not await_completion:
                    bridge = DedicatedAsyncBridge.get_instance()
                    bridge.submit_fire_and_forget(lambda: self.provider.on_session_end(messages or []))
                else:
                    self.provider.on_session_end(messages or [])
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            log_event("hermes", "ERROR", "Error executing on_session_end in plugin hook: %s", exc)

        return None


def _session_init_via_daemon(sock_path: Path, session_id: str) -> bool:
    """V330-C S2 (F-12b): watchdog dowodzi inicjalizacji sesji na daemonie.

    Wysyła `session_start` RPC do handlea daemona (server.controllers.memory.
    _handle_session_start), który wykonuje idempotentne
    HermesSessionHook.on_session_start (cleanup stale, boundary reset L0/L1,
    prefix guard). Init jest best-effort: awona RPC nie odwraca wyniku watchdoga
    (zdrowie daemona), tylko loguje otwartą pętlę.
    """
    try:
        resp = send_uds_payload(
            sock_path, method="session_start",
            params={"session_id": session_id or "default"}, timeout=5.0,
        )
    except (AtlasTransportError, sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
        log_event("hermes", "WARNING", "on_session_start: session_init RPC failed (loop stays open): %s", exc)
        return False
    ok = resp is not None and str(resp.get("status")) == "ok"
    replay = str(resp.get("replay")) if resp is not None else "?"
    if ok:
        log_event("hermes", "INFO", "on_session_start: session_init proven on daemon (session=%s, replay=%s)", session_id, replay)
    else:
        log_event("hermes", "WARNING", "on_session_start: session_init rejected: %s", format_flat_kv(resp))
    return ok


def _session_init_inprocess(provider: Any, session_id: str) -> bool:
    """V330-C S2 (F-12b): ścieżka in-process — dożywotni HermesSessionHook per provider.

    Tracker trzymany jest na providerze (atlas_provider._atlas_session_hook), więc
    powtarzalne wywołania watchdoga są idempotentne: aktywna sesja ⇒ replay bez
    ponownego resetu granic L0/L1.
    """
    session_tracker = get_or_create_session_hook(provider)
    if session_tracker is None:
        return False
    sid = str(session_id or "").strip() or "default"
    try:
        if sid in getattr(session_tracker, "active_sessions", {}):
            return True  # idempotent replay
        _run_coro_sync(session_tracker.on_session_start(session_id=sid), timeout=10.0)
        return True
    except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
        log_event("hermes", "WARNING", "on_session_start: in-process session_init failed: %s", exc)
        return False


def get_or_create_session_hook(provider: Any) -> Any | None:
    """V330-C S2 (F-12b): dożywotni (per-provider) HermesSessionHook zamiast fresh-per-call.

    Wcześniejszy _get_session_hook konstruował NOWY hook przy każdym wywołaniu, więc
    stan sesji (active_sessions, touched keys) gubił się między startem a końcem.
    Instance cache'owana jest na providerze pod _atlas_session_hook.
    """
    if provider is None:
        return None
    cached = getattr(provider, "_atlas_session_hook", None)
    if cached is not None:
        return cached
    orchestrator = getattr(provider, "_orchestrator", None)
    engine = getattr(orchestrator, "engine", None) if orchestrator is not None else getattr(provider, "engine", None)
    if engine is None or HermesSessionHook is None:
        return None
    hook = HermesSessionHook(engine)
    try:
        provider._atlas_session_hook = hook
    except (AttributeError, TypeError) as exc:
        log_event(
            "hermes.plugin_hooks",
            "WARNING",
            "[HOOK:SESSION_INIT] provider %s nie przyjmuje atrybutu _atlas_session_hook: %r — hook nie zakached",
            type(provider).__name__,
            exc,
        )
    return hook


def on_session_start(provider: Any, session_id: str = "") -> bool:
    """V106 FIX-C: watchdog sprawności daemona + V330-C S2 (F-12b): domknięcie pętli
    inicjalizacji sesji — po socket-checku watchdog dowodzi initu sesji (session_init
    na daemonie albo idempotentny HermesSessionHook.on_session_start in-process)."""
    if provider is None:
        log_event("hermes", "WARNING", "on_session_start called with provider=None")
        return False

    sock_raw = getattr(provider, "_socket_path", None)
    if not sock_raw:
        log_event("hermes", "WARNING", "on_session_start: provider missing _socket_path; fallback to in-process")
        return _session_init_inprocess(provider, session_id)
    sock_path = Path(str(sock_raw)).expanduser()
    if sock_path.exists():
        log_event("hermes", "INFO", "on_session_start: daemon socket healthy at %s (session=%s)", sock_path, session_id)
        _session_init_via_daemon(sock_path, session_id)
        return True
    ensure_fn = getattr(provider, "_ensure_daemon_running", None)
    if callable(ensure_fn):
        ok = bool(ensure_fn(timeout_s=3.0))
        if ok:
            log_event("hermes", "INFO", "on_session_start: daemon auto-bootstrapped at %s (session=%s)", sock_path, session_id)
            _session_init_via_daemon(sock_path, session_id)
        else:
            log_event("hermes", "WARNING", "on_session_start: daemon spawn timeout/fallback after 3.0s at %s (session=%s)", sock_path, session_id)
            _session_init_inprocess(provider, session_id)
        return ok
    log_event("hermes", "WARNING", "on_session_start: provider lacks _ensure_daemon_running; fallback to in-process")
    return _session_init_inprocess(provider, session_id)


def on_session_end(
    provider: Any,
    messages: list[dict[str, Any]] | None = None,
    trigger_sleep_cycle: bool = True,
) -> None:
    """V106 FIX-C: Graceful session end cleanup without sending SIGTERM to the persistent daemon."""
    if provider is None:
        return None
    hooks = AtlasPluginHooks(provider=provider)
    hooks.on_session_end(messages=messages, trigger_sleep_cycle=trigger_sleep_cycle)
    return None








# V216 W2: re-export — implementacja w tool_schemas.py (atlas_provider/test_v189 bez zmian).


def _extract_rpc_error_message(raw_detail: Any) -> str:
    # Boundary parse: JSON-RPC error detail may be a decoded dict or stringified repr.
    if isinstance(raw_detail, dict):
        return str(raw_detail.get("message") or raw_detail)
    raw = str(raw_detail or "")
    if raw.startswith("{") and "message" in raw:
        try:
            parsed = native_json.loads(raw)
        except ValueError as exc:
            # Detail is not strict JSON (legacy python-repr detail): fall back
            # to a bounded regex extraction instead of eval/literal_eval.
            log_event("hermes.plugin_hooks", "DEBUG", "RPC error detail is not JSON: %s", exc)
            parsed = None
        if isinstance(parsed, dict) and parsed.get("message") is not None:
            return str(parsed["message"])
        repr_match = re.search(r"""["']message["']\s*:\s*(?:"((?:[^"\\]|\\.)*)"|'([^']*)')""", raw)
        if repr_match is not None:
            return str(repr_match.group(1) if repr_match.group(1) is not None else repr_match.group(2))
    return raw


def _transport_error_payload(exc: AtlasTransportError, **extra: Any) -> dict[str, Any]:
    raw_detail = getattr(exc, "detail", "") or str(exc)
    out: dict[str, Any] = {
        "status": "error",
        "transport_reason": exc.reason,
        "rpc_error_code": getattr(exc, "code", None),
        "rpc_error_message": _extract_rpc_error_message(raw_detail),
    }
    out.update(extra)
    return out


class AtlasUdsToolHandlers:
    """Object-oriented dispatcher for ATLAS Hermes tools over UDS."""

    def __init__(self, socket_path: Path | str = DEFAULT_SOCKET_PATH) -> None:
        self.sock = Path(socket_path)

    def handle_atlas_recall(self, args: dict[str, Any]) -> dict[str, Any]:
        try:
            m = RecallToolArgs.model_validate(args or {})
        except ValidationError as ve:
            return {
                "status": "error",
                "error_code": "INVALID_ARGUMENT_SCHEMA",
                "message": f"Invalid arguments: {ve}",
            }
        limit = max(1, min(m.limit, 100))
        try:
            res = send_uds_payload(
                self.sock,
                "atlas_recall",
                {"query": m.query, "session_id": m.session_id, "limit": limit, "force": m.force},
            )
            return res if res is not None else {"records": [], "count": 0, "status": "daemon_offline"}
        except AtlasTransportError as e:
            return _transport_error_payload(
                e,
                records=[],
                count=0,
                status="error" if e.reason == "rpc_error" else "daemon_offline",
            )

    def handle_atlas_record_action_outcome(self, args: dict[str, Any]) -> dict[str, Any]:
        """R5-4-T4: closes the active-inference loop via RPC `record_action_outcome`."""
        try:
            m = RecordActionOutcomeToolArgs.model_validate(args or {})
        except ValidationError as ve:
            return {
                "status": "error",
                "error_code": "INVALID_ARGUMENT_SCHEMA",
                "message": f"Invalid arguments: {ve}",
            }
        payload: dict[str, Any] = {
            "plan_id": m.plan_id,
            "observed_outcome": m.observed_outcome,
            "success": m.success,
            "session_id": m.session_id,
        }
        if m.actual_cost is not None:
            payload["actual_cost"] = m.actual_cost
        if m.action is not None:
            payload["action"] = m.action
        try:
            res = send_uds_payload(self.sock, "record_action_outcome", payload)
            return res if res is not None else {"status": "error", "plan_id": m.plan_id}
        except AtlasTransportError as e:
            return _transport_error_payload(e, plan_id=m.plan_id)

    def handle_atlas_epistemic_frontier(self, args: dict[str, Any] | None = None) -> dict[str, Any]:
        """R5-4-T4: reads the open epistemic frontier via RPC `get_epistemic_frontier`."""
        try:
            m = EpistemicFrontierToolArgs.model_validate(args or {})
        except ValidationError as ve:
            return {
                "status": "error",
                "error_code": "INVALID_ARGUMENT_SCHEMA",
                "message": f"Invalid arguments: {ve}",
            }
        payload: dict[str, Any] = {"limit": m.limit}
        if m.target:
            payload["target"] = m.target
        try:
            res = send_uds_payload(self.sock, "get_epistemic_frontier", payload)
            return res if res is not None else {"status": "error", "frontier": [], "open_count": 0}
        except AtlasTransportError as e:
            return _transport_error_payload(e, frontier=[], open_count=0)

    def handle_atlas_remember(self, args: dict[str, Any]) -> dict[str, Any]:
        try:
            m = RememberToolArgs.model_validate(args or {})
        except ValidationError as ve:
            return {
                "status": "error",
                "error_code": "INVALID_ARGUMENT_SCHEMA",
                "message": f"Invalid arguments: {ve}",
            }
        payload = {
            "key": m.key,
            "value": m.value,
            "confidence": m.confidence,
            "reason": m.reason,
            "session_id": m.session_id,
        }
        if m.outcome is not None:
            payload["outcome"] = m.outcome
        if m.task_success is not None:
            payload["task_success"] = m.task_success
        # R5-4-T4: epistemic write contract — forward only when provided,
        # so the legacy atlas_remember wire payload stays byte-identical.
        if m.predicate is not None:
            payload["predicate"] = m.predicate
        if m.premises is not None:
            payload["premises"] = m.premises
        if m.supersedes is not None:
            payload["supersedes"] = m.supersedes
        if m.source_type is not None:
            payload["source_type"] = m.source_type
        if m.metadata is not None:
            payload["metadata"] = m.metadata
        try:
            res = send_uds_payload(
                self.sock,
                "set",
                payload,
            )
            return res if res is not None else {"status": "error", "persisted": False}
        except AtlasTransportError as e:
            return _transport_error_payload(e, persisted=False)

    def handle_commit_observation_uds(self, args: dict[str, Any]) -> dict[str, Any]:
        try:
            m = CommitObservationToolArgs.model_validate(args or {})
        except ValidationError as ve:
            return {
                "status": "error",
                "error_code": "INVALID_ARGUMENT_SCHEMA",
                "message": f"Invalid arguments: {ve}",
            }
        subject = m.subject.strip()
        if not subject:
            return {
                "status": "error",
                "error_code": "INVALID_ARGUMENT_SCHEMA",
                "message": "Subject/key cannot be empty",
                "committed": False,
            }
        payload: dict[str, Any] = {
            "subject": subject,
            "predicate": m.predicate,
            "object": m.object,
            "confidence": m.confidence,
            "session_id": m.session_id,
            "task_success": m.task_success,
        }
        if m.outcome is not None:
            payload["outcome"] = m.outcome
        try:
            res = send_uds_payload(self.sock, "commit_observation", payload)
            return res if res is not None else {"status": "error", "committed": False}
        except AtlasTransportError as e:
            return _transport_error_payload(e, committed=False)

    def handle_atlas_what_if(self, args: dict[str, Any]) -> dict[str, Any]:
        try:
            m = WhatIfToolArgs.model_validate(args or {})
        except ValidationError as ve:
            return {
                "status": "error",
                "error_code": "INVALID_ARGUMENT_SCHEMA",
                "message": f"Invalid arguments: {ve}",
            }
        try:
            res = send_uds_payload(self.sock, "what_if", {"entity": m.entity, "action": m.action, "depth": m.depth})
            return res if res is not None else {"status": "error", "causal_paths": []}
        except AtlasTransportError as e:
            return _transport_error_payload(e, causal_paths=[])

    def handle_atlas_active_sensing(self, args: dict[str, Any]) -> dict[str, Any]:
        try:
            m = ActiveSensingToolArgs.model_validate(args or {})
        except ValidationError as ve:
            return {
                "status": "error",
                "error_code": "INVALID_ARGUMENT_SCHEMA",
                "message": f"Invalid arguments: {ve}",
            }
        payload: dict[str, Any] = {
            "target_entity": m.probe,
            "expected_value": m.expected_value,
            "observed_value": m.observed_value,
        }
        if m.tolerance is not None:
            payload["tolerance"] = m.tolerance
        try:
            res = send_uds_payload(
                self.sock,
                "active_sensing",
                payload,
            )
            return res if res is not None else {"status": "error", "has_error": False}
        except AtlasTransportError as e:
            return _transport_error_payload(e, has_error=False)

    def handle_atlas_stats(self, args: dict[str, Any] | None = None) -> dict[str, Any]:
        try:
            res = send_uds_payload(self.sock, "get_stats", {})
            if res is not None:
                res["executive_summary"] = format_executive_telemetry_summary(res)
                return res
            return {"status": "error", "serving": False}
        except AtlasTransportError as e:
            return _transport_error_payload(e, serving=False)

    def handle_atlas_get(self, args: dict[str, Any]) -> dict[str, Any]:
        try:
            m = GetToolArgs.model_validate(args or {})
        except ValidationError as ve:
            return {
                "status": "error",
                "error_code": "INVALID_ARGUMENT_SCHEMA",
                "message": f"Invalid arguments: {ve}",
            }
        key = m.key.strip()
        try:
            res = send_uds_payload(self.sock, "get", {"key": key})
            return res if res is not None else {"status": "error", "key": key, "state": None}
        except AtlasTransportError as e:
            return _transport_error_payload(e, key=key, state=None)

    def handle_atlas_delete(self, args: dict[str, Any]) -> dict[str, Any]:
        try:
            m = DeleteToolArgs.model_validate(args or {})
        except ValidationError as ve:
            return {
                "status": "error",
                "error_code": "INVALID_ARGUMENT_SCHEMA",
                "message": f"Invalid arguments: {ve}",
            }
        key = m.key.strip()
        reason = "admin_force_delete" if m.force else m.reason
        payload: dict[str, Any] = {"key": key}
        if reason:
            payload["reason"] = reason
        if m.force:
            payload["force"] = True
        try:
            res = send_uds_payload(self.sock, "delete", payload)
            return res if res is not None else {"status": "error", "key": key, "deleted": False, "found": False}
        except AtlasTransportError as e:
            return _transport_error_payload(e, key=key, deleted=False, found=False)

    def handle_atlas_task_feedback(self, args: dict[str, Any]) -> dict[str, Any]:
        try:
            m = TaskFeedbackToolArgs.model_validate(args or {})
        except ValidationError as ve:
            return {
                "status": "error",
                "error_code": "INVALID_ARGUMENT_SCHEMA",
                "message": f"Invalid arguments: {ve}",
            }
        try:
            res = send_uds_payload(self.sock, "task_feedback", {"key": m.key, "task_success": m.task_success, "delta": m.delta})
            return res if res is not None else {"status": "error", "key": m.key, "confidence": 0.0, "task_success": m.task_success}
        except AtlasTransportError as e:
            return _transport_error_payload(e, key=m.key, confidence=0.0, task_success=m.task_success)

    def handle_atlas_verify_chain(self, args: dict[str, Any] | None = None) -> dict[str, Any]:
        args = args or {}
        heal = bool(args.get("heal", False))
        deep = bool(args.get("deep", False))
        try:
            res = send_uds_payload(self.sock, "verify_audit_log", {"heal": heal, "deep": deep}, timeout=20.0)
            return res if res is not None else {"status": "error", "valid": False, "checked_entries": 0}
        except AtlasTransportError as e:
            return _transport_error_payload(e, valid=False, checked_entries=0)

    def handle_atlas_sleep_sync(self, args: dict[str, Any] | None = None) -> dict[str, Any]:
        try:
            m = SleepToolArgs.model_validate(args or {})
        except ValidationError as ve:
            return {
                "status": "error",
                "error_code": "INVALID_ARGUMENT_SCHEMA",
                "message": f"Invalid arguments: {ve}",
            }
        payload: dict[str, Any] = {}
        if m.skills_dir:
            payload["skills_dir"] = m.skills_dir
        if m.min_frequency is not None:
            payload["min_frequency"] = m.min_frequency
        try:
            res = send_uds_payload(self.sock, "trigger_sleep_consolidation", payload, timeout=30.0)
            return (
                res
                if res is not None
                else {
                    "status": "error",
                    "error_code": "INVALID_RPC_RESPONSE",
                    "error": "trigger_sleep_consolidation returned non-dict response",
                    "consolidated_records": None,
                    "pruned_stale_facts": None,
                    "baked_sops_count": None,
                    "baked_sops": [],
                }
            )
        except AtlasTransportError as e:
            return _transport_error_payload(
                e,
                error=str(e),
                consolidated_records=None,
                pruned_stale_facts=None,
                baked_sops_count=None,
                baked_sops=[],
            )

    def handle_atlas_suspend(self, args: dict[str, Any]) -> dict[str, Any]:
        try:
            m = KeyReasonToolArgs.model_validate(args or {})
        except ValidationError as ve:
            return {
                "status": "error",
                "error_code": "INVALID_ARGUMENT_SCHEMA",
                "message": f"Invalid arguments: {ve}",
            }
        key = m.key.strip()
        reason = m.reason if m.reason != "agent_action" else "epoche_suspend"
        try:
            res = send_uds_payload(self.sock, "suspend", {"key": key, "reason": reason})
            return res if res is not None else {"status": "error", "key": key, "found": False}
        except AtlasTransportError as e:
            return _transport_error_payload(e, key=key, found=False)

    def handle_atlas_unseal(self, args: dict[str, Any]) -> dict[str, Any]:
        try:
            m = KeyReasonToolArgs.model_validate(args or {})
        except ValidationError as ve:
            return {
                "status": "error",
                "error_code": "INVALID_ARGUMENT_SCHEMA",
                "message": f"Invalid arguments: {ve}",
            }
        key = m.key.strip()
        reason = m.reason if m.reason != "agent_action" else "unseal"
        try:
            res = send_uds_payload(self.sock, "unseal", {"key": key, "reason": reason})
            return res if res is not None else {"status": "error", "key": key, "found": False}
        except AtlasTransportError as e:
            return _transport_error_payload(e, key=key, found=False)

    def handle_atlas_query_graph(self, args: dict[str, Any]) -> dict[str, Any]:
        try:
            m = QueryGraphToolArgs.model_validate(args or {})
        except ValidationError as ve:
            return {
                "status": "error",
                "error_code": "INVALID_ARGUMENT_SCHEMA",
                "message": f"Invalid arguments: {ve}",
            }
        q = m.query.strip()
        if not q:
            return {
                "status": "error",
                "error_code": "INVALID_ARGUMENT_SCHEMA",
                "message": "Query cannot be empty",
                "rows": [],
            }
        try:
            res = send_uds_payload(self.sock, "query_graph", {"query": q})
            return res if res is not None else {"status": "error", "rows": []}
        except AtlasTransportError as e:
            return _transport_error_payload(e, rows=[])

    def as_dict(self) -> dict[str, Callable]:
        """Returns standard handler mapping for compatibility with tool registries and call sites."""
        return {
            "atlas_recall": self.handle_atlas_recall,
            "atlas_remember": self.handle_atlas_remember,
            "atlas_record_action_outcome": self.handle_atlas_record_action_outcome,
            "atlas_epistemic_frontier": self.handle_atlas_epistemic_frontier,
            "atlas_what_if": self.handle_atlas_what_if,
            "atlas_active_sensing": self.handle_atlas_active_sensing,
            "atlas_stats": self.handle_atlas_stats,
            "atlas_get": self.handle_atlas_get,
            "atlas_delete": self.handle_atlas_delete,
            "atlas_task_feedback": self.handle_atlas_task_feedback,
            "atlas_verify_chain": self.handle_atlas_verify_chain,
            "atlas_sleep_sync": self.handle_atlas_sleep_sync,
            "atlas_suspend": self.handle_atlas_suspend,
            "atlas_unseal": self.handle_atlas_unseal,
            "commit_observation": self.handle_commit_observation_uds,
            "atlas_query_graph": self.handle_atlas_query_graph,
        }

    def __getitem__(self, item: str) -> Callable:
        handlers = self.as_dict()
        if item in handlers:
            return handlers[item]
        raise KeyError(item)

    def __contains__(self, item: Any) -> bool:
        return item in self.as_dict()


def create_uds_tool_handlers(socket_path: Path | str = DEFAULT_SOCKET_PATH) -> dict[str, Callable]:
    """Tworzy handlery narzędzi komunikujące się bezpośrednio z daemonem ATLAS przez UDS."""
    return AtlasUdsToolHandlers(socket_path).as_dict()


class RecallToolArgs(BaseModel):
    query: str = ""
    session_id: str = HERMES_DEFAULT_SESSION
    limit: int = 15
    force: bool = False

class RecordActionOutcomeToolArgs(BaseModel):
    plan_id: str = ""
    observed_outcome: str = ""
    success: bool = False
    actual_cost: float | None = None
    action: str | None = None
    session_id: str = HERMES_DEFAULT_SESSION


class EpistemicFrontierToolArgs(BaseModel):
    limit: int = Field(default=20, ge=1, le=500)
    target: str = ""


class RememberToolArgs(BaseModel):
    key: str = Field(default="", validation_alias=AliasChoices("key", "subject", "name"))
    value: str = Field(default="", validation_alias=AliasChoices("value", "object", "content"))
    confidence: float = 1.0
    reason: str = "agent_explicit"
    session_id: str = HERMES_DEFAULT_SESSION
    outcome: str | None = None
    task_success: bool | None = None
    # R5-4-T4: full epistemic write contract (all optional; legacy payload unchanged).
    predicate: str | None = None
    premises: list[str] | None = None
    supersedes: str | None = None
    source_type: str | None = None
    metadata: dict[str, Any] | None = None

class WhatIfToolArgs(BaseModel):
    entity: str = Field(default="", validation_alias=AliasChoices("entity", "target"))
    action: str = "simulate"
    depth: int = 2

class ActiveSensingToolArgs(BaseModel):
    probe: str = Field(default="", validation_alias=AliasChoices("probe", "target_entity"))
    expected_value: str = ""
    observed_value: str = ""
    tolerance: float | None = None

class TaskFeedbackToolArgs(BaseModel):
    key: str = ""
    task_success: bool = True
    delta: float = 0.05

class SleepToolArgs(BaseModel):
    skills_dir: str | None = None
    min_frequency: int | None = None

class CommitObservationToolArgs(BaseModel):
    subject: str = Field(default="", validation_alias=AliasChoices("subject", "key"))
    predicate: str = "observation"
    object: str = Field(default="", validation_alias=AliasChoices("object", "value"))
    confidence: float = 1.0
    session_id: str = HERMES_DEFAULT_SESSION
    task_success: bool = False
    outcome: Any | None = None

class GetToolArgs(BaseModel):
    key: str = ""

class DeleteToolArgs(BaseModel):
    key: str = ""
    force: bool = Field(default=False, validation_alias=AliasChoices("force", "admin_override"))
    reason: str = "agent_delete"

class KeyReasonToolArgs(BaseModel):
    key: str = ""
    reason: str = "agent_action"


class QueryGraphToolArgs(BaseModel):
    query: str = Field(default="", validation_alias=AliasChoices("query", "cypher"))

ATLAS_RECALL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "atlas_recall",
        "description": "Odpytuje pamięć ATLAS (LadybugDB Knowledge Graph, USearch wektory, Verified KV) o powiązane fakty, relacje i stan.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Semantyczne zapytanie do pamięci ATLAS"},
                "session_id": {"type": "string", "description": "Identyfikator sesji (opcjonalny)", "default": HERMES_DEFAULT_SESSION},
                "limit": {"type": "integer", "description": "Maksymalna liczba rekordów do zwrócenia (domyślnie 15)", "default": 15},
            },
            "required": ["query"],
        },
    },
}

ATLAS_REMEMBER_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "atlas_remember",
        "description": "Zapisuje fakt, regułę lub zmienną stanu do pamięci ATLAS z łańcuchem audytu SHA-256.",
        "parameters": {
            "type": "object",
            "properties": {
                "key": {"type": "string", "description": "Klucz zmiennej stanu lub podmiot faktu (np. 'user:preference:language')"},
                "value": {"type": "string", "description": "Wartość lub treść faktu"},
                "confidence": {"type": "number", "description": "Współczynnik pewności faktu (0.0 do 1.0)", "default": 1.0},
                "reason": {"type": "string", "description": "Uzasadnienie zapisu lub źródło", "default": "agent_explicit"},
                "predicate": {"type": "string", "description": "Relacja lub predykat faktu"},
                "premises": {"type": "array", "items": {"type": "string"}, "description": "Klucze faktów, na których opiera się zapis"},
                "supersedes": {"type": "string", "description": "Klucz faktu zastępowanego"},
                "source_type": {"type": "string", "description": "Typ/pochodzenie źródła faktu"},
                "metadata": {"type": "object", "description": "Dodatkowe metadane epistemiczne"},
            },
            "required": ["key", "value"],
        },
    },
}

ATLAS_RECORD_ACTION_OUTCOME_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "atlas_record_action_outcome",
        "description": "Rejestruje zaobserwowany wynik działania i zamyka pętlę aktywnej inferencji ATLAS.",
        "parameters": {
            "type": "object",
            "properties": {
                "plan_id": {"type": "string", "description": "Identyfikator planu działania"},
                "observed_outcome": {"type": "string", "description": "Zaobserwowany rezultat działania"},
                "success": {"type": "boolean", "description": "Czy działanie zakończyło się sukcesem"},
                "actual_cost": {"type": "number", "description": "Rzeczywisty koszt działania"},
                "action": {"type": "string", "description": "Wykonana akcja"},
                "session_id": {"type": "string", "description": "Identyfikator sesji", "default": HERMES_DEFAULT_SESSION},
            },
            "required": ["plan_id", "observed_outcome", "success"],
        },
    },
}

ATLAS_EPISTEMIC_FRONTIER_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "atlas_epistemic_frontier",
        "description": "Zwraca otwarte pytania epistemiczne i rekomendacje informacji najbardziej wartościowej do pozyskania.",
        "parameters": {
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "minimum": 1, "maximum": 500, "default": 20, "description": "Maksymalna liczba zapytań epistemicznych"},
                "target": {"type": "string", "description": "Opcjonalny cel rankingu informacji"},
            },
        },
    },
}

ATLAS_WHAT_IF_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "atlas_what_if",
        "description": "Symuluje skutki przyczynowo-skutkowe planowanej akcji w grafie zależności LadybugDB (What-If Reasoning & CPoF).",
        "parameters": {
            "type": "object",
            "properties": {
                "entity": {"type": "string", "description": "Encja wyjściowa poddawana analizie (np. 'DatabaseCluster', 'AuthService')"},
                "action": {"type": "string", "description": "Symulowana akcja (np. 'restart_service', 'delete_cache', 'modify_schema')"},
                "depth": {"type": "integer", "description": "Maksymalna głębokość grafu (domyślnie 2 hopy)", "default": 2},
            },
            "required": ["entity", "action"],
        },
    },
}

ATLAS_ACTIVE_SENSING_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "atlas_active_sensing",
        "description": "Weryfikuje oczekiwany stan środowiska i wykrywa anomalie (Predictive Coding / Prediction Error).",
        "parameters": {
            "type": "object",
            "properties": {
                "probe": {"type": "string", "description": "Badany parametr lub encja (np. 'database_port', 'api_endpoint_status')"},
                "expected_value": {"type": "string", "description": "Oczekiwana wartość w normalnych warunkach (np. '5432', '200_OK')"},
                "observed_value": {"type": "string", "description": "Rzeczywista zaobserwowana wartość (np. '5433', '500_ERROR')"},
                "tolerance": {"type": "number", "description": "Dopuszczalna tolerancja numeryczna (brak błędu gdy |obs - exp| <= tolerance)"},
            },
            "required": ["probe", "observed_value"],
        },
    },
}

ATLAS_STATS_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "atlas_stats",
        "description": "Zwraca status daemona ATLAS, liczbę rekordów w KV, stan grafu LadybugDB i telemetrię.",
        "parameters": {
            "type": "object",
            "properties": {},
        },
    },
}

ATLAS_GET_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "atlas_get",
        "description": "Pobiera stan lub wartość faktu bezpośrednio z Verified KV Store ATLAS po dokładnym kluczu (szybki dostęp O(1)).",
        "parameters": {
            "type": "object",
            "properties": {
                "key": {"type": "string", "description": "Dokładny klucz stanu lub faktu do pobrania z Verified KV Store"},
            },
            "required": ["key"],
        },
    },
}

ATLAS_DELETE_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "atlas_delete",
        "description": "Usuwa zmienną stanu lub fakt z pamięci ATLAS w Verified KV Store (atomowe usunięcie z łańcuchem audytu).",
        "parameters": {
            "type": "object",
            "properties": {
                "key": {"type": "string", "description": "Klucz zmiennej stanu lub faktu do usunięcia"},
                "reason": {"type": "string", "description": "Uzasadnienie usunięcia wpisu z pamięci"},
                "force": {"type": "boolean", "description": "Wymuszenie administracyjne dla kluczy chronionych (reason='admin_force_delete')", "default": False},
            },
            "required": ["key"],
        },
    },
}

ATLAS_TASK_FEEDBACK_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "atlas_task_feedback",
        "description": "Zgłasza informację zwrotną o wyniku zadania dla rekordu pamięci, podbijając confidence i adaptując online wagi L0-TTT.",
        "parameters": {
            "type": "object",
            "properties": {
                "key": {"type": "string", "description": "Klucz rekordu pamięci, którego dotyczy wynik zadania"},
                "task_success": {"type": "boolean", "description": "Czy zadanie powiązane z tym faktem zakończyło się sukcesem (True/False)"},
                "delta": {"type": "number", "description": "Wartość zmiany współczynnika confidence (domyślnie 0.05)", "default": 0.05},
            },
            "required": ["key", "task_success"],
        },
    },
}

ATLAS_VERIFY_CHAIN_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "atlas_verify_chain",
        "description": "Weryfikuje nienaruszalność kryptograficznego łańcucha audytu SHA-256 w magazynie pamięci ATLAS.",
        "parameters": {
            "type": "object",
            "properties": {
                "heal": {"type": "boolean", "description": "Czy automatycznie naprawić przerwany łańcuch audytu (domyślnie false)", "default": False},
                "deep": {"type": "boolean", "description": "Czy przeprowadzić głęboką weryfikację hashy wartości (domyślnie false)", "default": False},
            },
        },
    },
}

ATLAS_SLEEP_SYNC_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "atlas_sleep_sync",
        "description": "Wymusza natychmiastową procedurę konsolidacji snu L3, Salience GC i destylację procedur SOP.",
        "parameters": {
            "type": "object",
            "properties": {
                "skills_dir": {"type": "string", "description": "Opcjonalna ścieżka do katalogu zapisu wygenerowanych procedur SOP"},
                "min_frequency": {"type": "integer", "description": "Minimalna częstotliwość wystąpienia sekwencji do skompilowania jako SOP (domyślnie 1)", "default": 1},
            },
        },
    },
}

ATLAS_SUSPEND_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "atlas_suspend",
        "description": "Zawiesza sąd poznawczy (Epoché) nad kluczem pamięci ATLAS, wykluczając go z retrievalu bez fizycznego usuwania.",
        "parameters": {
            "type": "object",
            "properties": {
                "key": {"type": "string", "description": "Klucz zmiennej stanu lub encji do zawieszenia"},
                "reason": {"type": "string", "description": "Uzasadnienie zawieszenia sądu epistemicznego (domyślnie 'epoche_suspend')", "default": "epoche_suspend"},
            },
            "required": ["key"],
        },
    },
}

ATLAS_UNSEAL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "atlas_unseal",
        "description": "Odwiesza sąd poznawczy nad kluczem pamięci ATLAS, przywracając status 'active' i pełną widoczność w retrievalu.",
        "parameters": {
            "type": "object",
            "properties": {
                "key": {"type": "string", "description": "Klucz zmiennej stanu lub encji do odwieszenia"},
                "reason": {"type": "string", "description": "Uzasadnienie odwieszenia sądu epistemicznego (domyślnie 'unseal')", "default": "unseal"},
            },
            "required": ["key"],
        },
    },
}

COMMIT_OBSERVATION_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "commit_observation",
        "description": "Zapisuje ustrukturyzowaną obserwację EAV (podmiot, predykat, wartość) przez EpistemicWritePath z audytem SHA-256.",
        "parameters": {
            "type": "object",
            "properties": {
                "subject": {"type": "string", "description": "Podmiot lub klucz obserwacji (alias: key)"},
                "predicate": {"type": "string", "description": "Relacja / predykat obserwacji (domyślnie 'observation')", "default": "observation"},
                "object": {"type": "string", "description": "Zaobserwowana wartość lub obiekt (alias: value)"},
                "confidence": {"type": "number", "description": "Pewność obserwacji w [0.0, 1.0]", "default": 1.0},
                "session_id": {"type": "string", "description": "Identyfikator sesji", "default": HERMES_DEFAULT_SESSION},
                "task_success": {"type": "boolean", "description": "Czy obserwacja dotyczy zakończonego zadania", "default": False},
            },
            "required": ["subject", "object"],
        },
    },
}

ATLAS_QUERY_GRAPH_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "atlas_query_graph",
        "description": (
            "Odpytuje graf wiedzy LadybugDB zapytaniem Cypher (READ-ONLY) w celu inspekcji encji i relacji. "
            "Schemat: węzły `Entity(name)`, `Passage(passage_id, source_key, text)`; "
            "krawędzie `RELATION(predicate, confidence)` między Entity, `CONTAINS` (Passage->Entity), `SYNONYM` (Entity->Entity). "
            "UWAGA: funkcja Neo4j `TYPE(r)` nie istnieje w LadybugDB — używaj właściwości `r.predicate` (np. `MATCH (a:Entity)-[r:RELATION]->(b:Entity) RETURN a.name, r.predicate, b.name, r.confidence LIMIT 20`)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": (
                        "Zapytanie Cypher (READ-ONLY) zgodne ze schematem LadybugDB: "
                        "tabele Entity(name), Passage(passage_id, source_key, text), "
                        "krawędzie RELATION(predicate, confidence), CONTAINS, SYNONYM; bez TYPE(r)."
                    ),
                },
            },
            "required": ["query"],
        },
    },
}

ATLAS_TOOL_SCHEMAS: list[dict[str, Any]] = [
    ATLAS_RECALL_SCHEMA,
    ATLAS_REMEMBER_SCHEMA,
    ATLAS_RECORD_ACTION_OUTCOME_SCHEMA,
    ATLAS_EPISTEMIC_FRONTIER_SCHEMA,
    ATLAS_WHAT_IF_SCHEMA,
    ATLAS_ACTIVE_SENSING_SCHEMA,
    ATLAS_STATS_SCHEMA,
    ATLAS_GET_SCHEMA,
    ATLAS_DELETE_SCHEMA,
    ATLAS_TASK_FEEDBACK_SCHEMA,
    ATLAS_VERIFY_CHAIN_SCHEMA,
    ATLAS_SLEEP_SYNC_SCHEMA,
    ATLAS_SUSPEND_SCHEMA,
    ATLAS_UNSEAL_SCHEMA,
    COMMIT_OBSERVATION_TOOL_SCHEMA,
    ATLAS_QUERY_GRAPH_SCHEMA,
]

# Canonical tool schema aliases
SEARCH_MEMORY_SCHEMA = ATLAS_RECALL_SCHEMA
COMMIT_OBSERVATION_SCHEMA = COMMIT_OBSERVATION_TOOL_SCHEMA


class HermesInProcessToolHandlers:
    """In-process tool handlers bound to a memory engine instance."""

    def __init__(self, memory_engine: Any) -> None:
        self.memory_engine = memory_engine

    async def handle_search_memory(self, args: dict[str, Any]) -> dict[str, Any]:
        query = args.get("query", "")
        entities = args.get("entities", [])
        result = await self.memory_engine.recall(query=query, active_entities=entities)
        return {
            "semantic_matches": [h.to_dict() if hasattr(h, "to_dict") else h for h in result.get("semantic_context", [])],
            "graph_topology": result.get("graph_topology", {}),
            "verified_state": result.get("verified_state", {}),
            "latency_ms": result.get("retrieval_latency_ms", 0.0),
        }

    async def handle_commit_observation(self, args: dict[str, Any]) -> dict[str, Any]:
        task_success = args.get("task_success", False)
        outcome = args.get("outcome")
        raw_meta: dict[str, Any] = args.get("metadata") or {}
        meta: dict[str, Any] = dict(raw_meta)
        if task_success:
            meta["task_success"] = task_success
        if outcome:
            meta["outcome"] = outcome

        record = MemoryRecord(
            subject=args.get("subject", args.get("key", "")),
            predicate=args.get("predicate", "state_value"),
            object=str(args.get("object", args.get("value", ""))),
            confidence=float(args.get("confidence", 1.0)),
            is_state_variable=bool(args.get("is_state_variable", False)),
            metadata=meta,
        )
        await self.memory_engine.commit_observation(record)
        if hasattr(self.memory_engine, "record_mental_transition"):
            try:
                action = ActionPlan(
                    name=f"observe:{record.predicate}",
                    parameters={"subject": record.subject, "object": record.object},
                )
                session_id = args.get("session_id", HERMES_DEFAULT_SESSION)
                self.memory_engine.record_mental_transition(action, session_id=session_id)
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                log_event("hermes", "DEBUG", "Tools commit_observation record_mental_transition error: %s", exc)
        return {
            "status": "queued_for_validation",
            "subject": record.subject,
            "task_success": task_success,
            "outcome": outcome,
        }

    def as_dict(self) -> dict[str, Callable]:
        return {
            "search_memory": self.handle_search_memory,
            "commit_observation": self.handle_commit_observation,
        }

    def __getitem__(self, item: str) -> Callable:
        handlers = self.as_dict()
        if item in handlers:
            return handlers[item]
        raise KeyError(item)

    def __contains__(self, item: Any) -> bool:
        return item in self.as_dict()


def create_hermes_tool_handlers(memory_engine: Any) -> dict[str, Callable]:
    """In-process handlers bound to engine instance."""
    return HermesInProcessToolHandlers(memory_engine).as_dict()


class AtlasToolRegistry:
    """Rejestrator narzędzi pamięciowych ATLAS w środowisku Hermesa."""

    SCHEMA_MAP: dict[str, dict[str, Any]] = {
        "atlas_recall": ATLAS_RECALL_SCHEMA,
        "atlas_remember": ATLAS_REMEMBER_SCHEMA,
        "atlas_record_action_outcome": ATLAS_RECORD_ACTION_OUTCOME_SCHEMA,
        "atlas_epistemic_frontier": ATLAS_EPISTEMIC_FRONTIER_SCHEMA,
        "atlas_what_if": ATLAS_WHAT_IF_SCHEMA,
        "atlas_active_sensing": ATLAS_ACTIVE_SENSING_SCHEMA,
        "atlas_stats": ATLAS_STATS_SCHEMA,
        "atlas_get": ATLAS_GET_SCHEMA,
        "atlas_delete": ATLAS_DELETE_SCHEMA,
        "atlas_task_feedback": ATLAS_TASK_FEEDBACK_SCHEMA,
        "atlas_verify_chain": ATLAS_VERIFY_CHAIN_SCHEMA,
        "atlas_sleep_sync": ATLAS_SLEEP_SYNC_SCHEMA,
        "atlas_suspend": ATLAS_SUSPEND_SCHEMA,
        "atlas_unseal": ATLAS_UNSEAL_SCHEMA,
        "commit_observation": COMMIT_OBSERVATION_TOOL_SCHEMA,
        "atlas_query_graph": ATLAS_QUERY_GRAPH_SCHEMA,
    }

    @classmethod
    def register_memory_tools(
        cls,
        registry: Any,
        memory_engine: Any = None,
        socket_path: (Path | str) | None = None,
    ) -> None:
        """Rejestruje pełny zestaw 16 narzędzi ATLAS w rejestrze narzędzi Hermesa przez UDS."""
        sock = socket_path or DEFAULT_SOCKET_PATH
        handlers = AtlasUdsToolHandlers(sock).as_dict()
        if hasattr(registry, "register"):
            for tool_name, schema in cls.SCHEMA_MAP.items():
                if tool_name in handlers:
                    registry.register(
                        name=tool_name,
                        toolset="memory",
                        schema=schema,
                        is_async=False,
                    )(handlers[tool_name])

    @classmethod
    def register_hermes_memory_tools(cls, registry: Any, memory_engine: Any) -> None:
        """In-process registration (UDS-bypass dla shim testowych)."""
        handlers = HermesInProcessToolHandlers(memory_engine).as_dict()
        if not hasattr(registry, "register"):
            return
        # V163: twarde mapowanie schematów (no alias placeholders).
        # In-process API bazuje na tych samych schematach co UDS — różni się
        # tylko transportem; typ w rejestrze (is_async=True) sygnalizuje
        # konieczność await w dispatchu.
        for tool_name, schema, handler in (
            ("search_memory", ATLAS_RECALL_SCHEMA, handlers["search_memory"]),
            ("commit_observation", ATLAS_REMEMBER_SCHEMA, handlers["commit_observation"]),
        ):
            registry.register(
                name=tool_name,
                toolset="memory",
                schema=schema,
                is_async=True,
            )(handler)


def register_memory_tools(
    registry: Any,
    memory_engine: Any = None,
    socket_path: (Path | str) | None = None,
) -> None:
    """Rejestruje pełny zestaw 12 narzędzi ATLAS w rejestrze narzędzi Hermesa przez UDS."""
    AtlasToolRegistry.register_memory_tools(registry, memory_engine=memory_engine, socket_path=socket_path)


def register_hermes_memory_tools(registry: Any, memory_engine: Any) -> None:
    """V163: back-compat wrapper — deleguje WYŁĄCZNIE do AtlasToolRegistry (no dup logic)."""
    AtlasToolRegistry.register_hermes_memory_tools(registry, memory_engine=memory_engine)


