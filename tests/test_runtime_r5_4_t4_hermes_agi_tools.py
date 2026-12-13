"""R5-4-T4 contract: full AGI Hermes toolset in runtime/hermes_tools.py.

Zero-mock: every handler test drives the REAL AF_UNIX JSON-RPC server that speaks
the repo's canonical UDS wire (4-byte big-endian length frame + JSON payload), so
the assertions read the exact method/params that leave the tool layer.
"""
from __future__ import annotations

import ast
import itertools
import json
import os
import socket
import struct
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from atlas_memory.runtime import hermes_tools as ht
from atlas_memory.runtime.ipc_client import send_uds_request_sync

_SEQ = itertools.count()


def _short_sock(label: str) -> Path:
    """AF_UNIX path limit (108 B) — pytest tmp_path under the scratch TMPDIR is too long."""
    return Path(f"/tmp/atlas_t4_{os.getpid()}_{next(_SEQ)}_{label}.sock")


class _RecorderServer:
    """Real UDS server that records (method, params) and answers JSON-RPC 2.0."""

    def __init__(self, sock_path: Path, result: dict[str, Any] | None = None) -> None:
        self.sock_path = sock_path
        self.result = result or {"status": "ok"}
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self._srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._srv.bind(str(sock_path))
        self._srv.listen(8)
        self._srv.settimeout(0.2)
        self._stop = threading.Event()
        self._conns: list[socket.socket] = []
        self._thread = threading.Thread(target=self._serve, name="fake-uds", daemon=True)
        self._thread.start()

    def _recv_exact(self, conn: socket.socket, n: int) -> bytes:
        buf = b""
        while len(buf) < n:
            chunk = conn.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("peer closed")
            buf += chunk
        return buf

    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._srv.accept()
            except (socket.timeout, OSError):
                return
            with conn:
                conn.settimeout(5.0)
                self._conns.append(conn)
                try:
                    while True:
                        (length,) = struct.unpack(">I", self._recv_exact(conn, 4))
                        payload = json.loads(self._recv_exact(conn, length).decode("utf-8"))
                        self.calls.append((str(payload.get("method")), dict(payload.get("params") or {})))
                        body = json.dumps(
                            {"jsonrpc": "2.0", "id": payload.get("id"), "result": self.result}
                        ).encode("utf-8")
                        conn.sendall(struct.pack(">I", len(body)) + body)
                except (ConnectionError, OSError, ValueError):
                    continue

    def close(self) -> None:
        self._stop.set()
        self._srv.close()
        for conn in self._conns:
            try:
                conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                continue
        self._thread.join(timeout=2.0)
        self.sock_path.unlink(missing_ok=True)


# --- T4a: new AGI tools are declared, registered and dispatched ---------------


def test_t4a_agi_tools_declared_and_registered() -> None:
    names = {s["function"]["name"] for s in ht.ATLAS_TOOL_SCHEMAS}
    assert {"atlas_record_action_outcome", "atlas_epistemic_frontier"} <= names
    assert {"atlas_record_action_outcome", "atlas_epistemic_frontier"} <= set(ht.AtlasToolRegistry.SCHEMA_MAP)
    handlers = ht.AtlasUdsToolHandlers("/tmp/unused.sock").as_dict()
    assert {"atlas_record_action_outcome", "atlas_epistemic_frontier"} <= set(handlers)
    for key in ("atlas_record_action_outcome", "atlas_epistemic_frontier"):
        schema = ht.AtlasToolRegistry.SCHEMA_MAP[key]
        assert schema["type"] == "function"
        assert schema["function"]["parameters"]["type"] == "object"
        assert str(schema["function"]["description"]).strip()


def test_t4a_register_memory_tools_exposes_both_new_tools() -> None:
    class _Registry:
        def __init__(self) -> None:
            self.registered: dict[str, dict] = {}

        def register(self, name: str, toolset: str, schema: dict, is_async: bool) -> Callable:
            def _deco(fn: Callable) -> Callable:
                self.registered[name] = {
                    "toolset": toolset,
                    "schema": schema,
                    "fn": fn,
                    "is_async": is_async,
                }
                return fn

            return _deco

    reg = _Registry()
    ht.AtlasToolRegistry.register_memory_tools(reg, socket_path="/tmp/unused-r54.sock")
    assert {"atlas_record_action_outcome", "atlas_epistemic_frontier"} <= set(reg.registered)
    for name in ("atlas_record_action_outcome", "atlas_epistemic_frontier"):
        entry = reg.registered[name]
        assert entry["toolset"] == "memory" and entry["is_async"] is False
        assert entry["schema"] is ht.AtlasToolRegistry.SCHEMA_MAP[name]
        assert callable(entry["fn"])


def test_t4a_record_action_outcome_sends_rpc(tmp_path: Path) -> None:
    sock = _short_sock("outcome")
    srv = _RecorderServer(sock, result={"status": "ok", "brier": 0.25, "plan_id": "p1"})
    try:
        out = ht.AtlasUdsToolHandlers(sock).handle_atlas_record_action_outcome(
            {
                "plan_id": "p1",
                "observed_outcome": "service restarted cleanly",
                "success": True,
                "actual_cost": 0.5,
                "action": "restart_service",
                "session_id": "sess_t4",
            }
        )
    finally:
        srv.close()
    assert srv.calls, "handler issued no RPC"
    method, params = srv.calls[0]
    assert method == "record_action_outcome"
    assert params["plan_id"] == "p1"
    assert params["observed_outcome"] == "service restarted cleanly"
    assert params["success"] is True
    assert params["actual_cost"] == 0.5
    assert params["action"] == "restart_service"
    assert params["session_id"] == "sess_t4"
    assert out["status"] == "ok" and out["brier"] == 0.25


def test_t4a_epistemic_frontier_sends_rpc(tmp_path: Path) -> None:
    sock = _short_sock("frontier")
    srv = _RecorderServer(
        sock,
        result={"status": "ok", "open_count": 1, "frontier": [{"inquiry_id": "inq-1"}], "inquiries": []},
    )
    try:
        out = ht.AtlasUdsToolHandlers(sock).handle_atlas_epistemic_frontier({"limit": 5, "target": "svc_a"})
    finally:
        srv.close()
    method, params = srv.calls[0]
    assert method == "get_epistemic_frontier"
    assert params["limit"] == 5
    assert params["target"] == "svc_a"
    assert out["open_count"] == 1
    assert out["frontier"][0]["inquiry_id"] == "inq-1"


# --- T4b: atlas_remember forwards the extended epistemic parameters ----------


def test_t4b_remember_forwards_extended_fields(tmp_path: Path) -> None:
    sock = _short_sock("remember")
    srv = _RecorderServer(sock, result={"status": "ok", "persisted": True})
    try:
        ht.AtlasUdsToolHandlers(sock).handle_atlas_remember(
            {
                "key": "fact:t4",
                "value": "reactor pressure 42 bar",
                "confidence": 0.8,
                "predicate": "measures",
                "premises": ["fact:p1", "fact:p2"],
                "supersedes": "fact:t4_old",
                "source_type": "observation",
                "metadata": {"domain": "ops"},
                "session_id": "sess_t4",
            }
        )
    finally:
        srv.close()
    method, params = srv.calls[0]
    assert method == "set"
    assert params["predicate"] == "measures"
    assert params["premises"] == ["fact:p1", "fact:p2"]
    assert params["supersedes"] == "fact:t4_old"
    assert params["source_type"] == "observation"
    assert params["metadata"] == {"domain": "ops"}


def test_t4b_remember_legacy_payload_unchanged(tmp_path: Path) -> None:
    sock = _short_sock("remember_legacy")
    srv = _RecorderServer(sock, result={"status": "ok", "persisted": True})
    try:
        ht.AtlasUdsToolHandlers(sock).handle_atlas_remember({"key": "k", "value": "v"})
    finally:
        srv.close()
    method, params = srv.calls[0]
    assert method == "set"
    assert params == {
        "key": "k",
        "value": "v",
        "confidence": 1.0,
        "reason": "agent_explicit",
        "session_id": ht.HERMES_DEFAULT_SESSION,
    }


# --- T4c: no ast eval; safe JSON/regex parser; shutdown joins the thread -----


def _module_source() -> str:
    return Path(ht.__file__).read_text(encoding="utf-8")


def test_t4c_module_has_no_ast_eval() -> None:
    tree = ast.parse(_module_source())
    banned = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "literal_eval"
    ]
    assert not banned, f"literal_eval still called at lines {[n.lineno for n in banned]}"
    imported = {alias.name for n in ast.walk(tree) if isinstance(n, ast.Import) for alias in n.names}
    assert "ast" not in imported, "module still imports ast"


def test_t4c_extract_rpc_error_message_parses_json_and_python_repr() -> None:
    assert ht._extract_rpc_error_message({"message": "boom"}) == "boom"
    assert ht._extract_rpc_error_message(json.dumps({"message": "json boom", "code": -32602})) == "json boom"
    # python-repr shaped detail (single quotes) must still yield the message
    assert ht._extract_rpc_error_message("{'message': 'repr boom', 'code': -32602}") == "repr boom"
    assert ht._extract_rpc_error_message("plain failure text") == "plain failure text"


def test_t4c_bridge_shutdown_joins_worker_thread() -> None:
    bridge = ht.DedicatedAsyncBridge()
    bridge.shutdown()
    assert not bridge._thread.is_alive(), "shutdown returned before the loop thread finished"


def test_t4c_shutdown_join_uses_two_second_timeout() -> None:
    src = _module_source()
    idx = src.index("def shutdown(self) -> None:")
    body = src[idx : idx + 900]
    assert "join(timeout=2.0)" in body, "DedicatedAsyncBridge.shutdown must join the thread with timeout=2.0"


# --- pre-existing tools keep their wire contract ----------------------------


def test_t4_existing_tools_still_dispatch(tmp_path: Path) -> None:
    sock = _short_sock("legacy")
    srv = _RecorderServer(sock, result={"status": "ok"})
    try:
        htt = ht.AtlasUdsToolHandlers(sock)
        htt.handle_atlas_stats({})
        htt.handle_atlas_what_if({"entity": "svc", "action": "restart"})
    finally:
        srv.close()
    methods = [m for m, _ in srv.calls]
    assert methods == ["get_stats", "what_if"]


def test_t4_send_uds_request_sync_still_works(tmp_path: Path) -> None:
    """Sanity: the recorder server speaks the real client protocol used above."""
    sock = _short_sock("sanity")
    srv = _RecorderServer(sock, result={"status": "ok"})
    try:
        res = send_uds_request_sync(sock, "ping", {})
    finally:
        srv.close()
    assert res == {"status": "ok"}
