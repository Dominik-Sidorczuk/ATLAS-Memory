"""Ring 5 (runtime): Unix Domain Socket Async/Sync Connection Pool Client."""
from __future__ import annotations

import asyncio
import itertools
import os
import socket
import sqlite3
import struct
import threading
import time
from pathlib import Path
from typing import Any

from atlas_memory.spec import text as native_json
from atlas_memory.spec.constants import MAX_UDS_FRAME_CEILING_BYTES
from atlas_memory.spec.errors import AtlasTransportError
from atlas_memory.spec.models import DEFAULT_SOCKET_PATH, JSONRPCRequest, JSONRPCResponse
from atlas_memory.telemetry.logging_sink import log_event

_thread_local = threading.local()

# Frame ceiling (OOM protection): the UDS framing is a bare ">I" 4-byte length prefix,
# so a corrupt or hostile peer can claim ~4 GiB and make the client allocate it before
# a single payload byte arrives. The wire contract already declares a 16 MB ceiling
# (`spec.constants.MAX_UDS_FRAME_CEILING_BYTES`, enforced server-side in daemon.py) but
# the client trusted the peer-declared length. It now refuses any frame above that same
# ceiling before allocating, and discards the socket instead of reading it.
# `ATLAS_UDS_MAX_FRAME_BYTES` may only tighten the ceiling, never exceed the contract.
MAX_UDS_FRAME_BYTES: int = MAX_UDS_FRAME_CEILING_BYTES


def _frame_ceiling_bytes() -> int:
    """Returns the effective inbound frame ceiling: the contract bound, tightened by `ATLAS_UDS_MAX_FRAME_BYTES`."""
    raw_env = os.environ.get("ATLAS_UDS_MAX_FRAME_BYTES", "").strip()
    if not raw_env:
        return MAX_UDS_FRAME_BYTES
    try:
        parsed = int(raw_env)
    except ValueError as exc:
        log_event(
            "ipc.uds_client",
            "WARNING",
            "Ignoring non-integer ATLAS_UDS_MAX_FRAME_BYTES=%r: %s",
            raw_env,
            exc,
        )
        return MAX_UDS_FRAME_BYTES
    if 0 < parsed < MAX_UDS_FRAME_BYTES:
        return parsed
    log_event(
        "ipc.uds_client",
        "WARNING",
        "Ignoring ATLAS_UDS_MAX_FRAME_BYTES=%r outside (0, %d); ceiling unchanged",
        raw_env,
        MAX_UDS_FRAME_BYTES,
    )
    return MAX_UDS_FRAME_BYTES


def check_frame_ceiling(resp_len: int, *, label: str = "") -> None:
    """Refuses a declared frame larger than the ceiling before allocating it; raises `ipc_oversize_frame`."""
    ceiling = _frame_ceiling_bytes()
    if resp_len > ceiling:
        raise AtlasTransportError(
            reason="ipc_oversize_frame",
            detail=(
                f"Refused UDS frame of {resp_len} bytes for {label or 'unknown method'}: "
                f"exceeds the {ceiling} byte frame ceiling (OOM guard)"
            ),
        )


DEFAULT_METHOD_TIMEOUTS: dict[str, float] = {
    "trigger_sleep_consolidation": 30.0,
    "session/end": 30.0,
    "session_end": 30.0,
    "sync_mnemosyne": 30.0,
    "verify_audit_log": 20.0,
    "sync_memory_file": 20.0,
    "prefetch": 8.0,
    "remember": 10.0,
    "recall": 10.0,
}

class AtlasDaemonClient:
    """Async client communicating with AtlasDaemon over Unix Domain Socket with dynamic loop binding."""

    def __init__(
        self,
        socket_path: Path | str = DEFAULT_SOCKET_PATH,
        timeout: float = 2.0,
    ) -> None:
        self.socket_path = Path(socket_path)
        self.timeout = timeout
        self._reader: asyncio.StreamReader | None = None
        self._writer: asyncio.StreamWriter | None = None
        self._request_counter: int = 0
        self._lock: asyncio.Lock | None = None
        self._bound_loop: asyncio.AbstractEventLoop | None = None

    def _ensure_lock(self) -> asyncio.Lock:
        """Dynamically binds asyncio.Lock and streams to the active running event loop."""
        cur_loop = asyncio.get_running_loop()
        if self._bound_loop is not cur_loop or self._lock is None:
            self._lock = asyncio.Lock()
            if self._bound_loop is not None and self._bound_loop is not cur_loop:
                self._reader = None
                self._writer = None
            self._bound_loop = cur_loop
        return self._lock

    @property
    def is_connected(self) -> bool:
        """Returns True if reader and writer exist, open, and bound to current loop."""
        try:
            cur_loop = asyncio.get_running_loop()
            if self._bound_loop is not None and self._bound_loop is not cur_loop:
                return False
        except RuntimeError as exc:
            log_event("ipc.uds_client", "DEBUG", "bound loop check outside loop: %s", exc)
            self._bound_loop = None
        return (
            self._reader is not None
            and self._writer is not None
            and not self._writer.is_closing()
        )

    async def connect(self, max_retries: int = 3, initial_delay: float = 0.01) -> bool:
        """Connects to the Unix Domain Socket with exponential backoff."""
        if self.is_connected:
            return True

        if not self.socket_path.exists():
            return False

        delay = initial_delay
        self._bound_loop = asyncio.get_running_loop()
        for attempt in range(max_retries):
            try:
                self._reader, self._writer = await asyncio.open_unix_connection(
                    path=str(self.socket_path)
                )
                return True
            except (ConnectionRefusedError, FileNotFoundError, OSError) as exc:
                log_event('ipc', 'DEBUG', 'Connect attempt %d/%d to %s failed: %s', attempt + 1, max_retries, self.socket_path, exc)
                if attempt < max_retries - 1:
                    await asyncio.sleep(delay)
                    delay *= 2

        return False

    async def close(self) -> None:
        """Closes the connection."""
        if self._writer is not None:
            try:
                self._writer.close()
                await self._writer.wait_closed()
            except (sqlite3.Error, KeyError, ValueError, TypeError, RuntimeError) as exc:
                log_event('ipc', 'DEBUG', 'Error closing client socket writer: %s', exc)
            finally:
                self._reader = None
                self._writer = None

    async def call(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> Any:
        """Sends a JSON-RPC 2.0 request over UDS and waits for the response."""
        if timeout is not None:
            effective_timeout = timeout
        elif method in DEFAULT_METHOD_TIMEOUTS:
            effective_timeout = DEFAULT_METHOD_TIMEOUTS[method]
        else:
            effective_timeout = self.timeout

        async with self._ensure_lock():
            if not self.is_connected:
                connected = await self.connect()
                if not connected:
                    raise ConnectionError(f"Cannot connect to Atlas daemon at {self.socket_path}")

            reader = self._reader
            writer = self._writer
            if reader is None or writer is None:
                raise ConnectionError("Socket streams unavailable")

            self._request_counter += 1
            req_id = self._request_counter
            req = JSONRPCRequest(jsonrpc="2.0", method=method, params=params or {}, id=req_id)
            payload_bytes = req.model_dump_json().encode("utf-8")
            header = struct.pack(">I", len(payload_bytes))

            try:
                async def _send_and_recv() -> Any:
                    writer.write(header + payload_bytes)
                    await writer.drain()

                    length_bytes = await reader.readexactly(4)
                    (resp_len,) = struct.unpack(">I", length_bytes)
                    check_frame_ceiling(resp_len, label=method)
                    resp_bytes = await reader.readexactly(resp_len)
                    resp_dict = native_json.loads(resp_bytes.decode("utf-8"))
                    resp = JSONRPCResponse.model_validate(resp_dict)

                    if resp.error is not None:
                        # V124 (T4a): nagie RuntimeError gubiło JSONRPCError.code.
                        # AtlasTransportError(AtlasError(RuntimeError)) — instniejący
                        # `except RuntimeError` nadal łapie, a kod błędu jest zachowany.
                        raise AtlasTransportError(
                            reason="rpc_error",
                            detail=f"RPC error {resp.error.code}: {resp.error.message}",
                            code=int(resp.error.code),
                        )
                    return resp.result

                return await asyncio.wait_for(_send_and_recv(), timeout=effective_timeout)
            except AtlasTransportError as exc:
                await self.close()
                log_event(
                    "ipc.uds_client",
                    "WARNING",
                    "Async UDS request '%s' transport fault (%s): %s",
                    method,
                    exc.reason,
                    exc.detail,
                )
                raise
            except asyncio.TimeoutError as exc:
                await self.close()
                log_event(
                    "ipc.uds_client",
                    "WARNING",
                    "Async UDS request '%s' timed out after %.2fs: %s",
                    method,
                    effective_timeout,
                    exc,
                )
                raise AtlasTransportError(
                    reason="ipc_timeout",
                    detail=f"Async UDS request '{method}' timed out after {effective_timeout:.2f}s",
                ) from exc
            except asyncio.IncompleteReadError as exc:
                await self.close()
                log_event(
                    "ipc.uds_client",
                    "WARNING",
                    "Async UDS request '%s' received truncated frame: %s",
                    method,
                    exc,
                )
                raise AtlasTransportError(
                    reason="ipc_truncated_frame",
                    detail=f"Truncated UDS response frame for '{method}': {exc}",
                ) from exc
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                await self.close()
                log_event("ipc.uds_client", "DEBUG", "Async UDS request '%s' failed: %s", method, exc)
                raise

    async def call_payload(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any] | None:
        """Typed ``call``: the JSON-RPC result payload mapping, or ``None`` for a non-object result."""
        return rpc_payload(await self.call(method, params, timeout))

    async def ping(self) -> bool:
        """Pings the daemon. Returns True if daemon responds status ok."""
        try:
            res = await self.call_payload("ping", timeout=self.timeout)
            return res is not None and res.get("status") == "ok"
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            log_event("ipc.uds_client", "DEBUG", "async UDS ping failed: %s", exc)
            return False

class SyncUDSConnectionPool:
    """Thread-safe persistent connection pool for synchronous Unix Domain Socket communication."""

    def __init__(self, max_idle: int = 8, max_lifetime: float = 300.0) -> None:
        self.max_idle = max_idle
        self.max_lifetime = max_lifetime
        self._pools: dict[str, list[tuple[socket.socket, float]]] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _is_alive(sock: socket.socket) -> bool:
        """Check idle socket state without select: a non-blocking MSG_PEEK detects EOF/pending data.

        `select(2)` is forbidden in this module (V346 wire hardening). `send_uds_request_sync`
        hands pooled sockets a real timeout, and CPython's timeout machinery would turn a
        `recv(MSG_DONTWAIT)` on such a socket into a full-timeout poll, so the peek runs with the
        socket switched to non-blocking and the caller's timeout restored afterwards.
        """
        if sock.fileno() < 0:
            return False
        try:
            previous_timeout = sock.gettimeout()
            sock.setblocking(False)
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            log_event("ipc.uds_client", "DEBUG", "sync UDS pool liveness setup failed: %s", exc)
            return False
        try:
            peeked = sock.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT)
        except BlockingIOError:
            return True
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            log_event("ipc.uds_client", "DEBUG", "sync UDS pool liveness check failed: %s", exc)
            return False
        else:
            if peeked == b"":
                log_event("ipc.uds_client", "DEBUG", "Discarding pooled UDS socket: peer closed (EOF)")
                return False
            log_event("ipc.uds_client", "DEBUG", "Discarding pooled UDS socket with %d unread byte(s): framing desync", len(peeked))
            return False
        finally:
            try:
                sock.settimeout(previous_timeout)
            except OSError as restore_exc:
                log_event("ipc.uds_client", "DEBUG", "Failed restoring pooled socket timeout: %s", restore_exc)

    def acquire(self, socket_path: str, timeout: float) -> tuple[socket.socket, bool]:
        """Acquires a healthy connection from the pool or creates a new one.

        Returns (socket, from_pool).
        """
        now = time.monotonic()
        with self._lock:
            pool = self._pools.get(socket_path, [])
            while pool:
                sock, created_at = pool.pop()
                if now - created_at < self.max_lifetime and self._is_alive(sock):
                    try:
                        sock.settimeout(timeout)
                        return sock, True
                    except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as err:
                        log_event('ipc', 'DEBUG', 'Failed setting timeout on pooled socket: %s', err)
                try:
                    sock.close()
                except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as err:
                    log_event('ipc', 'DEBUG', 'Failed closing dead socket: %s', err)

        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(timeout)
        s.connect(socket_path)
        return s, False

    def release(self, socket_path: str, sock: socket.socket) -> None:
        """Returns a healthy socket to the pool for reuse."""
        if not self._is_alive(sock):
            self.discard(socket_path, sock)
            return
        with self._lock:
            pool = self._pools.setdefault(socket_path, [])
            if len(pool) < self.max_idle:
                pool.append((sock, time.monotonic()))
                return
        try:
            sock.close()
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as err:
            log_event('ipc', 'DEBUG', 'Failed closing socket on pool overflow: %s', err)

    def discard(self, socket_path: str, sock: socket.socket) -> None:
        """Closes and discards an unhealthy socket."""
        try:
            sock.close()
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as err:
            log_event('ipc', 'DEBUG', 'Failed closing discarded socket: %s', err)


_GLOBAL_SYNC_POOL = SyncUDSConnectionPool()
_GLOBAL_REQ_COUNTER = itertools.count(1)


def _recv_exact(sock: socket.socket, n: int, *, label: str = "payload") -> bytes:
    """Reads exactly ``n`` bytes from a stream socket across arbitrary OS/SO_RCVBUF chunks."""
    if n < 0:
        raise AtlasTransportError(
            reason="ipc_truncated_frame",
            detail=f"Invalid negative frame length for {label}: {n}",
        )
    if n == 0:
        return b""
    check_frame_ceiling(n, label=label)
    buf = bytearray(n)
    view = memoryview(buf)
    received = 0
    while received < n:
        chunk_len = sock.recv_into(view[received:], n - received)
        if chunk_len == 0:
            raise AtlasTransportError(
                reason="ipc_truncated_frame",
                detail=f"Incomplete {label}: expected {n} bytes, received {received} (EOF)",
            )
        received += chunk_len
    return bytes(buf)


def send_uds_request_sync(
    socket_path: Path | str = DEFAULT_SOCKET_PATH,
    method: str = "ping",
    params: dict[str, Any] | None = None,
    timeout: float | None = None,
) -> Any | None:
    """Sends a synchronous JSON-RPC 2.0 request over UDS using persistent connection pool."""
    sock_p = str(socket_path)
    if not os.path.exists(sock_p):
        raise AtlasTransportError(
            reason="socket_missing",
            detail=f"UDS socket file does not exist: {sock_p}",
        )

    if timeout is not None:
        effective_timeout = timeout
    else:
        effective_timeout = DEFAULT_METHOD_TIMEOUTS.get(method, 5.0)

    req_id = next(_GLOBAL_REQ_COUNTER)
    req = {"jsonrpc": "2.0", "method": method, "params": params or {}, "id": req_id}
    payload_bytes = native_json.dumps_str(req, ensure_ascii=False).encode("utf-8")
    check_frame_ceiling(len(payload_bytes), label=f"{method} request")
    header = struct.pack(">I", len(payload_bytes))

    def _execute_over_socket(s: socket.socket) -> tuple[Any | None, bool]:
        s.sendall(header + payload_bytes)

        len_raw = _recv_exact(s, 4, label="header")
        (resp_len,) = struct.unpack(">I", len_raw)
        if resp_len == 0:
            raise AtlasTransportError(
                reason="ipc_truncated_frame",
                detail="Empty 0-byte JSON-RPC response frame",
            )
        check_frame_ceiling(resp_len, label=method)

        resp_data = _recv_exact(s, resp_len, label="payload")
        try:
            resp_dict = native_json.loads(resp_data.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as parse_exc:
            log_event("ipc", "WARNING", "Malformed JSON-RPC payload on %s (%d bytes): %s", method, len(resp_data), parse_exc)
            raise AtlasTransportError(
                reason="ipc_truncated_frame",
                detail=f"Malformed or truncated JSON-RPC payload ({len(resp_data)} bytes): {parse_exc}",
            ) from parse_exc

        if resp_dict.get("id") != req_id:
            # Desynchronizacja strumienia UDS!
            raise AtlasTransportError(
                reason="desync",
                detail=f"Response ID mismatch: expected {req_id}, got {resp_dict.get('id')}",
            )

        if "error" in resp_dict and resp_dict["error"]:
            # V124 (T4a): zachowaj numeryczny kod błędu JSON-RPC także w ścieżce sync.
            try:
                rpc_code = int(resp_dict["error"].get("code"))
            except (TypeError, ValueError, AttributeError) as code_exc:
                log_event("ipc", "DEBUG", "Non-integer JSON-RPC error code on %s: %s", method, code_exc)
                rpc_code = None
            raise AtlasTransportError(
                reason="rpc_error",
                detail=str(resp_dict["error"]),
                code=rpc_code,
            )
        return resp_dict.get("result"), True

    s: socket.socket | None = None
    from_pool = False
    reusable = False

    for attempt in range(2):
        try:
            s, from_pool = _GLOBAL_SYNC_POOL.acquire(sock_p, effective_timeout)
            result, reusable = _execute_over_socket(s)
            return result
        except AtlasTransportError as ate:
            if ate.reason == "rpc_error":
                reusable = True
                log_event("ipc", "DEBUG", "UDS RPC error on %s: %s", method, ate)
                raise
            # If desync or truncated frame from a pooled connection, retry once on a fresh socket
            if from_pool and s is not None and ate.reason in ("ipc_truncated_frame", "short_read", "desync", "ipc_oversize_frame") and attempt == 0:
                log_event("ipc", "DEBUG", "Retrying %s on fresh socket after pooled %s", method, ate.reason)
                _GLOBAL_SYNC_POOL.discard(sock_p, s)
                s = None
                continue
            log_event("ipc", "WARNING", "UDS transport error on %s (%s): %s", method, ate.reason, ate.detail)
            reusable = False
            raise
        except (socket.timeout, TimeoutError) as timeout_exc:
            log_event("ipc", "WARNING", "UDS request %s timed out after %.2fs: %s", method, effective_timeout, timeout_exc)
            reusable = False
            raise AtlasTransportError(
                reason="ipc_timeout",
                detail=f"UDS request '{method}' timed out after {effective_timeout:.2f}s: {timeout_exc}",
            ) from timeout_exc
        except (BrokenPipeError, ConnectionResetError, OSError) as retry_exc:
            if from_pool and s is not None and attempt == 0:
                log_event("ipc", "DEBUG", "Retrying %s on fresh socket after pooled OS error: %s", method, retry_exc)
                _GLOBAL_SYNC_POOL.discard(sock_p, s)
                s = None
                continue
            log_event("ipc", "WARNING", "UDS OS error on %s: %s", method, retry_exc)
            reusable = False
            raise AtlasTransportError(reason="io_error", detail=str(retry_exc)) from retry_exc
        except (sqlite3.Error, KeyError, ValueError, TypeError, RuntimeError) as exc:
            log_event('ipc', 'DEBUG', 'send_uds_request_sync error: %s', exc)
            reusable = False
            raise AtlasTransportError(reason="io_error", detail=str(exc)) from exc
        finally:
            if s is not None:
                if reusable:
                    _GLOBAL_SYNC_POOL.release(sock_p, s)
                else:
                    _GLOBAL_SYNC_POOL.discard(sock_p, s)


def rpc_payload(result: Any) -> dict[str, Any] | None:
    """Coerces a decoded JSON-RPC ``result`` member into a typed handler payload mapping."""
    # Boundary parse: the JSON-RPC `result` member is the daemon handler's wire payload.
    return result if isinstance(result, dict) else None


def send_uds_payload(
    socket_path: Path | str = DEFAULT_SOCKET_PATH,
    method: str = "ping",
    params: dict[str, Any] | None = None,
    timeout: float | None = None,
) -> dict[str, Any] | None:
    """Typed twin of :func:`send_uds_request_sync`: the handler payload, or ``None``.

    Every daemon handler answers with a JSON object, so the wire ``result`` is coerced
    once here instead of by ad-hoc ``isinstance`` probes at each call site.
    """
    return rpc_payload(send_uds_request_sync(socket_path, method, params, timeout))


def get_or_create_client(
    socket_path: Path | str = DEFAULT_SOCKET_PATH,
    timeout: float = 0.1,
) -> AtlasDaemonClient:
    """Thread-safe getter for thread-local AtlasDaemonClient."""
    key = f"atlas_client_{str(socket_path)}"
    clients = getattr(_thread_local, "clients", None)
    if clients is None:
        clients = {}
        _thread_local.clients = clients

    if key not in clients:
        clients[key] = AtlasDaemonClient(socket_path=socket_path, timeout=timeout)

    return clients[key]

# V124 (T4b): usunięty dekoracyjny cykliczny import `server.uds_transport.__doc__`
# (ciągnął ipc -> server -> ipc bez żadnego konsumenckiego zastosowania).
