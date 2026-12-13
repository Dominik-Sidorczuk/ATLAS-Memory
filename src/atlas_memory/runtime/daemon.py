"""Ring 5 (runtime): AtlasDaemon UDS Server, Process Lifecycle & Frame I/O."""
from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import contextlib
import errno
import fcntl
import os
import signal
import sqlite3
import struct
import subprocess
import sys
import time
from collections.abc import Callable, Coroutine, Iterator, Sequence
from pathlib import Path
from typing import Any

import msgspec  # V220 W3: natywny UTF-8 JSON encode/decode dla gorącej ścieżki UDS
import pyarrow as pa

from atlas_memory.cognition.active_sensing import ActiveSensingEngine, OmniRouteShadowWorker, PredictiveCoder
from atlas_memory.cognition.arbiter import ConflictArbiter
from atlas_memory.cognition.ingest import MnemosyneIngestEngine
from atlas_memory.cognition.read_pipeline import PrefetchEngine
from atlas_memory.math.causal import RetroCausalEngine
from atlas_memory.math.inference import CalibrationEngine, conformal_selective_threshold
from atlas_memory.runtime.boot import (
    create_default_daemon,
    reconcile_graph_index_with_kv,
    reconcile_vector_index_with_kv,
    self_grounding_intrinsic_records,
)
from atlas_memory.runtime.boot_dag import SubsystemStatus, SystemHealth, update_component_status
from atlas_memory.runtime.ipc_client import AtlasTransportError, send_uds_request_sync
from atlas_memory.runtime.rpc import JsonRpcDispatcher, MemoryController
from atlas_memory.runtime.rpc_handlers import CausalController, SensingController
from atlas_memory.runtime.rpc_sleep import SleepController
from atlas_memory.runtime.thread_env import THREAD_BUDGET_DEFAULTS
from atlas_memory.spec import text as native_json
from atlas_memory.spec.constants import MAX_RPC_PAYLOAD_BYTES, MAX_UDS_FRAME_CEILING_BYTES
from atlas_memory.spec.events import LifecycleEvent, make_eid
from atlas_memory.spec.models import (
    DEFAULT_PID_PATH,
    DEFAULT_SOCKET_PATH,
    PARSE_ERROR,
    JSONRPCError,
    JSONRPCResponse,
)
from atlas_memory.spec.paths import get_config, resolve_default_socket_path, resolve_hermes_home
from atlas_memory.spec.protocols import (
    current_request_context,
    emit_typed_event,
    request_context_scope,
)
from atlas_memory.spec.text import format_flat_kv
from atlas_memory.substrate.hot_buffer import (
    HermesSessionHook,
    HotBufferPolicy,
)
from atlas_memory.substrate.write_path import EpistemicWritePath
from atlas_memory.telemetry.logging_sink import (
    get_cognitive_homeostasis_metrics,
    log_event,
)
from atlas_memory.telemetry.pipeline import (
    _homeostasis_update,
    aggregate_metrics,
    flush_metrics_ring,
    metrics_sink_worker,
    read_telemetry_window,
    reset_telemetry_anomalies,
    set_lifecycle_phase,
    set_telemetry_daemon_owner,
)

"""Daemon Process Lifecycle & UDS Retry Transport for Hermes Provider (V155 Topological Purge).

Encapsulates Unix Domain Socket liveness probing, stale socket cleanup,
detached background spawning of `scripts/atlas_daemon_launcher.py`, and
JSON-RPC 2.0 1-retry transport backoff.
Neutral IPC layer breaks the circular import between daemon_bootstrap and atlas_provider.
"""





def get_daemon_paths(sock_path: Path) -> tuple[list[Path], list[Path]]:
    """Zwraca dynamiczne listy kandydatów na pliki PID oraz LOCK dla danego gniazda."""
    pid_cands: list[Path] = []
    lock_cands: list[Path] = []

    # 1. Ścieżki ze zmiennych środowiskowych
    env_pid = os.environ.get("ATLAS_PID_PATH")
    if env_pid:
        pid_cands.append(Path(env_pid).expanduser())
    env_lock = os.environ.get("ATLAS_LOCK_PATH")
    if env_lock:
        lock_cands.append(Path(env_lock).expanduser())

    # 2. Ścieżki wywiedzione z lokalizacji sock_path
    pid_cands.append(sock_path.with_suffix(".pid"))
    pid_cands.append(sock_path.parent / "atlas.pid")
    lock_cands.append(sock_path.with_suffix(".lock"))
    lock_cands.append(sock_path.parent / "atlas.lock")

    # 3. Ścieżki z hermes_home (lub ~/.hermes gdy HERMES_HOME nieustawione) — wyłącznie dla właściwego katalogu
    default_home = (Path.home() / ".hermes").resolve()
    target_dir = sock_path.parent.resolve()
    home = os.environ.get("HERMES_HOME")
    h_dir = Path(home).expanduser().resolve() if home else None

    if h_dir is not None:
        if target_dir in (h_dir, h_dir / "atlas"):
            pid_cands.append(h_dir / "atlas" / "atlas.pid")
            pid_cands.append(h_dir / "atlas.pid")
            lock_cands.append(h_dir / "atlas" / "atlas.lock")
            lock_cands.append(h_dir / "atlas.lock")
    elif target_dir in (default_home, default_home / "atlas"):
        pid_cands.append(default_home / "atlas" / "atlas.pid")
        pid_cands.append(default_home / "atlas.pid")
        lock_cands.append(default_home / "atlas" / "atlas.lock")
        lock_cands.append(default_home / "atlas.lock")

    # Deduplikacja z zachowaniem kolejności
    seen_pids: set[str] = set()
    uniq_pids: list[Path] = []
    for p in pid_cands:
        s = str(p.resolve() if p.exists() else p)
        if s not in seen_pids:
            seen_pids.add(s)
            uniq_pids.append(p)

    seen_locks: set[str] = set()
    uniq_locks: list[Path] = []
    for lk in lock_cands:
        s = str(lk.resolve() if lk.exists() else lk)
        if s not in seen_locks:
            seen_locks.add(s)
            uniq_locks.append(lk)

    return uniq_pids, uniq_locks

@contextlib.contextmanager
def _open_fd(path: str | Path, flags: int) -> Iterator[int]:
    """Opens a file descriptor and guarantees os.close() on exit."""
    fd = os.open(str(path), flags)
    try:
        yield fd
    finally:
        os.close(fd)


def is_daemon_pid_alive(sock_path: Path | None = None) -> bool:
    """Weryfikuje, czy proces demona ATLAS żyje w tablicy procesów OS lub trzyma blokadę."""
    target_sock = (
        sock_path
        if sock_path is not None
        else resolve_default_socket_path()
    )
    pid_cands, lock_cands = get_daemon_paths(target_sock)

    for cand in pid_cands:
        if cand.exists():
            try:
                content = cand.read_text().strip()
                if not content:
                    continue
                pid = int(content)
                os.kill(pid, 0)
                return True
            except OSError as err:
                if err.errno == errno.ESRCH:
                    continue
                if err.errno == errno.EPERM:
                    return True
            except (sqlite3.Error, KeyError, ValueError, TypeError, RuntimeError) as exc:
                log_event('ipc', 'WARNING', 'Daemon pid candidate %s check failed: %s', cand, exc)

    for lock_file in lock_cands:
        if lock_file.exists():
            try:
                with _open_fd(lock_file, os.O_RDWR) as fd:
                    try:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        fcntl.flock(fd, fcntl.LOCK_UN)
                    except (OSError, BlockingIOError):
                        # Blokada jest trzymana przez aktywny proces -> demon żyje
                        return True
            except (sqlite3.Error, KeyError, ValueError, TypeError, RuntimeError) as exc:
                # V159 [REPORTED SWALLOW][hot-path] lock probe: unreadable lock file is treated
                # as "no evidence of live daemon" (the safe answer for liveness probing).
                log_event("ipc", "WARNING", "[SWALLOW:pid-alive-lock-probe-failed] %r", exc,
                          fields={"subsystem": "ipc", "lock_file": str(lock_file),
                                  "error_type": type(exc).__name__, "error_repr": repr(exc)[:200],
                                  "swallow_decision": "hot_path_treat_as_dead"})

    return False

def can_safely_unlink_socket(sock_path: Path) -> bool:
    """Zero Socket Murder: usunięcie gniazda dozwolone WYŁĄCZNIE, gdy PID jest martwy i brak blokady."""
    if is_daemon_pid_alive(sock_path):
        return False

    _, lock_cands = get_daemon_paths(sock_path)
    for lock_file in lock_cands:
        if lock_file.exists():
            try:
                with _open_fd(lock_file, os.O_RDWR) as fd:
                    try:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        fcntl.flock(fd, fcntl.LOCK_UN)
                    except (OSError, BlockingIOError):
                        # Plik blokady jest trzymany przez inny proces -> nie wolno usuwać
                        return False
            except (sqlite3.Error, KeyError, ValueError, TypeError, RuntimeError) as exc:
                # V159 [REPORTED SWALLOW][hot-path] lock probe: unreadable lock file assumed held
                # (fail-safe for Zero Socket Murder — never unlink on doubt).
                log_event("ipc", "WARNING", "[SWALLOW:unlink-lock-probe-failed] %r", exc,
                          fields={"subsystem": "ipc", "lock_file": str(lock_file),
                                  "error_type": type(exc).__name__, "error_repr": repr(exc)[:200],
                                  "swallow_decision": "hot_path_fail_safe_no_unlink"})

    return True

def _acquire_bootstrap_flock(lock_file: Any, timeout_s: float, path: Path) -> bool:
    deadline = time.monotonic() + max(1.0, float(timeout_s))
    while time.monotonic() < deadline:
        try:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except (OSError, BlockingIOError):
            time.sleep(0.05)
    log_event("ipc", "WARNING", "Could not acquire bootstrap lock %s within %.1fs timeout", path, timeout_s)
    return False

def _cleanup_stale_socket_if_dead(sock_path: Path) -> None:
    if sock_path.exists():
        if can_safely_unlink_socket(sock_path):
            log_event('ipc', 'WARNING', 'Stale daemon socket detected at %s; removing before respawn', sock_path)
            try:
                sock_path.unlink()
            except OSError as unlink_err:
                log_event('ipc', 'WARNING', 'Failed to unlink stale socket %s: %s', sock_path, unlink_err)
        else:
            log_event('ipc', 'DEBUG', 'Socket %s exists and daemon PID is alive/locked, waiting for readiness', sock_path)

def _poll_for_daemon_ready(sock_path: Path, send_rpc_fn: Callable[..., Any] | None, timeout_s: float) -> bool:
    poll_deadline = time.monotonic() + max(0.05, float(timeout_s))
    while time.monotonic() < poll_deadline:
        if sock_path.exists():
            if send_rpc_fn is not None:
                try:
                    if send_rpc_fn(str(sock_path), "get_stats", params={}) is not None:
                        return True
                except (sqlite3.Error, KeyError, ValueError, TypeError, RuntimeError) as exc:
                    log_event('ipc', 'INFO', 'Poll get_stats attempt failed: %s', exc)
            else:
                return True
        time.sleep(0.05)
    return False

def _spawn_daemon_subprocess(sock_path: Path, prod_sock: Path) -> subprocess.Popen[bytes] | None:
    repo_root = Path(__file__).resolve().parents[3]
    spawn_env = {**os.environ, "PYTHONPATH": str(repo_root / "src"), "ATLAS_SOCKET_PATH": str(sock_path)}
    if spawn_env.get("ATLAS_ALLOW_HOST_THREAD_ENV") != "1":
        for k, v in THREAD_BUDGET_DEFAULTS.items():
            spawn_env[k] = v
    try:
        if sock_path.resolve() != prod_sock:
            sock_path.parent.mkdir(parents=True, exist_ok=True)
            hermes_root = resolve_hermes_home().resolve()
            if sock_path.parent.name == "atlas":
                data_dir = sock_path.parent
            elif sock_path.parent.resolve() == hermes_root:
                data_dir = sock_path.parent / "atlas"
            else:
                data_dir = sock_path.parent
            data_dir.mkdir(parents=True, exist_ok=True)
            spawn_env.setdefault("ATLAS_DIR", str(data_dir))
            spawn_env.setdefault("ATLAS_PID_PATH", str(sock_path.with_suffix(".pid")))
            spawn_env.setdefault("ATLAS_LOCK_PATH", str(sock_path.with_suffix(".lock")))
    except OSError as exc:
        log_event('ipc', 'WARNING', 'Non-prod socket dir creation note: %s', exc)

    custom_py = os.environ.get("ATLAS_PYTHON")
    pixi_py = repo_root / ".pixi" / "envs" / "default" / "bin" / "python"
    daemon_py = str(custom_py) if (custom_py and Path(custom_py).exists()) else (str(pixi_py) if pixi_py.exists() else sys.executable)
    launcher_path = repo_root / "scripts" / "atlas_daemon_launcher.py"
    launcher_cmd = [daemon_py, str(launcher_path)] if launcher_path.exists() else [daemon_py, "-m", "atlas_memory.runtime.daemon"]
    try:
        proc = subprocess.Popen(
            launcher_cmd,
            cwd=str(repo_root) if repo_root.exists() else None,
            env=spawn_env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
            close_fds=True,
        )
        return proc
    except OSError as exc:
        log_event('ipc', 'WARNING', 'daemon spawn failed (%s), falling back to in-process', exc)
        return None

def ensure_daemon_process_running(
    provider: Any,
    timeout_s: float = 15.0,
    send_rpc_fn: Callable[..., Any] | None = send_uds_request_sync,
    allow_spawn: bool = True,
) -> bool:
    """Zapewnia działanie demona UDS ATLAS z transakcyjną blokadą współbieżności i Zero Socket Murder."""
    sock_str = (
        getattr(provider, "_socket_path", None)
        or (str(provider) if isinstance(provider, (str, Path)) else None)
        or str(resolve_default_socket_path())
    )
    sock_path = Path(sock_str).expanduser()

    # 1. Sprawdź, czy demon już odpowiada na RPC (Fast Path)
    initial_sock_mtime = None
    if sock_path.exists():
        try:
            initial_sock_mtime = sock_path.stat().st_mtime_ns
        except OSError:
            initial_sock_mtime = None

    initial_rpc_failed = False
    if sock_path.exists() and send_rpc_fn is not None:
        try:
            if send_rpc_fn(str(sock_path), "get_stats", params={}) is not None:
                return True
            initial_rpc_failed = True
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            log_event("ipc.daemon_lifecycle", "WARNING", "initial daemon ping failed: %s", exc)
            initial_rpc_failed = True

    if not allow_spawn:
        log_event("ipc", "INFO", "daemon spawn disabled by caller (allow_spawn=False)")
        return False

    prod_sock = (Path.home() / ".hermes" / "atlas" / "atlas.sock").resolve()
    is_popen_mocked = hasattr(subprocess.Popen, "call_count") or hasattr(subprocess.Popen, "assert_called") or getattr(subprocess.Popen, "_is_mocked", False)
    if (
        "PYTEST_CURRENT_TEST" in os.environ
        and not is_popen_mocked
        and (getattr(provider, "_orchestrator", None) is not None or sock_path.resolve() != prod_sock)
    ):
        log_event("ipc", "WARNING", "daemon spawn skipped in unmocked pytest context, falling back to in-process")
        return False

    # 2. Transakcyjna blokada uruchomieniowa (Atomic Process Lock via fcntl.flock)
    bootstrap_lock_path = sock_path.with_name(f".{sock_path.stem}.bootstrap.lock")
    try:
        bootstrap_lock_path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        log_event("ipc", "WARNING", "[SWALLOW:bootstrap-lock-mkdir-failed] %r", exc)

    with open(bootstrap_lock_path, "a+", encoding="utf-8") as lock_file:
        locked = False
        try:
            if not _acquire_bootstrap_flock(lock_file, timeout_s, bootstrap_lock_path):
                return False
            locked = True

            # POD BLOKADĄ: Sprawdź ponownie, czy inny proces nie uruchomił już demona
            current_mtime = None
            if sock_path.exists():
                try:
                    current_mtime = sock_path.stat().st_mtime_ns
                except OSError:
                    current_mtime = None

            socket_changed = (initial_sock_mtime is None) or (current_mtime != initial_sock_mtime)

            if sock_path.exists() and (socket_changed or not initial_rpc_failed or is_daemon_pid_alive(sock_path)) and send_rpc_fn is not None:
                try:
                    if send_rpc_fn(str(sock_path), "get_stats", params={}) is not None:
                        return True
                except (sqlite3.Error, KeyError, ValueError, TypeError, RuntimeError) as exc:
                    log_event("ipc.daemon_lifecycle", "WARNING", "lock holder probe skipped: %s", exc)

            _cleanup_stale_socket_if_dead(sock_path)

            # 3. Uruchomienie demona via subprocess.Popen
            spawned_proc = _spawn_daemon_subprocess(sock_path, prod_sock)
            if spawned_proc is None:
                return False

            # 4. Polling do momentu gotowości gniazda i RPC get_stats
            if _poll_for_daemon_ready(sock_path, send_rpc_fn, timeout_s):
                return True

            log_event("ipc", "WARNING", "daemon spawn timeout after %.1fs, reaping hung process and falling back", timeout_s)
            if spawned_proc.poll() is None:
                spawned_proc.terminate()
                try:
                    spawned_proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    spawned_proc.kill()
                    spawned_proc.wait(timeout=2.0)
            return False
        finally:
            if locked:
                try:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
                except (sqlite3.Error, KeyError, ValueError, TypeError, RuntimeError, OSError) as exc:
                    # V159 [REPORTED SWALLOW][recoverable] lock release best-effort at teardown;
                    # OS releases the descriptor on process exit regardless.
                    log_event("ipc", "WARNING", "[SWALLOW:bootstrap-lock-release-failed] %r", exc,
                              fields={"subsystem": "ipc",
                                      "error_type": type(exc).__name__, "error_repr": repr(exc)[:200],
                                      "swallow_decision": "recoverable_os_releases_on_exit"})

def call_uds_with_retry(
    provider: Any,
    method: str,
    params: dict[str, Any] | None = None,
    send_rpc_fn: Callable[..., Any] | None = send_uds_request_sync,
) -> Any | None:
    """Executes sync JSON-RPC 2.0 call over UDS with auto-bootstrap and 1-retry backoff (V106 FIX-B)."""
    sock_str = provider._socket_path or str(resolve_default_socket_path())
    sock = str(Path(sock_str).expanduser())
    provider._socket_path = sock

    if not Path(sock).exists():
        if not provider._ensure_daemon_running():
            log_event("ipc", "WARNING", "daemon unavailable, in-process fallback")
            return None

    params_dict = params or {}
    if send_rpc_fn is not None:
        try:
            return send_rpc_fn(sock, method, params=params_dict)
        except AtlasTransportError as exc:
            log_event('ipc', 'WARNING', 'UDS sync call %s failed with transport error (%s); attempting daemon respawn & retry', method, exc)
            if provider._ensure_daemon_running():
                time.sleep(1.0)
                try:
                    return send_rpc_fn(sock, method, params=params_dict)
                except AtlasTransportError as retry_exc:
                    log_event('ipc', 'WARNING', 'UDS sync call %s retry failed (%s), falling back to in-process', method, retry_exc)
                    return None
            log_event('ipc', 'WARNING', 'daemon unavailable after transport error on %s, in-process fallback', method)
            return None

    client = provider.get_client()
    if client is None or not client.socket_path.exists():
        return None

    try:
        return asyncio.run(client.call(method, params_dict))
    except (sqlite3.Error, KeyError, ValueError, TypeError, RuntimeError) as exc:
        log_event('ipc', 'WARNING', 'UDS call %s failed, falling back to in-process: %s', method, exc)
        return None








def _encode_rpc_json(obj: Any) -> bytes:
    """V220 W3: msgspec.json.encode — natywnie UTF-8, bez escape'ów ``\\uXXXX``.
    Fallback stdlib tylko dla wartości spoza JSON (NaN/Infinity, typy pydantic)."""
    try:
        return msgspec.json.encode(obj)
    except (msgspec.EncodeError, UnicodeError, TypeError, ValueError):
        return native_json.dumps_str(obj).encode("utf-8", errors="replace")

def _decode_rpc_json(raw: Any) -> Any:
    """V220 W3: msgspec.json.decode przyjmuje bytes i str (dane legacy UDS)."""
    try:
        return msgspec.json.decode(raw)
    except (msgspec.DecodeError, UnicodeError, ValueError):
        return native_json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else raw)

class DaemonIOHandler:
    """Telemetria homeostazy + pętla klientów UDS JSON-RPC."""

    def __init__(self, daemon: Any = None) -> None:
        self._daemon = daemon
        # T2: normal UDS client closes (EOF / 0 bytes) are non-events — counted
        # instead of logged, so they never reach daemon.log or module_events
        # (AST Rule 7 bans DEBUG swallows, Rule 4 bans silent ones here).
        self._normal_client_closes = 0

    @staticmethod
    def format_feedback_line(
        *,
        window_events: int,
        jepa_divergence_mean: float,
        cpof_severity_mean: float,
        tokens_pruned_mean: float,
        adverse: float,
        gate_threshold: float,
        cognitive_tension: float,
    ) -> str:
        return (
            f"[TELEMETRY:FEEDBACK] events={int(window_events)} jepa_div_mean={float(jepa_divergence_mean):.4f} "
            f"cpof_mean={float(cpof_severity_mean):.4f} pruned_mean={float(tokens_pruned_mean):.1f} "
            f"adverse={float(adverse):.4f} gate_thr={float(gate_threshold):.3f} "
            f"tension={float(cognitive_tension):.4f}"
        )

    @staticmethod
    def _compute_feedback_stats(events: Sequence[dict[str, Any]], adverse: float = 0.0) -> dict[str, float]:
        """Extracts window statistics across fields and canonical state snapshots without mutating weights."""
        div_vals: list[float] = []
        novelty_vals: list[float] = []
        cpof_vals: list[float] = []
        pruned_vals: list[float] = []
        for r in events:
            if not r:
                continue
            fields = r.get("fields") or {}
            state = r.get("state") or {}
            div_raw = fields.get("jepa_divergence")
            if not isinstance(div_raw, (int, float)) or isinstance(div_raw, bool):
                div_raw = state.get("jepa_divergence")
            if isinstance(div_raw, (int, float)) and not isinstance(div_raw, bool):
                div_vals.append(float(div_raw))

            nov_raw = state.get("query_novelty_cosine_dist")
            if isinstance(nov_raw, (int, float)) and not isinstance(nov_raw, bool):
                novelty_vals.append(float(nov_raw))

            cpof_raw = state.get("cpof_severity_prob")
            if not isinstance(cpof_raw, (int, float)) or isinstance(cpof_raw, bool):
                cpof_raw = state.get("cpof_severity")
            if not isinstance(cpof_raw, (int, float)) or isinstance(cpof_raw, bool):
                cpof_raw = fields.get("cpof_severity_prob")
            if isinstance(cpof_raw, (int, float)) and not isinstance(cpof_raw, bool):
                cpof_vals.append(float(cpof_raw))

            pruned_raw = fields.get("tokens_pruned")
            if isinstance(pruned_raw, (int, float)) and not isinstance(pruned_raw, bool):
                pruned_vals.append(float(pruned_raw))

        jepa_div_mean = (sum(div_vals) / len(div_vals)) if div_vals else 0.0
        query_novelty_mean = (sum(novelty_vals) / len(novelty_vals)) if novelty_vals else 0.0
        cpof_mean = (sum(cpof_vals) / len(cpof_vals)) if cpof_vals else 0.0
        tokens_pruned_mean = (sum(pruned_vals) / len(pruned_vals)) if pruned_vals else 0.0
        adverse_clamped = max(0.0, min(1.0, float(adverse)))
        cognitive_tension = float(
            min(
                1.0,
                0.45 * min(1.0, jepa_div_mean) + 0.35 * adverse_clamped + 0.20 * min(1.0, cpof_mean),
            )
        )
        return {
            "window_events": len(events),
            "jepa_divergence_mean": jepa_div_mean,
            "query_novelty_mean": query_novelty_mean,
            "cpof_severity_mean": cpof_mean,
            "tokens_pruned_mean": tokens_pruned_mean,
            "cognitive_tension": cognitive_tension,
        }

    async def _telemetry_feedback_loop(self) -> None:
        """V162 Faza 3: metryka jako NARZĄD ZMYSŁÓW — zamknięta pętla decyzyjna.

        CYKL: read_telemetry_window(okno) → tensor statystyki (jepa_divergence
        mean z zdarzeń recall/state) → homeostaza (adverse_half_life_rate z EWMA
        odrzuceń) → REALNA korekta progu admission (`self._gate_threshold`)
        i intensywności chłodzenia (hot_buffer TTL skaluje się odwrotnie do
        napięcia poznawczego). Filar II: wartości nie są logowane 'w próżni' —
        modulują następną decyzję retrievalu. Zero-swallow: każdy wyjątek
        ląduje w [TELEMETRY:FEEDBACK:ERROR].
        """
        interval_s = float(os.environ.get("ATLAS_TELEMETRY_FEEDBACK_INTERVAL_S", "60"))
        window_s = float(os.environ.get("ATLAS_TELEMETRY_WINDOW_S", "900"))
        d = self._daemon
        while not d._stopping:
            try:
                await asyncio.sleep(interval_s)
                if d._stopping:
                    break
                with request_context_scope(session_id="telemetry_feedback"):
                    events = read_telemetry_window(window_s=window_s)
                    if not events:
                        continue
                    homeo = get_cognitive_homeostasis_metrics()
                    adverse = float(homeo.get("adverse_half_life_rate", 0.0) or 0.0)
                    stats = self._compute_feedback_stats(events, adverse=adverse)
                    # Korekta progu: wysoka divergencja + wysoka adverse rate = chłodzenie
                    # (bardziej konserwatywny admission); niska = śmiały retrieval.
                    base_thr = float(os.environ.get("ATLAS_RECALL_GATE_BASE", "0.40"))
                    jepa_div = float(stats["jepa_divergence_mean"])
                    cognitive_tension = float(stats["cognitive_tension"])
                    eng_obj = getattr(d, "engine", None)
                    last_unc = (getattr(eng_obj, "_last_uncertainty", None) if eng_obj is not None else None) or {}
                    u_epist = float(last_unc.get("u_epist_nats", 0.0) or 0.0)
                    u_contra = float(last_unc.get("u_contra_nats", 0.0) or 0.0)
                    cal_thr, _ = conformal_selective_threshold(
                        base_threshold=base_thr,
                        adverse_rate=adverse,
                        u_epist_nats=u_epist,
                        u_contra_nats=u_contra,
                        jepa_divergence=jepa_div,
                    )
                    d._gate_threshold = cal_thr
                    # Preserve the learned PID controller: telemetry calibration may update
                    # the gate only before any feedback has trained the controller. After
                    # training, its quantile is authoritative and is persisted on stop.
                    if d.prefetch_engine is not None:
                        pid = d.prefetch_engine._conformal_pid
                        if int(pid.steps or 0) <= 0:
                            pid.quantile = d._gate_threshold
                            d.prefetch_engine._last_conformal_quantile = d._gate_threshold
                        else:
                            d._gate_threshold = float(pid.quantile)
                    d._last_telemetry_stats = stats

                    # V192: Dynamic cognitive tension scaling for working memory
                    if getattr(d, "hot_buffer", None) is not None:
                        d.hot_buffer.ttl_seconds = max(180.0, min(1800.0, 900.0 / (1.0 + cognitive_tension)))

                    now_ts = time.time()
                    # R5-1 LANE C: autonomous sleep is dispatched on sleep_ctrl (the owner of
                    # the consolidation cycle). The old guard hasattr(d, "_handle_trigger...")
                    # could never fire — that method lives on SleepController, not on the daemon.
                    sleep_ctrl = getattr(d.container, "sleep_ctrl", None) if d.container is not None else None
                    sleep_trigger = getattr(sleep_ctrl, "_handle_trigger_sleep_consolidation", None) if sleep_ctrl is not None else None
                    last_sleep = float(getattr(sleep_ctrl, "_last_sleep_timestamp", 0.0) or 0.0)
                    is_sleeping = bool(getattr(sleep_ctrl, "_is_sleeping", False)) or bool(getattr(d, "_is_sleeping", False))
                    if cognitive_tension > 0.75 and (now_ts - last_sleep) > 300.0 and not is_sleeping and sleep_trigger is not None:
                        log_event("server.telemetry", "INFO",
                                  "[TELEMETRY:AUTONOMOUS_SLEEP] Triggering sleep consolidation due to high cognitive tension (tension=%.4f)",
                                  cognitive_tension)
                        d._track_bg_task(
                            sleep_trigger({"trigger_source": "high_cognitive_tension"}),
                            label="autonomous_sleep",
                        )

                    # V260/V286: Histereza stanu niezmienionego — tłumienie spamu identycznych rekordów co 60s
                    current_sig = (
                        int(stats["window_events"]),
                        round(float(stats["jepa_divergence_mean"]), 4),
                        round(float(adverse), 4),
                        round(float(d._gate_threshold), 3),
                    )
                    is_unchanged = current_sig == getattr(d, "_last_telemetry_sig", None)
                    last_log_ts = float(getattr(d, "_last_telemetry_log_ts", 0.0) or 0.0)
                    if not is_unchanged or (now_ts - last_log_ts) >= 600.0:
                        d._last_telemetry_log_ts = now_ts
                        d._last_telemetry_events = stats["window_events"]
                        d._last_telemetry_sig = current_sig
                        fb_msg = self.format_feedback_line(
                            window_events=int(stats["window_events"]),
                            jepa_divergence_mean=float(stats["jepa_divergence_mean"]),
                            cpof_severity_mean=float(stats["cpof_severity_mean"]),
                            tokens_pruned_mean=float(stats["tokens_pruned_mean"]),
                            adverse=adverse,
                            gate_threshold=float(d._gate_threshold),
                            cognitive_tension=cognitive_tension,
                        )
                        log_event("server.telemetry", "INFO", fb_msg)
            except (RuntimeError, OSError, ValueError, KeyError) as fb_exc:
                log_event("server.telemetry", "ERROR",
                          "[TELEMETRY:FEEDBACK:ERROR] %r", fb_exc,
                          fields={"subsystem": "server.telemetry",
                                  "error_type": type(fb_exc).__name__,
                                  "error_repr": repr(fb_exc)[:200]})

    async def _handle_client(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        """Handles an incoming client connection with length-prefixed JSON-RPC 2.0 messages."""
        d = self._daemon
        d._active_writers.add(writer)
        try:
            while d._serving:
                try:
                    length_bytes = await asyncio.wait_for(reader.readexactly(4), timeout=60.0)
                except asyncio.TimeoutError:
                    d._client_timeouts = int(getattr(d, "_client_timeouts", 0)) + 1
                    log_event(
                        "server.atlas_daemon",
                        "INFO",
                        "Client idle read timeout after 60s (count=%d); closing connection",
                        d._client_timeouts,
                    )
                    break

                # V160 [Filar III — ścisły kontrakt binarny]: żadnego zgadywania
                # prefiksów HTTP/JSON. Ramka = uint32 BE. Pierwsze 4 bajty
                # MUSZĄ deserializować się na sensowną długość (1..16MB).
                # Wykrywanie ścieżki tekstowej = czysto BINARY: wszystkie 4 bajty
                # w zakresie drukowalnego ASCII (0x20-0x7E) NIE MOGĄ być prawną
                # małą ramką JSON-RPC dla rozważnej granicy => framing violation.
                (msg_len,) = struct.unpack(">I", length_bytes)
                printable_ascii = all(0x20 <= b <= 0x7E for b in length_bytes)
                # V160: trzy odrębne gałęzie framing-violation, żeby odtworzyć werbatym
                # stare komunikaty log_event (V148 caplog-substring assertions):
                #   printable ASCII (HTTP/JSON) → "Incompatible un-framed payload on UDS socket"
                #   msg_len > 16MB               → "parsed msg_len=%d bytes exceeds 16MB ceiling."
                #   msg_len == 0                 → własny zero-length komunikat
                if printable_ascii:
                    extra_sample = b""
                    try:
                        extra_sample = await asyncio.wait_for(reader.read(12), timeout=0.05)
                    except (RuntimeError, OSError, ValueError, KeyError) as exc:
                        # V159 [REPORTED SWALLOW][hot-path] sample-read timeout; WARN emitowany poniżej.
                        log_event("server.atlas_daemon", "WARNING",
                                  "[SWALLOW:unframed-sample-read-failed] %r", exc,
                                  fields={"subsystem": "server.atlas_daemon",
                                          "error_type": type(exc).__name__,
                                          "error_repr": repr(exc)[:200],
                                          "swallow_decision": "hot_path_continue_warning_below"})
                    sample_bytes = length_bytes + extra_sample
                    log_event('server.atlas_daemon', 'WARNING',
                        '[IPC:CLIENT] Framing violation: Incompatible un-framed payload on UDS socket. Raw header hex: %s',
                        sample_bytes.hex())
                    try:
                        err_payload = _encode_rpc_json({
                            "jsonrpc": "2.0",
                            "error": {
                                "code": -32600,
                                "message": "Invalid Request: missing 4-byte BE length prefix",
                            },
                            "id": None,
                        })
                        writer.write(struct.pack(">I", len(err_payload)) + err_payload)
                        await asyncio.wait_for(writer.drain(), timeout=1.0)
                    except (RuntimeError, OSError, ValueError, KeyError) as _drain_exc:
                        log_event("server.atlas_daemon", "WARNING", "Drain error writing framing error: %s", _drain_exc)
                    _homeostasis_update("framing_violation")
                    break
                if msg_len > MAX_RPC_PAYLOAD_BYTES:
                    log_event('server.atlas_daemon', 'WARNING',
                        '[IPC:CLIENT] Framing violation: parsed msg_len=%d bytes exceeds %d ceiling. Raw header hex: %s',
                        msg_len, MAX_RPC_PAYLOAD_BYTES, length_bytes.hex())
                    try:
                        err_payload = _encode_rpc_json({
                            "jsonrpc": "2.0",
                            "error": {
                                "code": -32602,
                                "message": f"Invalid params: payload exceeds {MAX_RPC_PAYLOAD_BYTES} ceiling",
                            },
                            "id": None,
                        })
                        writer.write(struct.pack(">I", len(err_payload)) + err_payload)
                        await asyncio.wait_for(writer.drain(), timeout=1.0)
                    except (RuntimeError, OSError, ValueError, KeyError) as _drain_exc:
                        log_event("server.atlas_daemon", "WARNING", "Drain error writing oversize error: %s", _drain_exc)
                    _homeostasis_update("framing_error")
                    break
                if msg_len == 0:
                    log_event('server.atlas_daemon', 'WARNING',
                        '[IPC:CLIENT] Framing violation: parsed msg_len=0 bytes (zero-length frame refused). Raw header hex: %s',
                        length_bytes.hex())
                    try:
                        err_payload = _encode_rpc_json({
                            "jsonrpc": "2.0",
                            "error": {
                                "code": -32602,
                                "message": "Invalid params: zero-length frame refused",
                            },
                            "id": None,
                        })
                        writer.write(struct.pack(">I", len(err_payload)) + err_payload)
                        await asyncio.wait_for(writer.drain(), timeout=1.0)
                    except (RuntimeError, OSError, ValueError, KeyError) as _drain_exc:
                        log_event("server.atlas_daemon", "WARNING", "Drain error writing zero-length frame error: %s", _drain_exc)
                    _homeostasis_update("framing_error")
                    break

                payload_bytes = await asyncio.wait_for(reader.readexactly(msg_len), timeout=30.0)
                try:
                    request_data = _decode_rpc_json(payload_bytes)
                except (RuntimeError, OSError, ValueError, KeyError) as parse_err:
                    log_event("server.daemon_io", "WARNING", "RPC payload decode parse error: %s", parse_err)
                    err_resp = JSONRPCResponse(
                        id=None,
                        error=JSONRPCError(code=PARSE_ERROR, message=f"Parse error: {parse_err}"),
                    )
                    resp_bytes = err_resp.model_dump_json().encode("utf-8")
                    writer.write(struct.pack(">I", len(resp_bytes)) + resp_bytes)
                    await writer.drain()
                    continue

                if isinstance(request_data, list):
                    if not request_data:
                        empty_resp = JSONRPCResponse(
                            id=None,
                            error=JSONRPCError.invalid_request("Batch cannot be empty"),
                        )
                        resp_bytes = empty_resp.model_dump_json().encode("utf-8")
                        writer.write(struct.pack(">I", len(resp_bytes)) + resp_bytes)
                        await writer.drain()
                    else:
                        responses: list[JSONRPCResponse] = []
                        for req in request_data:
                            resp = await d._dispatch_rpc(req)
                            if resp is not None:
                                responses.append(resp)
                        if responses:
                            batch_data = [resp.model_dump() for resp in responses]
                            batch_bytes = _encode_rpc_json(batch_data)
                            writer.write(struct.pack(">I", len(batch_bytes)) + batch_bytes)
                            await writer.drain()
                else:
                    response = await d._dispatch_rpc(request_data)
                    if response is not None:
                        try:
                            response_bytes = response.model_dump_json().encode("utf-8")
                        except (UnicodeEncodeError, UnicodeError):
                            safe_data = response.model_dump()
                            response_bytes = _encode_rpc_json(safe_data)
                        response_prefix = struct.pack(">I", len(response_bytes))
                        writer.write(response_prefix + response_bytes)
                        await writer.drain()
        except (asyncio.IncompleteReadError, ConnectionResetError, BrokenPipeError):
            # T2: normal UDS client close (EOF / 0 bytes) is a non-event —
            # counted, never logged to daemon.log / module_events (AST Rule 7
            # bans DEBUG swallows, Rule 4 bans silent ones in this module).
            # Real failures fall through to the ERROR handler below.
            self._normal_client_closes += 1
        except (RuntimeError, OSError, ValueError, KeyError, AttributeError, TypeError, LookupError, sqlite3.Error, ArithmeticError, UnicodeError) as exc:
            log_event("server.atlas_daemon", "ERROR", "Exception handling client connection: %s", exc)
        finally:
            d._active_writers.discard(writer)
            try:
                writer.close()
                await asyncio.wait_for(writer.wait_closed(), timeout=5.0)
            except (RuntimeError, OSError, ValueError, KeyError) as exc:
                log_event('server.atlas_daemon', 'WARNING', 'Error closing client connection writer: %s', exc)


"""Atlas Micro-Sidecar Daemon executing JSON-RPC 2.0 requests via U"""



try:
    import uvloop
    HAS_UVLOOP = True
except ImportError:
    uvloop = None
    HAS_UVLOOP = False

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("ORT_DISABLE_ALL_PROVIDERS", "1")



# V327 (Wektor A / TRANSPORT): banner i limit strumienia UDS wiążą się z JEDNĄ
# kanoniczną stałą sufitu ramki (core.constants) — koniec driftu banner-vs-enforcement.



class AtlasRuntimeContainer(msgspec.Struct, gc=False, kw_only=True):
    """Zero-GC container composing runtime domain controllers and subsystems."""

    memory_ctrl: Any = None
    causal_ctrl: Any = None
    sensing_ctrl: Any = None
    sleep_ctrl: Any = None
    dispatcher: Any = None
    write_path: Any = None
    prefetch_engine: Any = None
    predictive_coder: Any = None


class AtlasDaemon:
    """Atlas Micro-Sidecar Daemon executing JSON-RPC 2.0 requests via Unix Domain Socket."""

    container: AtlasRuntimeContainer | None = None

    def __init__(
        self,
        socket_path: Path | str = DEFAULT_SOCKET_PATH,
        pid_path: Path | str = DEFAULT_PID_PATH,
        engine: Any | None = None,
        graph_client: Any | None = None,
        latent_buffer: Any | None = None,
        orchestrator: Any | None = None,
        shadow_worker: Any | None = None,
        *,
        causal_engine: Any | None = None,
        active_sensing: Any | None = None,
        gossip: Any | None = None,
        calibration_engine: Any | None = None,
        enable_calibrated_thresholds: bool | None = None,
        boot_matrix: list[tuple[str, str, str]] | None = None,
        hot_buffer: Any | None = None,
        write_path: Any | None = None,
    ) -> None:
        cfg = get_config()
        reset_telemetry_anomalies()
        self.socket_path = Path(socket_path) if str(socket_path) != str(DEFAULT_SOCKET_PATH) else cfg.socket_path
        self.pid_path = Path(pid_path) if str(pid_path) != str(DEFAULT_PID_PATH) else cfg.pid_path
        self.engine = engine
        self._boot_matrix = boot_matrix
        self._boot_health: SystemHealth | None = None
        self._mnemo_info: dict[str, Any] = {}
        self._needs_vector_reconcile: bool = False
        self._pending_mnemosyne_sync: tuple[Path, Path] | None = None
        self._reconcile_task: asyncio.Task[Any] | None = None
        self._ingest_task: asyncio.Task[Any] | None = None
        self.boot_validation: dict[str, Any] = {}
        self.enable_calibrated_thresholds = bool(
            cfg.enable_calibrated_thresholds
            if enable_calibrated_thresholds is None
            else enable_calibrated_thresholds
        )
        self.calibration_engine = calibration_engine
        self.graph_client = graph_client or (engine.graph if engine and hasattr(engine, "graph") else None)
        self.latent_buffer = latent_buffer or (engine.latent if engine and hasattr(engine, "latent") else None)
        self.orchestrator = orchestrator
        self.gossip = gossip
        self._init_cognitive_subsystems(cfg, engine, causal_engine, active_sensing, shadow_worker)

        self._server: asyncio.Server | None = None
        self._serving: bool = False
        self._stopping: bool = False
        self._active_writers: set[asyncio.StreamWriter] = set()

        self._last_memory_md_mtime: float = 0.0
        self._last_memory_md_sync_check: float = 0.0
        self._memory_md_task: asyncio.Task | None = None
        self._graph_hydration: dict[str, Any] = {}
        self._is_sleeping: bool = False
        self._gate_threshold: float = 0.40

        # L1 Cognitive Layer Domain Core
        self.hot_buffer = hot_buffer or HotBufferPolicy(maxlen=30, ttl_seconds=900.0)
        if self.engine is not None:
            self.engine.hot_buffer = self.hot_buffer

        self._attention_queue: "asyncio.Queue[dict[str, Any]]" = asyncio.Queue(maxsize=256)
        self._attention_task: asyncio.Task | None = None
        self._metrics_sink_task: asyncio.Task | None = None
        self._telemetry_feedback_task: asyncio.Task | None = None
        self._autonomous_sleep_task: asyncio.Task | None = None
        self._bg_tasks: set[asyncio.Task[Any]] = set()
        # R5-1 LANE C: wyłączny flock na czas życia demona (fd trzymany od start()
        # do stop(); kernel zwolni go tylko wraz ze śmiercią procesu).
        self._lifetime_lock_fd: int | None = None
        self._lifetime_lock_path: Path | None = None
        self._process_lock_handle: Any = None
        self._client_timeouts: int = 0
        self._read_rpc_executor: concurrent.futures.ThreadPoolExecutor | None = None
        self._stopping: bool = False
        self._hot_kv_buffer = self.hot_buffer
        self.conflict_arbiter = (
            self.engine.conflict_arbiter
            if self.engine is not None and self.engine.conflict_arbiter is not None
            else ConflictArbiter()
        )
        self._init_pipeline_and_dispatcher(write_path)

    def _track_bg_task(
        self,
        coro: Coroutine[Any, Any, Any],
        *,
        label: str = "daemon_bg",
    ) -> asyncio.Task[Any]:
        """Creates a background task with a strong reference and uncaught-exception logging."""
        task = asyncio.create_task(coro)
        self._bg_tasks.add(task)

        def _on_done(done_task: asyncio.Task[Any]) -> None:
            self._bg_tasks.discard(done_task)
            if done_task.cancelled():
                return
            exc = done_task.exception()
            if exc is not None:
                log_event("server.atlas_daemon", "ERROR", "Background task '%s' failed: %r", label, exc)

        task.add_done_callback(_on_done)
        return task

    def _init_cognitive_subsystems(
        self,
        cfg: Any,
        engine: Any | None,
        causal_engine: Any | None,
        active_sensing: Any | None,
        shadow_worker: Any | None,
    ) -> None:
        if self.enable_calibrated_thresholds and self.calibration_engine is None:
            try:
                self.calibration_engine = CalibrationEngine(enabled=True)
            except (RuntimeError, OSError, ValueError, KeyError) as ce_exc:
                log_event('server.atlas_daemon', 'WARNING', 'Failed to auto-init CalibrationEngine in daemon: %s', ce_exc)
                self.calibration_engine = None
        self.causal_engine = causal_engine
        if self.causal_engine is None and self.graph_client is not None:
            try:
                self.causal_engine = RetroCausalEngine(
                    graph_client=self.graph_client,
                    latent_buffer=self.latent_buffer,
                )
            except (RuntimeError, OSError, ValueError, KeyError) as ce_err:
                log_event('server.atlas_daemon', 'WARNING', 'Could not auto-create RetroCausalEngine: %s', ce_err)
        if engine is not None and self.causal_engine is not None:
            engine.causal_engine = self.causal_engine
            if hasattr(engine, "write_path") and engine.write_path is not None:
                engine.write_path.causal_engine = self.causal_engine
        self.active_sensing = active_sensing
        if self.active_sensing is None:
            try:
                self.active_sensing = ActiveSensingEngine()
            except (RuntimeError, OSError, ValueError, KeyError) as as_err:
                log_event('server.atlas_daemon', 'WARNING', 'Could not auto-create ActiveSensingEngine: %s', as_err)
        self.shadow_worker = shadow_worker
        if self.shadow_worker is None and self.orchestrator is not None:
            if cfg.shadow_worker_enabled:
                try:
                    self.shadow_worker = OmniRouteShadowWorker(orchestrator=self.orchestrator)
                except (RuntimeError, OSError, ValueError, KeyError) as sw_err:
                    log_event('server.atlas_daemon', 'WARNING', 'Could not auto-create OmniRouteShadowWorker: %s', sw_err)
                    self.shadow_worker = None
        if self.shadow_worker is not None and self.orchestrator is not None:
            self.orchestrator.shadow_extractor = self.shadow_worker._extract_spo
        # V365: hydratacja frontier — engine odtwarza utrwalone domenowe zapytania OED w poczuciu aktywnym
        # i zapamiętuje referencję, żeby sen/stop zapisał frontier z powrotem (zero amnezji po restarcie).
        if self.engine is not None and self.active_sensing is not None:
            try:
                self.engine.attach_active_sensing(self.active_sensing)
            except (RuntimeError, OSError, ValueError, KeyError, AttributeError) as attach_err:
                log_event('server.atlas_daemon', 'WARNING', 'attach_active_sensing failed: %s', attach_err)
        self.session_hook = None
        if self.engine is not None:
            try:
                self.session_hook = HermesSessionHook(self.engine)
            except (RuntimeError, OSError, ValueError, KeyError) as sh_err:
                log_event('server.atlas_daemon', 'WARNING', 'Could not auto-create HermesSessionHook: %s', sh_err)

    def _init_pipeline_and_dispatcher(self, write_path: Any | None) -> None:
        self.predictive_coder = PredictiveCoder(
            engine=self.engine,
            causal_engine=self.causal_engine,
            active_sensing=self.active_sensing,
        )
        orch = self.orchestrator
        eng = self.engine
        ce = self.causal_engine
        if orch is not None and self.enable_calibrated_thresholds:
            orch.enable_calibrated_thresholds = True
            if getattr(orch, "calibration_engine", None) is None:
                orch.calibration_engine = self.calibration_engine
        self.prefetch_engine = PrefetchEngine(
            engine=eng,
            calibration_engine=self.calibration_engine,
            default_token_budget=1500,
        )
        self.prefetch_engine._conformal_pid.quantile = self._gate_threshold
        self.prefetch_engine._last_conformal_quantile = self._gate_threshold
        # V365: attach PO nadpisaniu kwantyla przez default gate — utrwalony stan PID ma pierwszeństwo.
        if eng is not None:
            try:
                eng.attach_prefetch_engine(self.prefetch_engine)
            except (RuntimeError, OSError, ValueError, KeyError, AttributeError) as attach_err:
                log_event('server.atlas_daemon', 'WARNING', 'attach_prefetch_engine failed: %s', attach_err)
        wp = write_path or EpistemicWritePath(
            kv_store=getattr(eng, "kv", None) if eng is not None else None,
            graph_store=self.graph_client or (getattr(eng, "graph", None) if eng is not None else None),
            hot_buffer=self.hot_buffer,
            conflict_arbiter=self.conflict_arbiter,
            vector_store=getattr(eng, "vector_store", None) if eng is not None else None,
            ttt_layer=getattr(eng, "ttt", None) if eng is not None else None,
            jepa_buffer=self.latent_buffer or (getattr(eng, "latent", None) if eng is not None else None),
            causal_engine=ce,
            engine=eng,
        )
        self.write_path = wp
        if wp is not None:
            if getattr(wp, "engine", None) is None and eng is not None:
                wp.engine = eng
            if getattr(wp, "ttt_layer", None) is None and eng is not None:
                wp.ttt_layer = getattr(eng, "ttt", None)
            if getattr(wp, "jepa_buffer", None) is None and self.latent_buffer is not None:
                wp.jepa_buffer = self.latent_buffer
            if getattr(wp, "causal_engine", None) is None and ce is not None:
                wp.causal_engine = ce
        if ce is not None and getattr(ce, "write_path", None) is None:
            ce.write_path = wp
        as_eng = self.active_sensing
        if as_eng is not None and getattr(as_eng, "write_path", None) is None:
            as_eng.write_path = wp

        # Explicit Domain Controllers Composition
        self.memory_ctrl = MemoryController(
            engine=self.engine,
            write_path=self.write_path,
            prefetch_engine=self.prefetch_engine,
            hot_buffer=self.hot_buffer,
            calibration_engine=self.calibration_engine,
            orchestrator=self.orchestrator,
            enable_calibrated_thresholds=self.enable_calibrated_thresholds,
            daemon=self,
        )
        self.causal_ctrl = CausalController(
            engine=self.engine,
            causal_engine=self.causal_engine,
            graph_client=self.graph_client,
            latent_buffer=self.latent_buffer,
            daemon=self,
        )
        self.sensing_ctrl = SensingController(
            engine=self.engine,
            active_sensing=self.active_sensing,
            shadow_worker=self.shadow_worker,
            predictive_coder=self.predictive_coder,
            attention_queue=self._attention_queue,
            daemon=self,
        )
        self.sleep_ctrl = SleepController(
            engine=self.engine,
            write_path=self.write_path,
            latent_buffer=self.latent_buffer,
            shadow_worker=self.shadow_worker,
            causal_engine=self.causal_engine,
            daemon=self,
        )

        # Wire JsonRpcDispatcher from composed controllers
        handlers: dict[str, Any] = {}
        handlers.update(self.memory_ctrl.get_handlers())
        handlers.update(self.causal_ctrl.get_handlers())
        handlers.update(self.sensing_ctrl.get_handlers())
        handlers.update(self.sleep_ctrl.get_handlers())
        # V221 (F-80): UDS-owy alias 'recall' -> pełna ścieżka atlas_recall
        handlers["recall"] = self.memory_ctrl._handle_atlas_recall
        handlers["get_agent_metrics"] = self._handle_get_agent_metrics
        self.dispatcher = JsonRpcDispatcher(handlers)
        self._handlers: dict[str, Callable[[dict[str, Any]], Coroutine[Any, Any, Any]]] = self.dispatcher.handlers
        self.container = AtlasRuntimeContainer(
            memory_ctrl=self.memory_ctrl,
            causal_ctrl=self.causal_ctrl,
            sensing_ctrl=self.sensing_ctrl,
            sleep_ctrl=self.sleep_ctrl,
            dispatcher=self.dispatcher,
            write_path=self.write_path,
            prefetch_engine=self.prefetch_engine,
            predictive_coder=self.predictive_coder,
        )
        self._seed_hot_kv_buffer()
        self.io_handler = DaemonIOHandler(self)

    async def _telemetry_feedback_loop(self) -> None:
        handler = self.__dict__.get("io_handler") or DaemonIOHandler(self)
        await handler._telemetry_feedback_loop()

    async def _handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        handler = self.__dict__.get("io_handler") or DaemonIOHandler(self)
        await handler._handle_client(reader, writer)

    async def _handle_get_agent_metrics(self, params):
        """V159.5: agent metrics + homeostaza widoczna dla orkiestratora."""
        path = (params or {}).get("path")
        out = aggregate_metrics(path)
        out["homeostasis"] = get_cognitive_homeostasis_metrics()
        return out

    def _seed_hot_kv_buffer(self) -> None:
        """Seeds working memory hot buffer from persistent SQLite KV store upon startup (Finding F-4)."""
        hb = self.hot_buffer
        if len(getattr(hb, "_buffer", [])) > 0:
            return
        eng = self.engine
        kv_store = getattr(eng, "kv", None) if eng is not None else None
        if kv_store is None or not callable(getattr(kv_store, "get_recent_sync", None)):
            return
        try:
            self.hot_buffer.seed_from_kv(kv_store, max_age_seconds=900.0, limit=25)
        except (RuntimeError, OSError, ValueError, KeyError) as exc:
            log_event('server.atlas_daemon', 'WARNING', 'Failed to seed hot_buffer from KV store: %s', exc)

    async def _self_grounding_intrinsic_records(self) -> int:
        """Seeds canonical intrinsic module assertions cleanly without synthetic warmup."""
        return await self_grounding_intrinsic_records(self)

    def _log_boot_health_transition(self, prev_status: SubsystemStatus) -> None:
        if self._boot_health is None or self._boot_health.status == prev_status:
            return
        lvl = "INFO" if self._boot_health.status == SubsystemStatus.READY else "WARNING"
        active_ctx = current_request_context()
        emit_typed_event(
            LifecycleEvent(
                eid=make_eid(),
                cid=active_ctx.cid,
                pid=os.getpid(),
                session_id=active_ctx.session_id,
                subsystem="runtime.boot_dag",
                level=lvl.lower(),
                component="system_health",
                tier="SYSTEM",
                status=self._boot_health.status.value,
                outcome="failed" if self._boot_health.status == SubsystemStatus.FAILED else "ok",
                duration_ms=round(self._boot_health.total_duration_ms, 3),
                detail=(
                    f"mandatory={self._boot_health.mandatory_ready}/{self._boot_health.mandatory_total} "
                    f"optional_disabled={self._boot_health.optional_disabled} reconciling={len(self._boot_health.reconciling)}"
                ),
                error=",".join(self._boot_health.failed),
                mono_ns=time.monotonic_ns(),
                epoch_s=round(time.time(), 3),
            )
        )

    async def _run_post_listen_reconcile_worker(self) -> None:
        """Post-listen ReconcileWorker bringing vector/graph parity to READY cleanly."""
        if self.engine is None:
            return
        with request_context_scope(session_id="boot"):
            kv = self.engine.kv
            vec = self.engine.vector_store
            graph = self.graph_client or self.engine.graph
            wp = self.write_path or self.engine.write_path
            try:
                if self._needs_vector_reconcile and kv is not None and vec is not None:
                    rep_vec = await asyncio.to_thread(reconcile_vector_index_with_kv, kv, vec)
                    if graph is not None:
                        await asyncio.to_thread(reconcile_graph_index_with_kv, kv, graph, wp)
                    if self._boot_health is not None:
                        prev_status = self._boot_health.status
                        n_vec = int(rep_vec.get("vectors_count", len(vec.index)))
                        n_kv = int(rep_vec.get("active_kv_count", 0))
                        new_status = SubsystemStatus.READY if rep_vec.get("parity", True) else SubsystemStatus.DEGRADED
                        self._boot_health = update_component_status(
                            self._boot_health,
                            "vector_engine",
                            new_status,
                            f"vectors={n_vec}/{n_kv} parity={rep_vec.get('parity', True)}",
                        )
                        self.boot_validation = self._boot_health.to_boot_validation_dict(mnemosyne=self._mnemo_info)
                        self._log_boot_health_transition(prev_status)
                    self._needs_vector_reconcile = False
                await self._self_grounding_intrinsic_records()
            except asyncio.CancelledError:
                raise
            except (sqlite3.Error, RuntimeError, OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
                log_event("server.atlas_daemon", "WARNING", "[POST_LISTEN:RECONCILE] Worker failed: %s", exc)
                if self._boot_health is not None:
                    self._boot_health = update_component_status(
                        self._boot_health,
                        "vector_engine",
                        SubsystemStatus.DEGRADED,
                        f"reconcile_failed: {exc}",
                        error=f"{type(exc).__name__}: {exc}",
                    )
                    self.boot_validation = self._boot_health.to_boot_validation_dict(mnemosyne=self._mnemo_info)

    async def _run_post_listen_ingest_worker(self) -> None:
        """Post-listen IngestWorker syncing MEMORY.md & Mnemosyne DB without blocking socket listen."""
        pending = self._pending_mnemosyne_sync
        if pending is None or self.engine is None:
            return
        with request_context_scope(session_id="boot"):
            if self._reconcile_task is not None and not self._reconcile_task.done():
                await self._reconcile_task
            mnemo_db, mem_md = pending
            try:
                ingester = MnemosyneIngestEngine(db_path=mnemo_db, memory_md_path=mem_md)
                if ingester.is_available:
                    await asyncio.to_thread(ingester.sync_memory_md_into_engine, self.engine)
                    sync_res = await asyncio.to_thread(ingester.sync_into_atlas_engine, self.engine, None, True)
                    kv = self.engine.kv
                    vec = self.engine.vector_store
                    graph = self.graph_client or self.engine.graph
                    wp = self.write_path or self.engine.write_path
                    if kv is not None and vec is not None:
                        await asyncio.to_thread(reconcile_vector_index_with_kv, kv, vec)
                    if kv is not None and graph is not None:
                        await asyncio.to_thread(reconcile_graph_index_with_kv, kv, graph, wp)
                    ing_cnt = int((sync_res or {}).get("ingested", 0)) if hasattr(sync_res, "get") else 0
                    if self._boot_health is not None:
                        prev_status = self._boot_health.status
                        self._boot_health = update_component_status(
                            self._boot_health,
                            "mnemosyne_bridge",
                            SubsystemStatus.READY,
                            f"sync=active ingested={ing_cnt}",
                        )
                        self.boot_validation = self._boot_health.to_boot_validation_dict(mnemosyne=self._mnemo_info)
                        self._log_boot_health_transition(prev_status)
                elif self._boot_health is not None:
                    prev_status = self._boot_health.status
                    self._boot_health = update_component_status(
                        self._boot_health,
                        "mnemosyne_bridge",
                        SubsystemStatus.DISABLED,
                        "mnemosyne.db absent",
                    )
                    self.boot_validation = self._boot_health.to_boot_validation_dict(mnemosyne=self._mnemo_info)
                    self._log_boot_health_transition(prev_status)
            except asyncio.CancelledError:
                raise
            except (sqlite3.Error, RuntimeError, OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
                log_event("server.atlas_daemon", "WARNING", "[POST_LISTEN:INGEST] Mnemosyne worker failed: %s", exc)
                if self._boot_health is not None:
                    self._boot_health = update_component_status(
                        self._boot_health,
                        "mnemosyne_bridge",
                        SubsystemStatus.FAILED,
                        f"sync_failed: {exc}",
                        error=f"{type(exc).__name__}: {exc}",
                    )
                    self.boot_validation = self._boot_health.to_boot_validation_dict(mnemosyne=self._mnemo_info)

    @classmethod
    def create_default(
        cls,
        socket_path: Path | str = DEFAULT_SOCKET_PATH,
        pid_path: Path | str = DEFAULT_PID_PATH,
        atlas_dir: (Path | str) | None = None,
        ingest_mnemosyne_on_start: bool = True,
        allow_degraded: bool | None = None,
        **kwargs: Any,
    ) -> AtlasDaemon:
        """Instantiates a full-throttle AtlasDaemon with HybridMemoryEngine and Mnemosyne Ingestion."""
        return create_default_daemon(
            cls,
            socket_path=socket_path,
            pid_path=pid_path,
            atlas_dir=atlas_dir,
            ingest_mnemosyne_on_start=ingest_mnemosyne_on_start,
            allow_degraded=allow_degraded,
            **kwargs,
        )

    def _acquire_lifetime_lock(self) -> None:
        """Takes an exclusive, non-blocking flock on atlas.lock for the daemon's whole lifetime.

        R5-1 LANE C root cause: no process ever HELD a lock — get_daemon_paths()/
        is_daemon_pid_alive() only probed candidates, so two daemons could bind the same
        socket (bootstrap flock is released before spawn returns). The lock path is the
        first get_daemon_paths() candidate (socket_path.with_suffix('.lock') == atlas.lock
        for atlas.sock) so probes see the real owner; the kernel releases it on death, so
        a crashed daemon never leaves a stale holder.
        """
        if self._lifetime_lock_fd is not None:
            return
        try:
            lock_path = self.socket_path.with_suffix(".lock")
        except ValueError as suffix_err:
            log_event('server.atlas_daemon', 'WARNING', 'Lock suffix derivation failed for %s: %s — using name-suffix', self.socket_path, suffix_err)
            lock_path = self.socket_path.parent / f"{self.socket_path.name}.lock"
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        handle = self._process_lock_handle
        if handle is not None and hasattr(handle, "fileno"):
            try:
                if lock_path.exists():
                    st_h = os.fstat(handle.fileno())
                    st_p = os.stat(lock_path)
                    if (st_h.st_dev, st_h.st_ino) == (st_p.st_dev, st_p.st_ino):
                        self._lifetime_lock_path = lock_path
                        log_event("server.atlas_daemon", "INFO", "[BOOT] Adopted launcher exclusive atlas.lock: %s (pid=%d)", lock_path, os.getpid())
                        return
            except (OSError, ValueError) as adopt_exc:
                log_event("server.atlas_daemon", "WARNING", "Launcher lock handle adoption fallback for %s: %s", lock_path, adopt_exc)
        fd = os.open(str(lock_path), os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            os.close(fd)
            if exc.errno in (errno.EACCES, errno.EAGAIN):
                log_event('server.atlas_daemon', 'ERROR', 'Exclusive atlas.lock is already held: %s (%s)', lock_path, exc)
                raise RuntimeError(f"AtlasDaemon is already running: atlas.lock {lock_path} is flock-held by a live daemon") from exc
            log_event('server.atlas_daemon', 'ERROR', 'Lifetime lock acquisition failed at %s: %s', lock_path, exc)
            raise
        self._lifetime_lock_fd = fd
        self._lifetime_lock_path = lock_path
        try:
            os.ftruncate(fd, 0)
            os.write(fd, (f"{os.getpid()}\n").encode("utf-8"))
            os.fsync(fd)
        except OSError as stamp_err:
            log_event('server.atlas_daemon', 'WARNING', 'Lifetime lock PID stamp failed (lock still held): %s', stamp_err)
        log_event('server.atlas_daemon', 'INFO', '[BOOT] Exclusive atlas.lock acquired: %s (pid=%d)', lock_path, os.getpid())

    def _release_lifetime_lock(self) -> None:
        """Unlocks and closes the lifetime lock descriptor without unlinking its inode."""
        fd = self._lifetime_lock_fd
        handle = self._process_lock_handle
        self._lifetime_lock_fd = None
        self._process_lock_handle = None
        self._lifetime_lock_path = None
        if fd is not None:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError as exc:
                log_event("server.atlas_daemon", "ERROR", "Lifetime lock unlock failed: %s", exc)
                raise
            finally:
                try:
                    os.close(fd)
                except OSError as exc:
                    log_event("server.atlas_daemon", "ERROR", "Lifetime lock close failed: %s", exc)
                    raise
        elif handle is not None:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            except (OSError, ValueError) as exc:
                log_event("server.atlas_daemon", "WARNING", "Adopted launcher lock unlock note: %s", exc)
            finally:
                try:
                    handle.close()
                except (OSError, ValueError) as exc:
                    log_event("server.atlas_daemon", "WARNING", "Adopted launcher lock close note: %s", exc)

    async def start(self) -> None:
        """Starts the Unix Domain Socket server and writes the PID file."""
        if self._serving:
            return
        self._acquire_lifetime_lock()
        try:
            await self._start_locked()
        except (RuntimeError, OSError, ValueError, TypeError, KeyError, AttributeError, sqlite3.Error) as start_exc:
            log_event("server.atlas_daemon", "ERROR", "Daemon start failed after lifetime lock acquisition: %s", start_exc)
            self._release_lifetime_lock()
            raise

    async def _start_locked(self) -> None:
        """Starts runtime services while the daemon lifetime flock is held."""
        with request_context_scope(session_id="boot"):
            set_lifecycle_phase("BOOT")
            set_telemetry_daemon_owner(True)

            if hasattr(signal, "SIGHUP"):
                try:
                    signal.signal(signal.SIGHUP, signal.SIG_IGN)
                except (ValueError, OSError) as sighup_err:
                    log_event('server.atlas_daemon', 'WARNING', 'Failed ignoring SIGHUP: %s', sighup_err)

            try:
                pa.set_cpu_count(1)
                pa.set_io_thread_count(1)
                loop = asyncio.get_running_loop()
                loop.set_default_executor(concurrent.futures.ThreadPoolExecutor(max_workers=3, thread_name_prefix="atlas_pool_"))
                if self._read_rpc_executor is None:
                    self._read_rpc_executor = concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix="atlas_read_")
            except (RuntimeError, OSError, ValueError, KeyError) as pool_exc:
                log_event('server.atlas_daemon', 'WARNING', 'ThreadPoolExecutor initialization notice: %s', pool_exc)

            self._seed_hot_kv_buffer()

            self._check_and_write_pid()

            if self.socket_path.exists():
                try:
                    self.socket_path.unlink()
                except OSError as exc:
                    log_event('server.atlas_daemon', 'WARNING', 'Could not unlink existing socket %s: %s', self.socket_path, exc)

            if self.engine is not None and hasattr(self.engine, "kv") and self.engine.kv is not None:
                if hasattr(self.engine.kv, "verify_audit_log_sync"):
                    try:
                        is_valid, broken_seq = self.engine.kv.verify_audit_log_sync(deep=False)
                        if not is_valid:
                            log_event(
                                "server.atlas_daemon",
                                "WARNING",
                                "Immutable audit integrity check failed on startup (broken at seq %s); historical chain preserved unmodified.",
                                broken_seq,
                            )
                    except (RuntimeError, OSError, ValueError, KeyError) as audit_exc:
                        log_event("server.atlas_daemon", "WARNING", "Failed to verify audit chain on startup: %s", audit_exc)

            self.socket_path.parent.mkdir(parents=True, exist_ok=True)
            await self.container.causal_ctrl._hydrate_graph_from_disk()

            if self._boot_health is not None and not self.boot_validation:
                self.boot_validation = self._boot_health.to_boot_validation_dict(mnemosyne=self._mnemo_info)

        # Create UDS listener and background tasks outside boot RequestContext so asyncio
        # never captures session_id="boot" into _handle_client or background worker tasks.
        self._server = await asyncio.start_unix_server(
            self._handle_client,
            path=str(self.socket_path),
            limit=MAX_UDS_FRAME_CEILING_BYTES,
        )
        self._serving = True
        self._stopping = False
        set_lifecycle_phase("RUNTIME")
        health_label = self._boot_health.status.value if self._boot_health is not None else str((self.boot_validation or {}).get("status", "READY"))
        with request_context_scope(session_id="boot"):
            log_event(
                'server.atlas_daemon',
                'INFO',
                '[BOOT] AtlasDaemon UDS listener online on %s (daemon_pid=%d, health=%s)',
                self.socket_path,
                os.getpid(),
                health_label,
            )
            boot_ctx = current_request_context()
            emit_typed_event(
                LifecycleEvent(
                    eid=make_eid(),
                    cid=boot_ctx.cid,
                    pid=os.getpid(),
                    session_id=boot_ctx.session_id,
                    subsystem="runtime.daemon",
                    level="info",
                    component="uds_server",
                    tier="MANDATORY",
                    status=health_label,
                    outcome="ok",
                    duration_ms=0.0,
                    detail=f"socket={self.socket_path}",
                    error="",
                    mono_ns=time.monotonic_ns(),
                    epoch_s=round(time.time(), 3),
                )
            )

        if (self._needs_vector_reconcile or self.engine is not None) and self._reconcile_task is None:
            self._reconcile_task = asyncio.create_task(self._run_post_listen_reconcile_worker())

        if self._pending_mnemosyne_sync is not None and self._ingest_task is None:
            self._ingest_task = asyncio.create_task(self._run_post_listen_ingest_worker())

        if self._attention_task is None:
            self._attention_task = asyncio.create_task(self.container.sensing_ctrl._attention_consumer())

        sw = self.shadow_worker
        if sw is not None and getattr(sw, "_worker_task", None) is None:
            sw.start()
            with request_context_scope(session_id="boot"):
                log_event('server.atlas_daemon', 'DEBUG', 'Shadow worker task started (queue_max=%d)', getattr(sw.turn_queue, 'maxsize', -1))

        if self._memory_md_task is None and str(self.socket_path) == str(DEFAULT_SOCKET_PATH):
            self._memory_md_task = asyncio.create_task(self.container.memory_ctrl._start_memory_md_watcher())
        # V162 Faza 3: zadanie czytające własną telemetrię (Filar II — closed-loop) i
        # adaptujące decay_engine.prune_threshold do średniej rozbieżności JEPA w oknie.
        if self._telemetry_feedback_task is None:
            self._telemetry_feedback_task = asyncio.create_task(self._telemetry_feedback_loop())

        # V159.5 (Wektor II — Lock-Free Arena): start asynchronicznego workera
        # spuszczającego UnifiedArrowRing telemetryczny do Arrow IPC WAL / Parquet.
        if self._metrics_sink_task is None:
            self._metrics_sink_task = asyncio.create_task(metrics_sink_worker(interval_s=0.25))
            with request_context_scope(session_id="boot"):
                log_event('server.atlas_daemon', 'INFO', '[BOOT] Telemetry sink worker started (interval=0.25s, ring_cap=8192)')

        # V328-E: autonomiczna pętla tła snu (quota zapisów / idle) — re-entrancy przez _is_sleeping.
        container = self.container
        _sleep_ctrl = getattr(container, "sleep_ctrl", None) if container is not None else None
        if self._autonomous_sleep_task is None and _sleep_ctrl is not None and hasattr(_sleep_ctrl, "_autonomous_sleep_watcher"):
            self._autonomous_sleep_task = asyncio.create_task(_sleep_ctrl._autonomous_sleep_watcher())
            with request_context_scope(session_id="boot"):
                log_event('server.atlas_daemon', 'INFO', '[BOOT] Autonomous sleep watcher started')

    async def _cancel_background_tasks(self) -> None:
        # R5-1 LANE C deterministic order: state-writing producers die first
        # (autonomous sleep + telemetry feedback mutate engine/PID state),
        # pure consumers (sinks) die last.
        tasks = [
            (self._autonomous_sleep_task, "Autonomous sleep"),
            (self._telemetry_feedback_task, "Telemetry feedback"),
            (self._attention_task, "Attention"),
            (self._memory_md_task, "Memory MD"),
            (self._ingest_task, "Ingest worker"),
            (self._reconcile_task, "Reconcile worker"),
            (self._metrics_sink_task, "Telemetry sink"),
        ]
        for task, name in tasks:
            if task is not None:
                task.cancel()
                try:
                    await task
                except (asyncio.CancelledError, RuntimeError, OSError, ValueError, KeyError) as task_err:
                    log_event('server.atlas_daemon', 'WARNING', '%s task cancellation handled: %s', name, task_err)
        self._reconcile_task = None
        self._ingest_task = None
        self._memory_md_task = None
        self._telemetry_feedback_task = None
        self._metrics_sink_task = None
        self._attention_task = None
        self._autonomous_sleep_task = None
        # R5-1 LANE C: _track_bg_task stragglers (e.g. an in-flight high-tension
        # sleep trigger) were previously never cancelled in stop().
        stray = [task for task in self._bg_tasks if not task.done()]
        for task in stray:
            task.cancel()
        for task in stray:
            try:
                await task
            except (asyncio.CancelledError, RuntimeError, OSError, ValueError, KeyError) as stray_err:
                log_event('server.atlas_daemon', 'WARNING', 'Background task cancellation handled: %s', stray_err)
        self._bg_tasks.clear()

    async def _close_underlying_stores(self) -> None:
        if self.engine is not None and hasattr(self.engine, "kv") and self.engine.kv is not None:
            try:
                await self.engine.kv.close()
            except (RuntimeError, OSError, ValueError, KeyError) as exc:
                log_event('server.atlas_daemon', 'WARNING', 'Error closing KV store during stop: %s', exc)

        eng = self.engine
        graph_store = getattr(eng, "graph", None) if eng is not None else None
        if graph_store is not None and hasattr(graph_store, "close"):
            try:
                report = graph_store.close()
                log_event('server.atlas_daemon', 'INFO', 'Graph store closed on stop: %s', format_flat_kv(report))
            except (RuntimeError, OSError, ValueError, KeyError) as exc:
                log_event('server.atlas_daemon', 'ERROR', 'Error closing graph store during stop: %s', exc)

        vector_store = (
            (getattr(eng, "vector_store", None) or getattr(eng, "vector", None))
            if eng is not None
            else None
        )
        if vector_store is not None and callable(getattr(vector_store, "close", None)):
            try:
                vector_store.close()
            except (RuntimeError, OSError, ValueError, KeyError) as exc:
                log_event('server.atlas_daemon', 'WARNING', 'Error closing vector store during stop: %s', exc)

    async def stop(self) -> None:
        """Gracefully stops the server and cleans up socket and pid files.

        R5-1 LANE C deterministic teardown contract — every step completes before
        the next one starts; nothing writes daemon state after step 6, and the
        lifetime atlas.lock is released as the LAST resource action (step 9), so
        "lock held" == "daemon owns this socket dir" for the whole process life:
        1. UDS server close — stop accepting requests.
        2. Drain/close active client writers.
        3. Shadow worker stop.
        4. Background producers cancel (autonomous sleep watcher FIRST) + STOPPED
           lifecycle event emitted while the telemetry sink is still alive.
        5. Trajectory flush to engine base_dir, telemetry ring flush, audit drain.
        6. FINAL persist of learned ConformalPID + engine checkpoint (quiesced).
        7. Underlying stores close.
        8. Executor shutdown, socket/PID unlink.
        9. Lifetime lock release, then 'AtlasDaemon stopped'.
        """
        if self._stopping:
            return
        self._stopping = True
        self._serving = False
        with request_context_scope(session_id="shutdown"):
            # 1. Stop accepting, then force the active client streams closed so the
            #    server's handler tasks finish instead of blocking wait_closed.
            if self._server is not None:
                self._server.close()

            # 2. Close active client streams (bound by the server's handler tasks).
            for writer in list(self._active_writers):
                try:
                    writer.close()
                except (RuntimeError, OSError, ValueError, KeyError) as exc:
                    log_event('server.atlas_daemon', 'WARNING', 'Error closing client writer during stop: %s', exc)

            if self._server is not None:
                try:
                    await self._server.wait_closed()
                except (RuntimeError, OSError, ValueError) as srv_err:
                    log_event('server.atlas_daemon', 'WARNING', 'Server wait_closed during stop handled: %s', srv_err)
                self._server = None

            # 3. Shadow worker (OmniRoute side-proposal loop).
            if self.shadow_worker is not None:
                try:
                    await self.shadow_worker.stop()
                except (RuntimeError, OSError, ValueError, KeyError) as sw_stop_err:
                    log_event('server.atlas_daemon', 'WARNING', 'Shadow worker stop handled: %s', sw_stop_err)

            # 4. Quiesce all producers before persisting anything (sleep first).
            await self._cancel_background_tasks()

            # 4. Emit STOPPED lifecycle event while the telemetry ring is still alive,
            #    BEFORE flush_metrics_ring and _close_underlying_stores (R5-1 gate:
            #    the record must land in the flushed ring, not in closed stores).
            stop_ctx = current_request_context()
            emit_typed_event(
                LifecycleEvent(
                    eid=make_eid(),
                    cid=stop_ctx.cid,
                    pid=os.getpid(),
                    session_id=stop_ctx.session_id,
                    subsystem="runtime.daemon",
                    level="info",
                    component="uds_server",
                    tier="MANDATORY",
                    status="STOPPED",
                    outcome="ok",
                    duration_ms=0.0,
                    detail="stopped",
                    error="",
                    mono_ns=time.monotonic_ns(),
                    epoch_s=round(time.time(), 3),
                )
            )

            # V195: Zrzut bufora trajektorii Parquet przed wyłączeniem daemona.
            # R5-1 LANE C: cel wskazuje base_dir silnika (demon zapisuje do SWOJEGO
            # atlas_dir), nigdy do domyślnego katalogu produkcyjnego.
            eng = self.engine
            traj_buf = getattr(eng, "trajectory_buffer", None) if eng is not None else None
            traj_target_dir = getattr(eng, "base_dir", None) if eng is not None else None
            if traj_buf is not None and hasattr(traj_buf, "sync_to_default_parquet") and traj_target_dir is not None:
                try:
                    traj_buf.sync_to_default_parquet(traj_target_dir)
                except (RuntimeError, OSError, ValueError, KeyError) as tb_err:
                    log_event('server.atlas_daemon', 'WARNING', 'Trajectory buffer sync on stop handled: %s', tb_err)

            # 5. Telemetry ring + bounded audit drain (producers are already dead).
            try:
                flush_metrics_ring()
            except (OSError, ValueError, TypeError, RuntimeError) as fl_err:
                log_event('server.atlas_daemon', 'WARNING', 'flush_metrics_ring on stop handled: %s', fl_err)

            audit_queue = getattr(eng, "audit_queue", None) if eng is not None else None
            if isinstance(audit_queue, asyncio.Queue):
                try:
                    await asyncio.wait_for(audit_queue.join(), timeout=5.0)
                except (RuntimeError, OSError, ValueError, KeyError, TimeoutError) as drain_err:
                    log_event('server.atlas_daemon', 'WARNING', 'Audit queue drain before stop failed/timed out: %s', drain_err)

            # 6a. V258: Synaptic persistence checkpoint (now AFTER quiescence).
            checkpoint_fn = getattr(eng, "checkpoint", None) if eng is not None else None
            if checkpoint_fn is not None:
                try:
                    checkpoint_fn()
                except (RuntimeError, OSError, ValueError, KeyError) as cp_err:
                    log_event('server.atlas_daemon', 'WARNING', 'Engine checkpoint on stop handled: %s', cp_err)

            # 6b. R5-1 LANE C root cause: engine.checkpoint() delegates the ConformalPID
            # state to cognitive_control_state.zst only on its periodic due_heavy branch, and
            # stop() used to call it BEFORE the autonomous-sleep watcher ended — a late
            # pid.update() was lost and the learned quantile died with the process.
            # Explicit persist on the quiesced controller is the final PID write.
            persist_state = getattr(eng, "persist_cognitive_control_state", None) if eng is not None else None
            if persist_state is not None:
                try:
                    persisted = persist_state()
                except (RuntimeError, OSError, ValueError, KeyError, TypeError) as persist_err:
                    log_event('server.atlas_daemon', 'ERROR', 'Conformal PID state persist on stop failed: %s', persist_err)
                else:
                    log_event('server.atlas_daemon', 'INFO', 'Cognitive control state (ConformalPID) persisted on stop: ok=%s', bool(persisted))

            self._active_writers.clear()

            # 7. Stores close only after all producers and checkpoint writers are gone.
            await self._close_underlying_stores()

            # 8. Executor teardown, socket/PID unlink (lifetime flock remains held).
            if self._read_rpc_executor is not None:
                try:
                    self._read_rpc_executor.shutdown(wait=False, cancel_futures=True)
                except (RuntimeError, OSError) as exec_err:
                    log_event("server.atlas_daemon", "WARNING", "Read executor shutdown handled: %s", exec_err)
                self._read_rpc_executor = None
            sock_p = self.socket_path
            if sock_p is not None and hasattr(sock_p, "exists") and sock_p.exists():
                try:
                    sock_p.unlink()
                except OSError as exc:
                    log_event('server.atlas_daemon', 'WARNING', 'Failed to remove socket %s: %s', sock_p, exc)

            pid_p = self.pid_path
            if pid_p is not None and hasattr(pid_p, "exists") and pid_p.exists():
                try:
                    pid_p.unlink()
                except OSError as exc:
                    log_event('server.atlas_daemon', 'WARNING', 'Failed to remove PID file %s: %s', pid_p, exc)

            # 9. Release ownership only after teardown and unlink have completed.
            self._release_lifetime_lock()
            log_event("server.atlas_daemon", "INFO", "AtlasDaemon stopped")

    async def _shutdown_on_signal(self) -> None:
        """Gracefully stops the daemon on SIGTERM/SIGINT and unblocks the runner loop."""
        await self.stop()
        try:
            loop = asyncio.get_running_loop()
            current = asyncio.current_task()
            for task in asyncio.all_tasks(loop):
                if task is not current and not task.done():
                    task.cancel()
        except RuntimeError as exc:
            log_event("server.atlas_daemon", "WARNING", "Signal task cancellation note: %s", exc)

    def register_signal_handlers(self) -> None:
        """Registers SIGTERM and SIGINT for graceful shutdown, and ignores SIGHUP."""
        if hasattr(signal, "SIGHUP"):
            try:
                signal.signal(signal.SIGHUP, signal.SIG_IGN)
            except (ValueError, OSError) as exc:
                log_event('server.atlas_daemon', 'WARNING', 'Signal handler registration skipped for signal SIGHUP: %s', exc)

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError as exc:
            log_event("server.atlas_daemon", "WARNING", "register_signal_handlers outside active loop: %s", exc)
            loop = None

        if loop is not None:
            for sig in (signal.SIGTERM, signal.SIGINT):
                try:
                    loop.add_signal_handler(sig, lambda: self._track_bg_task(self._shutdown_on_signal(), label="signal_shutdown"))
                except (NotImplementedError, RuntimeError) as exc:
                    log_event('server.atlas_daemon', 'WARNING', 'Signal handler registration skipped for signal %s: %s', sig, exc)

    def _check_and_write_pid(self) -> None:
        """Checks if process is already running via PID file, and writes current PID."""
        if self.pid_path.exists():
            try:
                content = self.pid_path.read_text().strip()
                if content:
                    old_pid = int(content)
                    if old_pid <= 0:
                        log_event('server.atlas_daemon', 'WARNING', 'Ignoring invalid PID %d in PID file', old_pid)
                        self.pid_path.unlink(missing_ok=True)
                    else:
                        alive = False
                        try:
                            os.kill(old_pid, 0)
                            alive = True
                        except OSError as kill_exc:
                            log_event('server.atlas_daemon', 'WARNING', 'Ignoring stale PID file from dead process %d: %s', old_pid, kill_exc)
                        if alive:
                            stale_reason = ""
                            proc_status = Path(f"/proc/{old_pid}/status")
                            try:
                                if proc_status.is_file():
                                    status_text = proc_status.read_text(encoding="utf-8", errors="ignore")
                                    for line in status_text.splitlines():
                                        if line.startswith("State:") and ("\tZ" in line or " Z " in line or line.rstrip().endswith("Z")):
                                            stale_reason = "zombie_process"
                                            break
                            except OSError as proc_exc:
                                log_event('server.atlas_daemon', 'WARNING', 'Unable to inspect /proc/%d/status: %s', old_pid, proc_exc)

                            if not stale_reason:
                                proc_cmd = Path(f"/proc/{old_pid}/cmdline")
                                try:
                                    if proc_cmd.is_file():
                                        raw_cmd = proc_cmd.read_bytes()
                                        cmd_text = raw_cmd.replace(b"\x00", b" ").decode("utf-8", errors="ignore").strip().lower()
                                        if cmd_text and not any(
                                            tok in cmd_text for tok in ("python", "atlas_memory", "atlas-daemon", "atlas_daemon")
                                        ):
                                            stale_reason = f"pid_reuse({cmd_text[:80]})"
                                except OSError as cmd_exc:
                                    log_event('server.atlas_daemon', 'WARNING', 'Unable to inspect /proc/%d/cmdline: %s', old_pid, cmd_exc)

                            if stale_reason:
                                log_event(
                                    'server.atlas_daemon',
                                    'WARNING',
                                    'Ignoring stale PID file (%s) for PID %d',
                                    stale_reason,
                                    old_pid,
                                )
                                self.pid_path.unlink(missing_ok=True)
                            else:
                                raise RuntimeError(f"AtlasDaemon is already running with PID {old_pid}")
            except (ValueError, OSError) as exc:
                log_event('server.atlas_daemon', 'WARNING', 'Error reading old PID file: %s', exc)

        self.pid_path.parent.mkdir(parents=True, exist_ok=True)
        self.pid_path.write_text(str(os.getpid()))

    async def _dispatch_rpc(self, req_raw: Any) -> JSONRPCResponse | None:
        """Dispatches raw request dictionary to appropriate handler."""
        return await self.dispatcher.dispatch(req_raw)

    async def dispatch(self, req_raw: Any) -> JSONRPCResponse | None:
        """Dispatches raw JSON-RPC request string or dict via JsonRpcDispatcher."""
        return await self.dispatcher.dispatch(req_raw)

def main() -> None:
    parser = argparse.ArgumentParser(prog="atlas-daemon", description="ATLAS Memory UDS Daemon")
    parser.add_argument(
        "--socket",
        default=str(resolve_default_socket_path()),
        help="Path to the Unix Domain Socket (default: ~/.hermes/atlas/atlas.sock)",
    )
    parser.add_argument(
        "--allow-degraded",
        action="store_true",
        help="Explicit emergency/test bypass allowing startup without valid mandatory artifacts (marks status DEGRADED)",
    )
    args = parser.parse_args()
    if args.allow_degraded:
        os.environ["ATLAS_ALLOW_DEGRADED"] = "1"
    sock = Path(args.socket)
    daemon = AtlasDaemon.create_default(socket_path=str(sock), allow_degraded=bool(args.allow_degraded))
    if HAS_UVLOOP and uvloop is not None:
        asyncio.run(daemon.start(), loop_factory=uvloop.new_event_loop)
    else:
        asyncio.run(daemon.start())

if __name__ == "__main__":
    main()
