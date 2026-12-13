#!/usr/bin/env python3
"""Launcher for AtlasDaemon with systemd-style process management."""
from __future__ import annotations

import asyncio
import fcntl
import logging
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from logging.handlers import WatchedFileHandler
from pathlib import Path
from typing import Any, Optional

os.environ["PYTHONNOUSERSITE"] = "1"
sys.path[:] = [
    p for p in sys.path
    if ".local/lib" not in p and "python3.11" not in p and "hermes-agent" not in p
]
os.environ["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent / "src")
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["ORT_DISABLE_ALL_PROVIDERS"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["MNEMOSYNE_NO_EMBEDDINGS"] = "1"
os.environ["MNEMOSYNE_SKIP_EMBEDDINGS"] = "1"
for _thr_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "POLARS_MAX_THREADS",
    "RAYON_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ.setdefault(_thr_var, "2")

import uvloop  # noqa: E402

from atlas_memory.runtime.daemon import AtlasDaemon  # noqa: E402
from atlas_memory.runtime.ipc_client import send_uds_request_sync  # noqa: E402
from atlas_memory.spec.paths import (  # noqa: E402
    resolve_atlas_data_root,
    resolve_default_pid_path,
    resolve_default_socket_path,
)

logger = logging.getLogger("atlas_daemon_launcher")

_LOCK_FILE_OBJ: Optional[Any] = None
LOG_ROTATE_MAX_BYTES = 50 * 1024 * 1024  # 50 MB

# V272 T3 (F-106): zmienne izolacji conftestu — NIGDY nie mogą przeciec do
# produkcyjnego demona (restart z sesji pytestu przekazywał HERMES_HOME=sandbox
# i PYTEST_CURRENT_TEST, kierując metryki do TMPDIR/atlas_test_metrics).
ISOLATED_ENV_VARS = (
    "HERMES_HOME", "HERMES_SKILLS_DIR", "ATLAS_SOCKET_PATH", "ATLAS_DIR",
    "ATLAS_DB_PATH", "ATLAS_AUDIT_DIR", "ATLAS_METRICS_DIR", "ATLAS_METRICS_PATH",
)


def _is_test_sandbox_path(value: str) -> bool:
    """Ścieżki sandboksa pytestu NIGDY nie są 'produkcyjnym override' (V272 T3, F-106 live)."""
    v = str(value)
    return "pytest-of-" in v or "atlas_isolated_home" in v or "atlas_test_metrics" in v or "/cache/scratch/" in v


def sanitized_child_env(env: Optional[dict] = None) -> dict:
    """V272 T3 (F-106): środowisko dziecka demona bez zanieczyszczeń pytestu.

    Stripuje wszystkie klucze z prefiksem ``PYTEST_`` oraz izolacyjne zmienne
    conftestu (``ISOLATED_ENV_VARS``). Wyjątek: produkcyjny override usera —
    ścieżka pod ``~/.hermes``, która realnie istnieje, zostaje zachowana
    (ale NIGDY ścieżka sandboksa pytestu — patrz ``_is_test_sandbox_path``).
    TMPDIR/PATH/CUDA itd. przechodzą bez zmian.
    """
    source = dict(os.environ if env is None else env)
    prod_home = str(Path.home() / ".hermes")
    clean: dict = {}
    for key, value in source.items():
        if key.startswith("PYTEST_"):
            continue
        if key in ISOLATED_ENV_VARS:
            keep = False
            try:
                p = Path(str(value))
                keep = (
                    p.is_absolute()
                    and prod_home in str(p)
                    and p.exists()
                    and not _is_test_sandbox_path(value)
                )
            except (TypeError, ValueError, OSError):
                keep = False
            if keep:
                clean[key] = value
            continue
        clean[key] = value
    clean["PYTHONNOUSERSITE"] = "1"
    clean["HF_HUB_OFFLINE"] = "1"
    clean["TRANSFORMERS_OFFLINE"] = "1"
    clean["HF_HUB_DISABLE_TELEMETRY"] = "1"
    clean["MNEMOSYNE_NO_EMBEDDINGS"] = "1"
    clean["MNEMOSYNE_SKIP_EMBEDDINGS"] = "1"
    return clean


def _is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def cleanup_stale_socket(sock: Path, min_age_s: float = 60.0, connect_timeout_s: float = 1.0) -> bool:
    """FIX-D (V106): Before acquire_process_lock, checks if socket is stale (ConnectionRefusedError) and removes it."""
    if not sock.exists():
        return False
    try:
        age_s = max(0.0, time.time() - sock.stat().st_mtime)
    except OSError:
        age_s = min_age_s

    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(connect_timeout_s)
    try:
        s.connect(str(sock))
        s.close()
        return False
    except ConnectionRefusedError:
        logger.warning("Stale socket detected at %s (age=%.1fs, ConnectionRefusedError); removing", sock, age_s)
        try:
            sock.unlink()
            return True
        except OSError:
            return False
    except OSError as exc:
        if age_s >= min_age_s:
            logger.warning("Stale socket detected at %s (age=%.1fs, err=%s); removing", sock, age_s, exc)
            try:
                sock.unlink()
                return True
            except OSError:
                return False
        return False
    finally:
        try:
            s.close()
        except Exception:
            pass


def rotate_daemon_log(log_file: Path, max_bytes: int = LOG_ROTATE_MAX_BYTES) -> bool:
    """FIX-D (V106): Rotates daemon.log to daemon.log.1 when file size exceeds 50 MB."""
    try:
        if log_file.exists() and log_file.stat().st_size > max_bytes:
            rotated = log_file.with_name(f"{log_file.name}.1")
            shutil.move(str(log_file), str(rotated))
            return True
    except OSError as exc:
        logger.warning("Failed to rotate log %s: %s", log_file, exc)
    return False


def acquire_process_lock(lock_path: Path) -> Any:
    """Atomic mutual exclusion using kernel file lock (flock) with dead-PID inspection."""
    global _LOCK_FILE_OBJ
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    if lock_path.exists():
        try:
            raw_pid = lock_path.read_text(encoding="utf-8").strip()
            if raw_pid.isdigit():
                old_pid = int(raw_pid)
                if not _is_pid_alive(old_pid):
                    msg = f"stale lock from dead PID {old_pid}, cleaning"
                    logger.info(msg)
                    print(msg, flush=True)
        except OSError:
            pass

    f = open(lock_path, "a+", encoding="utf-8")
    try:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except (BlockingIOError, OSError):
        logger.warning("lock busy, another daemon is running")
        print("lock busy, another daemon is running", flush=True)
        print("daemon already running", flush=True)
        sys.exit(1)
    try:
        f.seek(0)
        f.truncate(0)
        f.write(f"{os.getpid()}\n")
        f.flush()
    except Exception:
        pass
    logger.debug("acquired lock (%s, pid=%d)", lock_path, os.getpid())
    _LOCK_FILE_OBJ = f
    return f


class FlushFileHandler(WatchedFileHandler):
    """V285: WatchedFileHandler + immediate flush — auto-reopens daemon.log after external unlink/rotation."""

    def emit(self, record):
        try:
            if self.stream is not None and hasattr(self.stream, "fileno"):
                st = os.fstat(self.stream.fileno())
                if st.st_nlink == 0:
                    Path(self.baseFilename).parent.mkdir(parents=True, exist_ok=True)
                    self.stream.close()
                    self.stream = self._open()
        except OSError:
            Path(self.baseFilename).parent.mkdir(parents=True, exist_ok=True)
        super().emit(record)
        self.flush()


def setup_daemon_logging(log_path: Optional[Path] = None) -> None:
    log_file = log_path or (resolve_atlas_data_root() / "daemon.log")
    log_file.parent.mkdir(parents=True, exist_ok=True)
    rotate_daemon_log(log_file)
    handler = FlushFileHandler(str(log_file), mode="a", encoding="utf-8")
    formatter = logging.Formatter(
        "[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )
    handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    if not any(isinstance(h, FlushFileHandler) for h in root_logger.handlers):
        root_logger.addHandler(handler)


async def run_daemon(sock: Path, pid_file: Path, lock_obj: Optional[Any] = None) -> None:
    if hasattr(signal, "SIGHUP"):
        try:
            signal.signal(signal.SIGHUP, signal.SIG_IGN)
        except (ValueError, OSError):
            pass
    if Path(sock).resolve() == resolve_default_socket_path().resolve():
        log_path = None  # default: <HERMES_HOME>/atlas/daemon.log
    else:
        log_path = Path(sock).parent / "daemon.log"
    setup_daemon_logging(log_path)
    os.environ.setdefault("ATLAS_HIPPORAG", "1")
    # V330-A F-01: single choke-point — domyślnie WŁĄCZONY write trap
    # (jawne ATLAS_STRICT_WRITE_TRAP=0 pozostaje oficjalnym legacy opt-outem).
    os.environ.setdefault("ATLAS_STRICT_WRITE_TRAP", "1")
    atlas_dir = os.environ.get("ATLAS_DIR") or None
    daemon = AtlasDaemon.create_default(socket_path=sock, pid_path=pid_file, atlas_dir=atlas_dir)
    if lock_obj is not None:
        daemon._process_lock_handle = lock_obj
    await daemon.start()
    daemon.register_signal_handlers()
    print(f"AtlasDaemon started: {sock}", flush=True)
    try:
        while daemon._serving:
            await asyncio.sleep(1)
    except asyncio.CancelledError:
        pass
    finally:
        await daemon.stop()


def check_singleton(sock: Path, pid_file: Path, lock_file: Optional[Path] = None) -> Any:
    """Sprawdza czy daemon już działa. Jeśli tak -> exit code != 0 z komunikatem."""
    if lock_file is None:
        lock_file = Path(os.environ.get("ATLAS_LOCK_PATH", str(pid_file.with_suffix(".lock"))))

    # 0. Pre-lock stale socket cleanup (V106 FIX-D)
    cleanup_stale_socket(sock)

    # 1. Atomic flock exclusion
    lock_obj = acquire_process_lock(lock_file)

    # 2. Defense in depth: Check alive PID & UDS ping
    running_pid: Optional[int] = None
    if pid_file.exists():
        try:
            pid_str = pid_file.read_text(encoding="utf-8").strip()
            if pid_str:
                val = int(pid_str)
                os.kill(val, 0)
                running_pid = val
        except (OSError, ValueError):
            running_pid = None

    if sock.exists():
        try:
            from atlas_memory.runtime.ipc_client import send_uds_request_sync
            res = send_uds_request_sync(sock, "ping", timeout=0.2)
            if isinstance(res, dict) and res.get("status") == "ok":
                pid_info = f" (pid {running_pid})" if running_pid else ""
                print(f"daemon already running{pid_info}")
                sys.exit(1)
        except Exception:
            pass

    if running_pid is not None:
        print(f"daemon already running (pid {running_pid})")
        sys.exit(1)

    # Clean up stale files if no alive process
    if sock.exists():
        try:
            print(f"Removing stale socket file: {sock}")
            sock.unlink()
        except OSError:
            pass

    if pid_file.exists():
        try:
            pid_file.unlink()
        except OSError:
            pass

    return lock_obj


def _stop_running_daemon(sock: Path, pid_file: Path, lock_file: Path, timeout_s: float = 6.0) -> bool:
    """Stops any running AtlasDaemon instance holding pid_file, lock_file, or socket."""
    pids_to_stop: set[int] = set()
    my_pid = os.getpid()
    for pfile in (pid_file, lock_file):
        if pfile.exists():
            try:
                raw = pfile.read_text(encoding="utf-8").strip()
                if raw.isdigit():
                    pid_val = int(raw)
                    if pid_val != my_pid and _is_pid_alive(pid_val):
                        pids_to_stop.add(pid_val)
            except OSError:
                pass

    # Also inspect /proc for any background atlas_daemon_launcher.py process if lock_file had parent PID
    proc_root = Path("/proc")
    if proc_root.exists():
        for entry in proc_root.iterdir():
            if not entry.name.isdigit():
                continue
            pid_c = int(entry.name)
            if pid_c == my_pid:
                continue
            try:
                cmdline = (entry / "cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", errors="ignore")
                if "atlas_daemon_launcher.py" in cmdline and "restart" not in cmdline and "stop" not in cmdline:
                    pids_to_stop.add(pid_c)
            except OSError:
                continue

    if not pids_to_stop:
        cleanup_stale_socket(sock, min_age_s=0.0)
        return False

    for pid_t in pids_to_stop:
        try:
            os.kill(pid_t, signal.SIGTERM)
        except OSError:
            pass

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if not any(_is_pid_alive(p) for p in pids_to_stop):
            break
        time.sleep(0.1)

    for pid_t in pids_to_stop:
        if _is_pid_alive(pid_t):
            try:
                os.kill(pid_t, signal.SIGKILL)
            except OSError:
                pass

    time.sleep(0.1)
    for fpath in (sock, pid_file):
        if fpath.exists():
            try:
                fpath.unlink()
            except OSError:
                pass
    print(f"Stopped previous AtlasDaemon (PIDs: {sorted(pids_to_stop)})", flush=True)
    return True


def main() -> None:
    if hasattr(signal, "SIGHUP"):
        try:
            signal.signal(signal.SIGHUP, signal.SIG_IGN)
        except (ValueError, OSError):
            pass

    sock = resolve_default_socket_path()
    pid_file = resolve_default_pid_path()
    lock_file = Path(os.environ.get("ATLAS_LOCK_PATH", str(pid_file.with_suffix(".lock"))))

    args = set(sys.argv[1:])
    if "--allow-degraded" in args:
        os.environ["ATLAS_ALLOW_DEGRADED"] = "1"
    if "stop" in args:
        _stop_running_daemon(sock, pid_file, lock_file)
        sys.exit(0)

    is_restart = "restart" in args
    if is_restart:
        _stop_running_daemon(sock, pid_file, lock_file)

    detach = is_restart or bool({"--daemon", "--detach", "-d", "start"} & args)
    if detach:
        # Verify no active daemon is already holding the lock before spawning child
        cleanup_stale_socket(sock)
        proc = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve())],
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            close_fds=True,
            env=sanitized_child_env(),
        )
        deadline = time.monotonic() + 8.0
        ready = False
        while time.monotonic() < deadline:
            if proc.poll() is not None and proc.returncode != 0:
                print("daemon already running", flush=True)
                sys.exit(proc.returncode or 1)
            if sock.exists():
                try:
                    res = send_uds_request_sync(sock, "ping", timeout=0.3)
                    if isinstance(res, dict) and res.get("status") == "ok":
                        ready = True
                        break
                except Exception:
                    pass
            time.sleep(0.1)
        print(
            f"AtlasDaemon spawned in background (PID: {proc.pid}, socket: {sock}, ready={ready})",
            flush=True,
        )
        sys.exit(0)

    # Single-instance enforcement (D-E singleton check with atomic flock)
    lock_obj = check_singleton(sock, pid_file, lock_file)

    try:
        asyncio.run(
            run_daemon(sock, pid_file, lock_obj=lock_obj),
            loop_factory=uvloop.new_event_loop,
        )
    except KeyboardInterrupt:
        print("\nAtlasDaemon terminated by user.")
    except Exception as exc:
        logger.exception("Fatal unhandled exception in AtlasDaemon launcher: %s", exc)
        print(f"AtlasDaemon fatal error: {exc}", file=sys.stderr, flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
