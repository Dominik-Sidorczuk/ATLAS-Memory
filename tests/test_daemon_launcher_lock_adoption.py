"""Regression tests for launcher flock adoption in AtlasDaemon._acquire_lifetime_lock."""

from __future__ import annotations

import errno
import fcntl
import os
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO / "scripts"))

import atlas_daemon_launcher  # noqa: E402

from atlas_memory.runtime.daemon import AtlasDaemon  # noqa: E402


def test_launcher_lock_adopted_without_self_deadlock(tmp_path: Path) -> None:
    sock_path = tmp_path / "atlas.sock"
    pid_path = tmp_path / "atlas.pid"
    lock_path = tmp_path / "atlas.lock"

    prev_global_lock = getattr(atlas_daemon_launcher, "_LOCK_FILE_OBJ", None)
    lock_obj = atlas_daemon_launcher.acquire_process_lock(lock_path)
    try:
        daemon = AtlasDaemon(socket_path=sock_path, pid_path=pid_path)
        daemon._process_lock_handle = lock_obj
        daemon._acquire_lifetime_lock()
        assert daemon._lifetime_lock_path == lock_path
        assert daemon._lifetime_lock_fd is None

        # An independent descriptor must still see the exclusive flock as held.
        probe_fd = os.open(str(lock_path), os.O_RDWR | os.O_CLOEXEC)
        try:
            with pytest.raises(OSError) as exc_info:
                fcntl.flock(probe_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            assert exc_info.value.errno in (errno.EACCES, errno.EAGAIN)
        finally:
            os.close(probe_fd)

        daemon._release_lifetime_lock()
        assert daemon._process_lock_handle is None
        assert daemon._lifetime_lock_path is None

        # After release, another descriptor can acquire the lock cleanly.
        reacquire_fd = os.open(str(lock_path), os.O_RDWR | os.O_CLOEXEC)
        try:
            fcntl.flock(reacquire_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(reacquire_fd, fcntl.LOCK_UN)
        finally:
            os.close(reacquire_fd)
    finally:
        try:
            if not getattr(lock_obj, "closed", True):
                lock_obj.close()
        finally:
            atlas_daemon_launcher._LOCK_FILE_OBJ = prev_global_lock


def test_foreign_lock_holder_still_rejected(tmp_path: Path) -> None:
    sock_path = tmp_path / "atlas.sock"
    pid_path = tmp_path / "atlas.pid"
    lock_path = tmp_path / "atlas.lock"

    foreign_fd = os.open(str(lock_path), os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o600)
    try:
        fcntl.flock(foreign_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        daemon = AtlasDaemon(socket_path=sock_path, pid_path=pid_path)
        assert daemon._process_lock_handle is None
        with pytest.raises(RuntimeError, match="AtlasDaemon is already running"):
            daemon._acquire_lifetime_lock()
    finally:
        try:
            fcntl.flock(foreign_fd, fcntl.LOCK_UN)
        finally:
            os.close(foreign_fd)


@pytest.mark.requires_encoder
def test_launcher_e2e_subprocess_no_self_deadlock_and_atlas_confined(tmp_path: Path) -> None:
    """E2E black-box subprocess test: real atlas_daemon_launcher.py confines artifacts to HERMES_HOME/atlas/."""
    import json
    import shutil
    import socket
    import struct
    import subprocess
    import time
    import uuid

    from tests.conftest import atlas_test_models_dir

    # Keep AF_UNIX socket path < 104 bytes even when pytest TMPDIR > 90 B.
    short_hermes = Path(f"/tmp/atlas-e2e-{uuid.uuid4().hex[:8]}")
    atlas_dir = short_hermes / "atlas"
    atlas_dir.mkdir(parents=True, exist_ok=True)

    models_src = atlas_test_models_dir()
    if models_src.is_dir():
        (atlas_dir / "models").symlink_to(models_src, target_is_directory=True)
    cache_src = Path("/tmp/atlas_m1_cache/cache")
    if cache_src.exists() and not (atlas_dir / "cache").exists():
        (atlas_dir / "cache").symlink_to(cache_src, target_is_directory=True)

    env = dict(os.environ)
    for key in (
        "ATLAS_DIR",
        "ATLAS_DATA_DIR",
        "ATLAS_SOCKET_PATH",
        "ATLAS_PID_PATH",
        "ATLAS_LOCK_PATH",
        "ATLAS_DB_PATH",
        "ATLAS_AUDIT_DIR",
        "ATLAS_AUDIT_PATH",
        "ATLAS_METRICS_DIR",
        "ATLAS_METRICS_PATH",
        "MNEMOSYNE_DB_PATH",
    ):
        env.pop(key, None)
    env["PYTHONPATH"] = f"{_REPO / 'src'}:{_REPO}"
    env["HERMES_HOME"] = str(short_hermes)
    env["HOME"] = str(tmp_path / "fake_home")
    if not models_src.is_dir():
        env["ATLAS_ALLOW_DEGRADED"] = "1"

    log_path = tmp_path / "launcher_e2e.log"
    log_fh = open(log_path, "w+", encoding="utf-8")
    cmd = [sys.executable, str(_REPO / "scripts" / "atlas_daemon_launcher.py")]
    proc = subprocess.Popen(
        cmd,
        cwd=str(_REPO),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        text=True,
    )
    expected_sock = atlas_dir / "atlas.sock"
    expected_pid = atlas_dir / "atlas.pid"
    expected_lock = atlas_dir / "atlas.lock"
    try:
        ping_ok = False
        deadline = time.monotonic() + 25.0
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                log_fh.flush()
                log_txt = log_path.read_text(encoding="utf-8", errors="replace")
                pytest.fail(f"atlas_daemon_launcher exited prematurely ({proc.returncode}):\n{log_txt}")
            if expected_sock.exists():
                try:
                    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                        s.settimeout(2.0)
                        s.connect(str(expected_sock))
                        payload = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping", "params": {}}).encode("utf-8")
                        s.sendall(struct.pack("!I", len(payload)) + payload)
                        hdr = s.recv(4)
                        if len(hdr) == 4:
                            (resp_len,) = struct.unpack("!I", hdr)
                            body = b""
                            while len(body) < resp_len:
                                chunk = s.recv(resp_len - len(body))
                                if not chunk:
                                    break
                                body += chunk
                            resp = json.loads(body.decode("utf-8"))
                            if (resp.get("result") or {}).get("status") == "ok":
                                ping_ok = True
                                break
                except OSError:
                    pass
            time.sleep(0.15)

        if not ping_ok:
            log_fh.flush()
            log_txt = log_path.read_text(encoding="utf-8", errors="replace")
            pytest.fail(f"Daemon socket {expected_sock} did not pass ping within timeout.\nLog:\n{log_txt}")
        assert expected_pid.exists(), f"Missing pid file at {expected_pid}"
        assert expected_lock.exists(), f"Missing lock file at {expected_lock}"
        # Zero leaks directly in HERMES_HOME root
        assert not (short_hermes / "atlas.sock").exists()
        assert not (short_hermes / "atlas.pid").exists()
        assert not (short_hermes / "atlas.lock").exists()
    finally:
        log_fh.close()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        shutil.rmtree(short_hermes, ignore_errors=True)
