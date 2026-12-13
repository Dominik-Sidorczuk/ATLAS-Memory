"""Cycle RED/GREEN gate: HERMES_HOME/atlas path confinement, zero Mnemosyne prod leak, parity, and child-PID Threads <= 36."""
from __future__ import annotations

import collections
import json
import os
import re
import shutil
import signal
import socket
import sqlite3
import struct
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import pytest
from conftest import atlas_test_models_dir

from atlas_memory.spec.constants import CONTROL_PLANE_PREFIXES

_REPO_ROOT = Path(__file__).resolve().parents[1]
_CACHE_SRC = Path("/tmp/atlas_m1_cache")


def _rpc(sock_path: Path, method: str, params: dict[str, Any] | None = None, timeout: float = 45.0) -> dict[str, Any]:
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}}).encode("utf-8")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout)
        sock.connect(str(sock_path))
        sock.sendall(struct.pack(">I", len(body)) + body)
        hdr = b""
        while len(hdr) < 4:
            ch = sock.recv(4 - len(hdr))
            if not ch:
                raise ConnectionError("Incomplete UDS header")
            hdr += ch
        length = struct.unpack(">I", hdr)[0]
        buf = b""
        while len(buf) < length:
            ch = sock.recv(length - len(buf))
            if not ch:
                raise ConnectionError("Incomplete UDS body")
            buf += ch
    raw = json.loads(buf.decode("utf-8"))
    assert raw.get("error") is None, f"RPC {method} error: {raw}"
    return dict(raw.get("result") or {})


def _spawn_hermes_confined_daemon(
    hermes_fake: Path,
    home_fake: Path,
    sock_path: Path | None,
    pid_path: Path | None,
    *,
    with_atlas_dir_env: bool = False,
    wait_sock_path: Path | None = None,
) -> tuple[subprocess.Popen[bytes], dict[str, str]]:
    atlas_dir = hermes_fake / "atlas"
    atlas_dir.mkdir(parents=True, exist_ok=True)
    real_models = atlas_test_models_dir()
    if real_models.exists() and not (atlas_dir / "models").exists():
        (atlas_dir / "models").symlink_to(real_models)
    if (_CACHE_SRC / "cache").exists() and not (atlas_dir / "cache").exists():
        (atlas_dir / "cache").symlink_to(_CACHE_SRC / "cache")

    env = os.environ.copy()
    for leaky in (
        "ATLAS_DIR",
        "ATLAS_DATA_DIR",
        "ATLAS_SOCKET_PATH",
        "ATLAS_PID_PATH",
        "ATLAS_DB_PATH",
        "ATLAS_AUDIT_DIR",
        "ATLAS_AUDIT_PATH",
        "ATLAS_METRICS_DIR",
        "ATLAS_METRICS_PATH",
        "ATLAS_LOCK_PATH",
        "MNEMOSYNE_DB_PATH",
    ):
        env.pop(leaky, None)
    env["PYTHONPATH"] = f"{_REPO_ROOT / 'src'}:{_REPO_ROOT}"
    env.update(
        {
            "HOME": str(home_fake),
            "HERMES_HOME": str(hermes_fake),
            "ATLAS_REQUIRE_DISK": "1",
            "ATLAS_HIPPORAG": "1",
        }
    )
    if sock_path is not None:
        env["ATLAS_SOCKET_PATH"] = str(sock_path)
    if pid_path is not None:
        env["ATLAS_PID_PATH"] = str(pid_path)
    if with_atlas_dir_env:
        env["ATLAS_DIR"] = str(atlas_dir)

    create_args = ""
    if sock_path is not None and pid_path is not None:
        create_args = f"socket_path={str(sock_path)!r}, pid_path={str(pid_path)!r}"

    runner = (
        "import asyncio, signal\n"
        "from atlas_memory.runtime.daemon import AtlasDaemon\n"
        "async def _run():\n"
        f"    d = AtlasDaemon.create_default({create_args})\n"
        "    await d.start()\n"
        "    stop_ev = asyncio.Event()\n"
        "    loop = asyncio.get_running_loop()\n"
        "    for sig in (signal.SIGTERM, signal.SIGINT):\n"
        "        loop.add_signal_handler(sig, stop_ev.set)\n"
        "    await stop_ev.wait()\n"
        "    await d.stop()\n"
        "asyncio.run(_run())\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", runner],
        cwd=str(_REPO_ROOT),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        close_fds=True,
    )
    probe_sock = wait_sock_path or sock_path
    assert probe_sock is not None
    deadline = time.monotonic() + 20.0
    while time.monotonic() < deadline:
        if probe_sock.exists():
            try:
                if _rpc(probe_sock, "ping", {}, timeout=5.0).get("status") == "ok":
                    return proc, env
            except Exception:
                pass
        time.sleep(0.15)
    proc.kill()
    raise TimeoutError(f"Daemon failed to start at {probe_sock}")


def _stop_sigterm(proc: subprocess.Popen[bytes], grace: float = 15.0) -> int:
    if proc.poll() is not None:
        return int(proc.returncode)
    os.kill(proc.pid, signal.SIGTERM)
    try:
        return int(proc.wait(timeout=grace))
    except subprocess.TimeoutExpired:
        os.kill(proc.pid, signal.SIGKILL)
        return int(proc.wait(timeout=5.0))


def _proc_threads(pid: int) -> tuple[int, dict[str, int]]:
    cnt: collections.Counter[str] = collections.Counter()
    for p in Path(f"/proc/{pid}/task").glob("*/comm"):
        try:
            cnt[p.read_text().strip()] += 1
        except OSError:
            pass
    return sum(cnt.values()), dict(cnt.most_common())


@pytest.mark.requires_encoder
def test_t1_atlas_data_strictly_confined_under_hermes_home_atlas() -> None:
    """T1: Only HERMES_HOME set (no ATLAS_DIR/SOCKET/PID/MNEMOSYNE); all files live under atlas/ with 0 prod Mnemosyne leak."""
    sandbox = Path(f"/tmp/atlas-p1a-{uuid.uuid4().hex[:8]}")
    home_fake = sandbox / "home"
    hermes_fake = sandbox / "fake_hermes"
    home_fake.mkdir(parents=True, exist_ok=True)
    hermes_fake.mkdir(parents=True, exist_ok=True)
    sock_path = hermes_fake / "atlas" / "atlas.sock"

    try:
        proc, _ = _spawn_hermes_confined_daemon(
            hermes_fake,
            home_fake,
            None,
            None,
            with_atlas_dir_env=False,
            wait_sock_path=sock_path,
        )
        try:
            assert (hermes_fake / "atlas" / "atlas.sock").exists()
            assert (hermes_fake / "atlas" / "atlas.pid").exists()
            assert (hermes_fake / "atlas" / "atlas.lock").exists()
            _rpc(sock_path, "remember", {"key": "fact:pc:a1", "value": "Alpha confinement check 101", "confidence": 0.9, "session_id": "s_pc"})
            _rpc(sock_path, "recall", {"query": "Alpha confinement 101", "session_id": "s_pc", "limit": 4})
            _rpc(sock_path, "what_if", {"entity": "fact:pc:a1", "action": "verify_pc", "depth": 2, "session_id": "s_pc"})
            _rpc(sock_path, "trigger_sleep_consolidation", {"session_id": "s_pc"}, timeout=60.0)
        finally:
            exit_code = _stop_sigterm(proc)

        assert exit_code == 0
        assert not (home_fake / ".hermes").exists(), f"Leaked into home_fake/.hermes: {list(home_fake.iterdir())}"

        hermes_entries = sorted(p.name for p in hermes_fake.iterdir())
        atlas_dir = hermes_fake / "atlas"
        print(f"T1_HERMES_TREE: fake_hermes={hermes_entries} atlas_children={sorted(p.name for p in atlas_dir.iterdir())}", flush=True)
        assert hermes_entries == ["atlas"], f"Expected ONLY ['atlas'] in {hermes_fake}, found: {hermes_entries}"

        for expected in ("atlas.db", "atlas_audit.db", "ladybug", "qdrant", "telemetry", "cognitive_control_state.zst", "daemon.log"):
            assert (atlas_dir / expected).exists(), f"Expected {expected} inside {atlas_dir}, found: {[p.name for p in atlas_dir.iterdir()]}"

        with sqlite3.connect(f"{(atlas_dir / 'atlas.db').as_uri()}?mode=ro", uri=True) as conn:
            mnemo_rows = int(conn.execute("SELECT COUNT(*) FROM state_variables WHERE key LIKE 'mnemosyne:%'").fetchone()[0])
        assert mnemo_rows == 0, f"Production Mnemosyne records leaked into sandbox atlas.db: {mnemo_rows}"

        log_text = (atlas_dir / "daemon.log").read_text(encoding="utf-8", errors="replace")
        assert "mnemosyne.db absent" in log_text, "Expected mnemosyne_bridge DISABLED with 'mnemosyne.db absent' in sandbox"
        assert "Ingested 500 trajectory steps from Mnemosyne" not in log_text, "Sandbox daemon ingested trajectories from prod Mnemosyne"
        assert "Indexed mnemosyne.db" not in log_text, "Sandbox daemon opened an external mnemosyne.db"
    finally:
        shutil.rmtree(sandbox, ignore_errors=True)


@pytest.mark.requires_encoder
def test_t2_kv_vector_divergence_zero_before_and_after_sigterm_restart(tmp_path: Path) -> None:
    """T2: sense:hazard:*, NEEDS_REVERIFICATION, and intrinsic records produce kv_vector_divergence==0 before AND after restart."""
    home_fake = tmp_path / "home_t2"
    hermes_fake = tmp_path / "hermes_t2"
    home_fake.mkdir()
    hermes_fake.mkdir()
    sock_path = Path(f"/tmp/atlas-p1div-{uuid.uuid4().hex[:8]}.sock")
    pid_path = hermes_fake / "atlas" / "atlas.pid"

    proc, _ = _spawn_hermes_confined_daemon(hermes_fake, home_fake, sock_path, pid_path, with_atlas_dir_env=True)
    try:
        _rpc(sock_path, "remember", {"key": "fact:t2:prem", "predicate": "note", "value": "v1_alpha", "confidence": 0.85, "session_id": "s_div"})
        _rpc(
            sock_path,
            "remember",
            {"key": "fact:t2:dep", "predicate": "note", "value": "depends on prem", "premises": ["fact:t2:prem"], "confidence": 0.90, "session_id": "s_div"},
        )
        _rpc(
            sock_path,
            "remember",
            {"key": "fact:t2:prem", "predicate": "note", "value": "v2_beta", "confidence": 0.98, "is_belief_revision": True, "session_id": "s_div"},
        )
        _rpc(sock_path, "what_if", {"entity": "fact:t2:prem", "action": "restart_t2_valve", "depth": 2, "session_id": "s_div"})
        _rpc(
            sock_path,
            "record_action_outcome",
            {"plan_id": "", "action": "restart_t2_valve", "observed_outcome": "pressure failure", "success": False, "session_id": "s_div"},
        )
        _rpc(sock_path, "trigger_sleep_consolidation", {"session_id": "s_div"}, timeout=60.0)

        pre_stats = _rpc(sock_path, "get_stats", {})
        pre_l2 = pre_stats.get("layer_2_semantic_stores") or {}
        assert pre_l2.get("kv_vector_divergence") == 0, f"Pre-restart divergence != 0: {pre_l2}"
        assert pre_l2.get("graph_drift") == 0, f"Pre-restart graph_drift != 0: {pre_l2}"
        assert int(pre_stats.get("control_plane_kv_excluded_cnt") or 0) > 0, (
            f"Expected explicit control_plane_kv_excluded_cnt > 0: {pre_stats}"
        )

        # Restart SIGTERM -> START on exact same directory
        exit_code = _stop_sigterm(proc)
        assert exit_code == 0
        sock_path.unlink(missing_ok=True)
        proc, _ = _spawn_hermes_confined_daemon(hermes_fake, home_fake, sock_path, pid_path, with_atlas_dir_env=True)

        post_stats = _rpc(sock_path, "get_stats", {})
        post_l2 = post_stats.get("layer_2_semantic_stores") or {}
        assert post_l2.get("kv_vector_divergence") == 0, f"Post-restart divergence != 0: {post_l2}"
        assert post_l2.get("graph_drift") == 0, f"Post-restart graph_drift != 0: {post_l2}"
        assert int(post_stats.get("control_plane_kv_excluded_cnt") or 0) > 0

        # Stop cleanly and verify actual SQLite parity (atlas.db active domain keys vs qdrant/metadata.sqlite)
        assert _stop_sigterm(proc) == 0
        proc = None
        atlas_dir = hermes_fake / "atlas"
        with sqlite3.connect(f"{(atlas_dir / 'atlas.db').as_uri()}?mode=ro", uri=True) as kv_conn:
            kv_rows = kv_conn.execute(
                "SELECT key FROM state_variables "
                "WHERE COALESCE(epistemic_status, 'active') IN ('active', 'NEEDS_REVERIFICATION') "
                "AND COALESCE(json_extract(metadata, '$.is_superseded'), 0) = 0"
            ).fetchall()
        with sqlite3.connect(f"{(atlas_dir / 'qdrant' / 'metadata.sqlite').as_uri()}?mode=ro", uri=True) as vec_conn:
            vec_keys = {
                (str(r[0])[3:].strip() if str(r[0]).startswith("kv:") else str(r[0]).strip())
                for r in vec_conn.execute("SELECT key FROM vector_payloads").fetchall()
            }
        domain_active = {str(r[0]) for r in kv_rows if not str(r[0]).startswith(CONTROL_PLANE_PREFIXES)}
        assert any(k.startswith("fact:t2:dep") for k in domain_active)
        assert not (domain_active - vec_keys), f"Missing vectors in qdrant/metadata.sqlite: {sorted(domain_active - vec_keys)}"
    finally:
        if proc is not None:
            _stop_sigterm(proc)
        sock_path.unlink(missing_ok=True)


@pytest.mark.requires_encoder
def test_t3_daemon_threads_capped_at_or_below_36_after_full_workload_and_sleep(tmp_path: Path) -> None:
    """T3: Child daemon PID keeps Threads <= 36 and capped native thread pools (verified on child PID, not pytest)."""
    home_fake = tmp_path / "home_t3"
    hermes_fake = tmp_path / "hermes_t3"
    home_fake.mkdir()
    hermes_fake.mkdir()
    sock_path = Path(f"/tmp/atlas-thr-{uuid.uuid4().hex[:8]}.sock")
    pid_path = hermes_fake / "atlas" / "atlas.pid"

    proc, _ = _spawn_hermes_confined_daemon(hermes_fake, home_fake, sock_path, pid_path, with_atlas_dir_env=True)
    try:
        for i in range(40):
            _rpc(sock_path, "remember", {"key": f"fact:thr:k{i:02d}", "value": f"Service thr_k{i:02d} port {9100 + i}", "confidence": 0.9, "session_id": "s_thr"})
        for i in range(20):
            _rpc(sock_path, "recall", {"query": f"Service thr_k{i:02d} port", "session_id": "s_thr", "limit": 4})
        _rpc(sock_path, "what_if", {"entity": "fact:thr:k00", "action": "inspect_thr", "depth": 2, "session_id": "s_thr"})
        _rpc(
            sock_path,
            "record_action_outcome",
            {"plan_id": "", "action": "inspect_thr", "observed_outcome": "port failure", "success": False, "session_id": "s_thr"},
        )
        _rpc(sock_path, "trigger_sleep_consolidation", {"session_id": "s_thr"}, timeout=60.0)

        total_threads, comms = _proc_threads(proc.pid)
        print(f"T3_DAEMON_THREADS_AFTER: child_pid={proc.pid} total={total_threads} comms={comms}", flush=True)
        assert total_threads <= 36, f"Daemon exceeded thread budget (Threads={total_threads} > 36): {comms}"
        assert comms.get("atlas_pool__0", 0) <= 1, f"Worker pool thread inflated: {comms}"
        assert comms.get("atlas_pool__1", 0) <= 1, f"Worker pool thread inflated: {comms}"

        stats = _rpc(sock_path, "get_stats", {})
        assert stats.get("pid") == proc.pid, f"Expected child PID {proc.pid}, got {stats.get('pid')}"
        l2 = stats.get("layer_2_semantic_stores") or {}
        assert l2.get("kv_vector_divergence") == 0, f"Post-workload divergence != 0: {l2}"

        rtb = stats.get("runtime_thread_budget") or {}
        assert rtb, f"Missing runtime_thread_budget in child get_stats(): {list(stats.keys())}"
        assert int(rtb.get("pyarrow_cpu_count", 99)) <= 2, f"Child PyArrow cpu_count uncapped: {rtb}"
        assert int(rtb.get("pyarrow_io_thread_count", 99)) <= 2, f"Child PyArrow io_thread_count uncapped: {rtb}"
        assert str(rtb.get("omp_num_threads")) == "1", f"Child OMP_NUM_THREADS != '1': {rtb}"
        assert str(rtb.get("openblas_num_threads")) == "1", f"Child OPENBLAS_NUM_THREADS != '1': {rtb}"
        assert str(rtb.get("mkl_num_threads")) == "1", f"Child MKL_NUM_THREADS != '1': {rtb}"
    finally:
        _stop_sigterm(proc)
        sock_path.unlink(missing_ok=True)


def test_t4_no_legacy_root_atlas_sock_pid_lock_paths_in_src_or_scripts() -> None:
    """T4: Static gate banning ~/.hermes/atlas.{sock,pid,lock} (outside atlas/) across src/ and scripts/."""
    legacy_re = re.compile(
        r'"\.hermes"\s*/\s*"atlas\.(sock|pid|lock)"|\.hermes/atlas\.(sock|pid|lock)|hermes_home\(\)\s*/\s*"atlas\.(sock|pid|lock)"'
    )
    hits: list[str] = []
    for base_dir in (_REPO_ROOT / "src", _REPO_ROOT / "scripts"):
        for path in sorted(base_dir.rglob("*")):
            if not path.is_file() or path.suffix not in (".py", ".sh"):
                continue
            for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
                if legacy_re.search(line):
                    hits.append(f"{path.relative_to(_REPO_ROOT)}:{lineno}: {line.strip()}")
    assert not hits, "Found legacy ~/.hermes/atlas.{sock,pid,lock} references outside atlas/:\n" + "\n".join(hits)
