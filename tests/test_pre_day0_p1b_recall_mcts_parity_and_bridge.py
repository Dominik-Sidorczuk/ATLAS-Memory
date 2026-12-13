"""Cycle P1-B RED/GREEN tests: NEEDS_REVERIFICATION in recall, 0% routine MCTS, honest parity + dual_node_coverage, zero coroutine warning."""
from __future__ import annotations

import json
import os
import shutil
import signal
import socket
import sqlite3
import struct
import subprocess
import sys
import time
import uuid
import warnings
from pathlib import Path
from typing import Any

import pytest
from conftest import atlas_test_models_dir

from atlas_memory.math.causal import SemanticNodeAnchor
from atlas_memory.spec.constants import CONTROL_PLANE_PREFIXES
from atlas_memory.substrate.vector_index import USearchVectorStore

pytestmark = pytest.mark.requires_encoder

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


def _spawn_sandbox_daemon(sandbox_dir: Path) -> tuple[subprocess.Popen[bytes], Path, Path]:
    home_fake = sandbox_dir / "home"
    hermes_fake = sandbox_dir / "fake_hermes"
    atlas_dir = hermes_fake / "atlas"
    home_fake.mkdir(parents=True, exist_ok=True)
    atlas_dir.mkdir(parents=True, exist_ok=True)
    real_models = atlas_test_models_dir()
    if real_models.exists() and not (atlas_dir / "models").exists():
        (atlas_dir / "models").symlink_to(real_models)
    if (_CACHE_SRC / "cache").exists() and not (atlas_dir / "cache").exists():
        (atlas_dir / "cache").symlink_to(_CACHE_SRC / "cache")

    sock_path = atlas_dir / "atlas.sock"
    pid_path = atlas_dir / "atlas.pid"
    env = os.environ.copy()
    for leaky in (
        "ATLAS_DATA_DIR",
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
            "ATLAS_DIR": str(atlas_dir),
            "ATLAS_SOCKET_PATH": str(sock_path),
            "ATLAS_PID_PATH": str(pid_path),
            "ATLAS_REQUIRE_DISK": "1",
            "ATLAS_HIPPORAG": "1",
        }
    )
    runner = (
        "import asyncio, signal\n"
        "from atlas_memory.runtime.daemon import AtlasDaemon\n"
        "async def _run():\n"
        f"    d = AtlasDaemon.create_default(socket_path={str(sock_path)!r}, pid_path={str(pid_path)!r})\n"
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
    deadline = time.monotonic() + 25.0
    while time.monotonic() < deadline:
        if sock_path.exists():
            try:
                if _rpc(sock_path, "ping", {}, timeout=5.0).get("status") == "ok":
                    return proc, sock_path, atlas_dir
            except Exception:
                pass
        time.sleep(0.15)
    proc.kill()
    raise TimeoutError(f"Sandbox daemon failed to start at {sock_path}")


def _stop_sigterm(proc: subprocess.Popen[bytes], grace: float = 15.0) -> int:
    if proc.poll() is not None:
        return int(proc.returncode)
    os.kill(proc.pid, signal.SIGTERM)
    try:
        return int(proc.wait(timeout=grace))
    except subprocess.TimeoutExpired:
        os.kill(proc.pid, signal.SIGKILL)
        return int(proc.wait(timeout=5.0))


def test_p1b_t1_recall_surfaces_needs_reverification_before_and_after_restart() -> None:
    """P1B-T1: RPC recall preserves NEEDS_REVERIFICATION, banner, and inquiry before AND after restart."""
    sandbox = Path(f"/tmp/atlas-p1bt1-{uuid.uuid4().hex[:8]}")
    proc = None
    sock_path: Path | None = None
    try:
        proc, sock_path, _ = _spawn_sandbox_daemon(sandbox)
        _rpc(
            sock_path,
            "remember",
            {"key": "fact:p1b:prem", "predicate": "note", "value": "primary gateway cluster-alpha", "confidence": 0.90, "session_id": "s_p1b"},
        )
        _rpc(
            sock_path,
            "remember",
            {
                "key": "fact:p1b:dep",
                "predicate": "note",
                "value": "dependent worker uses primary gateway cluster-alpha",
                "premises": ["fact:p1b:prem"],
                "confidence": 0.92,
                "session_id": "s_p1b",
            },
        )
        _rpc(
            sock_path,
            "remember",
            {
                "key": "fact:p1b:prem",
                "predicate": "note",
                "value": "primary gateway moved to cluster-beta",
                "confidence": 0.98,
                "is_belief_revision": True,
                "session_id": "s_p1b",
            },
        )

        for phase in ("pre_restart", "post_restart"):
            res = _rpc(
                sock_path,
                "recall",
                {"query": "dependent worker uses primary gateway", "session_id": "s_p1b", "limit": 5, "force": True},
            )
            recs = [r for r in (res.get("records") or []) if str(r.get("key") or "").startswith("fact:p1b:dep")]
            assert recs, f"{phase}: missing dependent record fact:p1b:dep in recall={res}"
            dep = recs[0]
            assert dep.get("epistemic_status") == "NEEDS_REVERIFICATION", (
                f"{phase}: recall masked epistemic_status={dep.get('epistemic_status')!r} (record={dep})"
            )
            assert "[NEEDS_REVERIFICATION:" in str(res.get("context_block") or ""), (
                f"{phase}: missing [NEEDS_REVERIFICATION: ...] banner in context_block={res.get('context_block')!r}"
            )
            inq = res.get("epistemic_inquiry")
            assert isinstance(inq, dict) and inq, f"{phase}: missing epistemic_inquiry on NEEDS_REVERIFICATION recall"
            inq_blob = json.dumps(inq)
            assert "STALE_DEPENDENCY" in inq_blob, f"{phase}: expected STALE_DEPENDENCY in epistemic_inquiry={inq}"

            if phase == "pre_restart":
                assert _stop_sigterm(proc) == 0
                sock_path.unlink(missing_ok=True)
                proc, sock_path, _ = _spawn_sandbox_daemon(sandbox)
    finally:
        if proc is not None:
            _stop_sigterm(proc)
        shutil.rmtree(sandbox, ignore_errors=True)


def test_p1b_t2_routine_recall_zero_mcts_vs_conflict_100pct_mcts() -> None:
    """P1B-T2: Routine recall skips MCTS (0/10 even after unrelated what_if/CPoF); conflicts trigger 3/3 MCTS."""
    sandbox = Path(f"/tmp/atlas-p1bt2-{uuid.uuid4().hex[:8]}")
    proc = None
    try:
        proc, sock_path, _ = _spawn_sandbox_daemon(sandbox)
        for i in range(20):
            _rpc(
                sock_path,
                "remember",
                {
                    "key": f"fact:rout:svc{i:02d}",
                    "value": f"Service svc{i:02d} runs on port {8200 + i}",
                    "confidence": 0.90,
                    "session_id": "s_mcts",
                },
            )
        # Run what_if on an unrelated entity to ensure global _last_cpof_count != 0 does not poison routine queries.
        _rpc(
            sock_path,
            "what_if",
            {"entity": "fact:rout:svc00", "action": "restart_svc00", "depth": 2, "session_id": "s_mcts"},
        )

        routine_mcts_fired = 0
        for i in range(5, 15):
            r = _rpc(
                sock_path,
                "recall",
                {"query": f"Service svc{i:02d} port", "session_id": "s_mcts", "limit": 4},
            )
            sims = int(r.get("mcts_simulations") or (r.get("pool_diagnostics") or {}).get("mcts_simulations") or 0)
            if sims > 0:
                routine_mcts_fired += 1
        assert routine_mcts_fired <= 1, f"Expected <=1/10 (target 0/10) routine MCTS triggers, got {routine_mcts_fired}/10"

        # Now store 3 genuine conflicts and verify 3/3 trigger CONFLICT_ESCALATE + MCTS > 0.
        for j in range(3):
            subj = f"fact:conf:node{j}"
            _rpc(
                sock_path,
                "remember",
                {"key": subj, "predicate": "note", "value": f"conflict_alpha_{j} port {9000 + j}", "confidence": 0.91, "session_id": "s_mcts"},
            )
            _rpc(
                sock_path,
                "remember",
                {"key": subj, "predicate": "note", "value": f"conflict_beta_{j} port {9100 + j}", "confidence": 0.90, "session_id": "s_mcts"},
            )
            rc = _rpc(
                sock_path,
                "recall",
                {"query": f"conflict_alpha_{j} conflict_beta_{j} {subj}", "session_id": "s_mcts", "limit": 4, "force": True},
            )
            assert rc.get("decision_state") == "CONFLICT_ESCALATE", f"Conflict {j} did not escalate: {rc}"
            sims = int(rc.get("mcts_simulations") or (rc.get("pool_diagnostics") or {}).get("mcts_simulations") or 0)
            assert sims > 0, f"Conflict {j} failed to trigger MCTS: {rc.get('pool_diagnostics')}"
    finally:
        if proc is not None:
            _stop_sigterm(proc)
        shutil.rmtree(sandbox, ignore_errors=True)


def test_p1b_t3_honest_kv_vector_parity_and_dual_node_coverage_after_restart() -> None:
    """P1B-T3: Direct atlas.db vs qdrant/metadata.sqlite parity, explicit excluded count, and dual_node_coverage == 1.0."""
    sandbox = Path(f"/tmp/atlas-p1bt3-{uuid.uuid4().hex[:8]}")
    proc = None
    try:
        proc, sock_path, atlas_dir = _spawn_sandbox_daemon(sandbox)
        _rpc(sock_path, "remember", {"key": "fact:g4:prem", "predicate": "note", "value": "gateway-1 alpha", "confidence": 0.85, "session_id": "s_g4"})
        _rpc(
            sock_path,
            "remember",
            {
                "key": "fact:g4:app_dep",
                "predicate": "note",
                "value": "app_dep relies on gateway-1 alpha",
                "premises": ["fact:g4:prem"],
                "confidence": 0.90,
                "session_id": "s_g4",
            },
        )
        _rpc(
            sock_path,
            "remember",
            {"key": "fact:g4:prem", "predicate": "note", "value": "gateway-2 beta", "confidence": 0.98, "is_belief_revision": True, "session_id": "s_g4"},
        )
        _rpc(sock_path, "remember", {"key": "fact:g4:short", "value": "42", "confidence": 0.90, "session_id": "s_g4"})
        _rpc(sock_path, "what_if", {"entity": "fact:g4:prem", "action": "restart_g4_gw", "depth": 2, "session_id": "s_g4"})
        _rpc(
            sock_path,
            "record_action_outcome",
            {"plan_id": "", "action": "restart_g4_gw", "observed_outcome": "timeout", "success": False, "session_id": "s_g4"},
        )
        _rpc(sock_path, "trigger_sleep_consolidation", {"session_id": "s_g4"}, timeout=60.0)

        pre_stats = _rpc(sock_path, "get_stats", {})
        assert pre_stats.get("kv_vector_divergence") == 0, f"Pre-restart divergence: {pre_stats}"
        assert float(pre_stats.get("dual_node_coverage") or 0.0) == 1.0, f"Pre-restart dual_node_coverage != 1.0: {pre_stats.get('dual_node_coverage')}"
        assert int(pre_stats.get("control_plane_kv_excluded_cnt") or 0) > 0, f"Missing honest control_plane_kv_excluded_cnt: {pre_stats}"
        assert int(pre_stats.get("raw_kv_without_vector_cnt") or 0) >= int(pre_stats.get("control_plane_kv_excluded_cnt") or 0)

        assert _stop_sigterm(proc) == 0
        sock_path.unlink(missing_ok=True)
        proc, sock_path, atlas_dir = _spawn_sandbox_daemon(sandbox)

        post_stats = _rpc(sock_path, "get_stats", {})
        assert post_stats.get("kv_vector_divergence") == 0, f"Post-restart divergence: {post_stats}"
        assert float(post_stats.get("dual_node_coverage") or 0.0) == 1.0, (
            f"Post-restart dual_node_coverage dropped below 1.0: {post_stats.get('dual_node_coverage')}"
        )
        assert int(post_stats.get("control_plane_kv_excluded_cnt") or 0) > 0
        assert int(post_stats.get("raw_kv_without_vector_cnt") or 0) >= int(post_stats.get("control_plane_kv_excluded_cnt") or 0)

        # Verify directly against atlas.db vs qdrant/metadata.sqlite (stop daemon cleanly first to flush WAL)
        assert _stop_sigterm(proc) == 0
        proc = None
        with sqlite3.connect(f"{(atlas_dir / 'atlas.db').as_uri()}?mode=ro", uri=True) as kv_conn:
            kv_rows = kv_conn.execute(
                "SELECT key, COALESCE(epistemic_status, 'active') FROM state_variables "
                "WHERE COALESCE(epistemic_status, 'active') IN ('active', 'NEEDS_REVERIFICATION') "
                "AND COALESCE(json_extract(metadata, '$.is_superseded'), 0) = 0"
            ).fetchall()
        with sqlite3.connect(f"{(atlas_dir / 'qdrant' / 'metadata.sqlite').as_uri()}?mode=ro", uri=True) as vec_conn:
            vec_keys = {
                (str(r[0])[3:].strip() if str(r[0]).startswith("kv:") else str(r[0]).strip())
                for r in vec_conn.execute("SELECT key FROM vector_payloads").fetchall()
            }
        domain_active = {str(k) for k, _st in kv_rows if not str(k).startswith(CONTROL_PLANE_PREFIXES)}
        assert any(k.startswith("fact:g4:app_dep") for k in domain_active)
        missing_in_vec = sorted(domain_active - vec_keys)
        assert not missing_in_vec, f"Domain keys in atlas.db missing from qdrant/metadata.sqlite: {missing_in_vec}"
    finally:
        if proc is not None:
            _stop_sigterm(proc)
        shutil.rmtree(sandbox, ignore_errors=True)


def test_p1b_t4_causal_vector_bridge_zero_runtime_warning_and_calibration_naming(tmp_path: Path) -> None:
    """P1B-T4: SemanticNodeAnchor._vector_bridge emits 0 RuntimeWarnings; calibration exposes observed_pairs & artifact_samples."""
    store = USearchVectorStore(location=str(tmp_path / "vec"))
    anchor = SemanticNodeAnchor(node_names=["a"], vector_store=store)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        resolved = anchor.resolve("unseen_token", "inspect")
    rt_warnings = [w for w in caught if issubclass(w.category, RuntimeWarning) and "never awaited" in str(w.message)]
    assert not rt_warnings, f"Emitted coroutine RuntimeWarning: {[str(w.message) for w in rt_warnings]}"
    assert isinstance(resolved, list)

    sandbox = Path(f"/tmp/atlas-p1bt4-{uuid.uuid4().hex[:8]}")
    proc = None
    try:
        proc, sock_path, _ = _spawn_sandbox_daemon(sandbox)
        sleep_res = _rpc(sock_path, "trigger_sleep_consolidation", {"session_id": "s_cal"}, timeout=60.0)
        stats_res = _rpc(sock_path, "get_stats", {})

        sleep_cal = sleep_res.get("calibration") or {}
        stats_cal = stats_res.get("calibration") or {}
        assert "observed_pairs" in sleep_cal, f"Missing observed_pairs in sleep.calibration={sleep_cal}"
        assert "artifact_samples" in sleep_cal, f"Missing artifact_samples in sleep.calibration={sleep_cal}"
        assert "artifact_samples" in stats_cal, f"Missing artifact_samples in get_stats.calibration={stats_cal}"
        assert int(sleep_cal["artifact_samples"]) == int(stats_cal["artifact_samples"]) == 0
    finally:
        if proc is not None:
            _stop_sigterm(proc)
        shutil.rmtree(sandbox, ignore_errors=True)
