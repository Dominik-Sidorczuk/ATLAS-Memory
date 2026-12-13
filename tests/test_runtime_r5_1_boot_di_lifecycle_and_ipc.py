"""R5-1 RED->GREEN gate: single Boot-DI graph, ConformalPID protection, safe shutdown, hardened UDS.

Three groups (zero mocks, zero PII):
  R5-1-T1  boot.py         one write_path/hot_buffer graph, NEEDS_REVERIFICATION reconcile, calibration isolation
  R5-1-T2  daemon.py       learned ConformalPID survives feedback, sleep_ctrl handler target, atlas.lock lifetime, stop() order
  R5-1-T3  ipc/loader/dag  UDS frame ceiling (sync+async), no select.select in pool, extra_flags cache hash + flock, degraded!=failed

Every behavioral assertion is a production contract from the R5-1 directive. Structural halves
(stop() ordering, cache-key composition) use inspect.getsource() because the defect there is a
statement shape, not a value. All data roots are redirected under tmp; ~/.hermes/atlas is only read
through a models symlink and never written.
"""
from __future__ import annotations

import asyncio
import contextlib
import fcntl
import inspect
import json
import os
import re
import socket
import sqlite3
import struct
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Iterator

import pytest

from atlas_memory.math.inference import CalibrationEngine, IsotonicCalibrator
from atlas_memory.runtime import cpp23_loader
from atlas_memory.runtime.boot import canonical_artifact_path, reconcile_vector_index_with_kv
from atlas_memory.runtime.boot_dag import (
    BootGraph,
    ComponentResult,
    ComponentSpec,
    SubsystemStatus,
    SubsystemTier,
    reduce_system_health,
)
from atlas_memory.runtime.daemon import (
    AtlasDaemon,
    DaemonIOHandler,
    can_safely_unlink_socket,
    is_daemon_pid_alive,
)
from atlas_memory.runtime.ipc_client import (
    AtlasDaemonClient,
    SyncUDSConnectionPool,
    send_uds_request_sync,
)
from atlas_memory.spec.constants import MAX_RPC_PAYLOAD_BYTES
from atlas_memory.spec.errors import AtlasTransportError
from atlas_memory.spec.models import ActionPlan, LatentState, PredictedTransition
from atlas_memory.telemetry.pipeline import emit_metrics_record

# Resolved once at import time, before any monkeypatched HOME can hide it.
_PROD_MODELS_DIR = Path(
    os.environ.get("ATLAS_TEST_MODELS_DIR", "").strip() or (Path.home() / ".hermes" / "atlas" / "models")
)
_MISSING = object()


def make_short_uds_socket_path(prefix: str = "atlas-iso") -> Path:
    """Short AF_UNIX socket path under /tmp (< 104B limit even with long TMPDIR)."""
    clean_prefix = re.sub(r"[^a-zA-Z0-9_-]", "", str(prefix or "atlas-iso"))[:16] or "atlas-iso"
    return Path(f"/tmp/{clean_prefix}-{uuid.uuid4().hex[:8]}.sock")


# ---------------------------------------------------------------------------
# isolation helpers (HOME / HERMES_HOME / ATLAS_DIR never point at production)
# ---------------------------------------------------------------------------
def _attach_models(atlas_dir: Path) -> None:
    """Read-only symlink to the installed ONNX models so the daemon never downloads."""
    if not (_PROD_MODELS_DIR / "poldense68" / "onnx" / "model.onnx").is_file():
        pytest.skip("PolDense-68M not installed locally; run pixi run bootstrap --repair first")
    atlas_dir.mkdir(parents=True, exist_ok=True)
    link = atlas_dir / "models"
    if not link.exists():
        link.symlink_to(_PROD_MODELS_DIR)


def _redirect_data_roots(monkeypatch: pytest.MonkeyPatch, atlas_dir: Path, default_root: Path | None = None) -> None:
    """Every data-root resolver lands under tmp; production ~/.hermes is unreachable."""
    monkeypatch.delenv("ATLAS_DATA_DIR", raising=False)
    monkeypatch.delenv("ATLAS_DB_PATH", raising=False)
    monkeypatch.delenv("ATLAS_MNEMOSYNE_DB_PATH", raising=False)
    monkeypatch.delenv("ATLAS_SOCKET_PATH", raising=False)
    monkeypatch.delenv("ATLAS_PID_PATH", raising=False)
    monkeypatch.delenv("ATLAS_LOCK_PATH", raising=False)
    monkeypatch.setenv("ATLAS_DIR", str(default_root or atlas_dir))
    monkeypatch.setenv("HERMES_HOME", str((default_root or atlas_dir) / "hermes_home"))
    monkeypatch.setenv("HOME", str((default_root or atlas_dir) / "fake_home"))


def _make_daemon(atlas_dir: Path, **kwargs: Any) -> tuple[AtlasDaemon, Path, Path]:
    """Builds an isolated daemon around a short, unique UDS dir (< 104B AF_UNIX limit)."""
    uds_dir = Path(f"/tmp/r51-{uuid.uuid4().hex[:8]}")
    uds_dir.mkdir(parents=True, exist_ok=True)
    sock_path = uds_dir / "atlas.sock"
    pid_path = uds_dir / "atlas.pid"  # a get_daemon_paths() candidate, so liveness probes see it
    daemon = AtlasDaemon.create_default(
        socket_path=sock_path,
        pid_path=pid_path,
        atlas_dir=atlas_dir,
        ingest_mnemosyne_on_start=False,
        **kwargs,
    )
    return daemon, sock_path, pid_path


def _attr(obj: Any, name: str, label: str) -> Any:
    value = getattr(obj, name, _MISSING)
    assert value is not _MISSING, f"{label}.{name} is missing (DI graph incomplete)"
    return value


def _flock_held(path: Path) -> bool:
    """True when another open-file-description holds LOCK_EX on ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return True
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        return False


def _lock_candidates(sock_path: Path, atlas_dir: Path) -> list[Path]:
    return [sock_path.with_suffix(".lock"), sock_path.parent / "atlas.lock", atlas_dir / "atlas.lock"]


def _transition(state_dim: int, step: int) -> PredictedTransition:
    vector = [0.0] * state_dim
    vector[0] = float(step)
    vector[1] = 1.0
    state = LatentState(vector=vector, dimension=state_dim, step_index=step)
    return PredictedTransition(
        previous_state=state,
        action=ActionPlan(name=f"r51_action_{step}"),
        predicted_state=state,
        simulated_reward=0.5,
        uncertainty=0.25,
    )


# ===========================================================================
# R5-1-T1: boot.py — one DI graph, NEEDS_REVERIFICATION reconcile, calibration isolation
# ===========================================================================
@pytest.fixture(scope="module")
def boot_daemon(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Any]:
    atlas_dir = tmp_path_factory.mktemp("r51_t1") / "atlas"
    _attach_models(atlas_dir)
    monkeypatch = pytest.MonkeyPatch()
    _redirect_data_roots(monkeypatch, atlas_dir)
    daemon, sock_path, pid_path = _make_daemon(atlas_dir)
    try:
        yield {"daemon": daemon, "sock_path": sock_path, "pid_path": pid_path, "atlas_dir": atlas_dir}
    finally:
        monkeypatch.undo()


def test_t1_single_write_path_and_hot_buffer_graph(boot_daemon: dict[str, Any]) -> None:
    """R5-1-T1: every subsystem must share exactly ONE write_path and ONE hot_buffer instance."""
    daemon = boot_daemon["daemon"]
    engine = _attr(daemon, "engine", "daemon")
    write_path = _attr(daemon, "write_path", "daemon")
    assert write_path is _attr(engine, "write_path", "engine"), "engine.write_path != daemon.write_path"
    assert write_path is _attr(_attr(engine, "auditor", "engine"), "write_path", "engine.auditor"), (
        "engine.auditor.write_path is a different EpistemicWritePath than engine.write_path"
    )
    assert write_path is _attr(_attr(engine, "kv", "engine"), "write_path", "engine.kv"), (
        "engine.kv.write_path is a different EpistemicWritePath than engine.write_path"
    )
    assert write_path is _attr(_attr(engine, "causal_engine", "engine"), "write_path", "engine.causal_engine"), (
        "engine.causal_engine.write_path is a different EpistemicWritePath than engine.write_path"
    )
    assert write_path is _attr(_attr(engine, "procedural_store", "engine"), "write_path", "engine.procedural_store"), (
        "engine.procedural_store.write_path is a different EpistemicWritePath than engine.write_path"
    )
    hot_buffer = _attr(daemon, "hot_buffer", "daemon")
    assert hot_buffer is _attr(engine, "hot_buffer", "engine"), "engine.hot_buffer != daemon.hot_buffer"
    assert hot_buffer is _attr(write_path, "hot_buffer", "write_path"), "write_path.hot_buffer != daemon.hot_buffer"
    active_sensing = _attr(daemon, "active_sensing", "daemon")
    assert active_sensing is _attr(engine, "active_sensing", "engine"), (
        "daemon.active_sensing is not the engine's ActiveSensingEngine instance"
    )
    assert _attr(active_sensing, "kv_store", "daemon.active_sensing") is _attr(engine, "kv", "engine"), (
        "daemon.active_sensing.kv_store is not engine.kv (sense:temp:* hydration broken)"
    )


def _vector_id(vector_store: Any, key: str) -> int | None:
    for candidate in (key, key.lower()):
        pid = vector_store._key_to_id.get(candidate)
        if pid is not None:
            return int(pid)
    return None


def test_t1_needs_reverification_record_survives_vector_reconcile(boot_daemon: dict[str, Any]) -> None:
    """R5-1-T1: NEEDS_REVERIFICATION is an ACTIVE record: not an orphan, rebuilt with its reach session."""
    daemon = boot_daemon["daemon"]
    engine = _attr(daemon, "engine", "daemon")
    kv = _attr(engine, "kv", "engine")
    vector_store = _attr(engine, "vector_store", "engine")
    write_path = _attr(daemon, "write_path", "daemon")
    key = "fact:r51:needs_reverification_sentinel"

    write_result = write_path.write(
        key,
        value="R5-1 sentinel fact: gateway alpha keeps route beta alive",
        confidence=0.66,
        metadata={"source_type": "user_explicit"},
        session_id="sess_a",
        reason="r51_seed",
    )
    assert write_result.persisted, f"seed write rejected: {write_result!r}"
    assert _vector_id(vector_store, key) is not None, "seed write did not index a vector"

    # Persisted shape under test: the session lives ONLY in the `reach` column; status is NEEDS_REVERIFICATION.
    with sqlite3.connect(str(kv.db_path)) as conn:
        conn.execute("UPDATE state_variables SET epistemic_status = ? WHERE key = ?", ("NEEDS_REVERIFICATION", key))
        conn.execute("UPDATE state_variables SET reach = ? WHERE key = ?", ("session:sess_a", key))
        conn.execute(
            "UPDATE state_variables SET metadata = ? WHERE key = ?",
            (json.dumps({"source_type": "user_explicit"}), key),
        )
        conn.commit()
        row = conn.execute("SELECT epistemic_status, reach FROM state_variables WHERE key = ?", (key,)).fetchone()
    assert row == ("NEEDS_REVERIFICATION", "session:sess_a"), f"seed row shape unexpected: {row!r}"

    assert _vector_id(vector_store, key) is not None
    report = reconcile_vector_index_with_kv(kv, vector_store)
    assert _vector_id(vector_store, key) is not None, (
        f"NEEDS_REVERIFICATION record was removed as an orphan (report={report!r})"
    )
    with sqlite3.connect(str(kv.db_path)) as conn:
        status_now = conn.execute(
            "SELECT epistemic_status FROM state_variables WHERE key = ?", (key,)
        ).fetchone()[0]
    assert status_now == "NEEDS_REVERIFICATION", f"record status was rewritten during reconcile: {status_now!r}"

    # Simulate the missing-vector case: the record must be re-indexed with its session preserved.
    assert vector_store.delete_by_upsert_key_sync(key) >= 1, "could not remove the vector to simulate the missing case"
    report2 = reconcile_vector_index_with_kv(kv, vector_store)
    pid = _vector_id(vector_store, key)
    assert pid is not None, f"missing vector for NEEDS_REVERIFICATION record was not rebuilt (report={report2!r})"
    payload = vector_store._payloads.get(pid) or {}
    assert str(payload.get("session_id") or "") == "sess_a", (
        f"rebuilt USearch payload lost the reach='session:sess_a' session: {payload.get('session_id')!r}"
    )
    assert str(payload.get("epistemic_status") or "") == "NEEDS_REVERIFICATION", payload


def test_t1_calibration_not_loaded_from_default_root_artifact(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """R5-1-T1: isolated atlas_dir must not load the default-root (canonical) calibration artifact."""
    default_root = tmp_path / "default_root_atlas"
    atlas_dir = tmp_path / "iso_atlas"
    _attach_models(default_root)
    _attach_models(atlas_dir)
    _redirect_data_roots(monkeypatch, atlas_dir, default_root=default_root)

    sentinel_path = default_root / "calibration_artifact.json"
    sentinel = IsotonicCalibrator(
        knots_x=[0.0, 0.5, 1.0],
        knots_y=[0.0, 0.6, 1.0],
        optimal_threshold=0.66,
        threshold_selection_reason="learned",
        optimal_margin=0.02,
        margin_selection_reason="learned",
        version_id="pava",
        n_samples=128,
        by_type={
            "prose": {
                "is_published": True,
                "optimal_threshold": 0.66,
                "threshold_selection_reason": "learned",
                "optimal_margin": 0.02,
                "margin_selection_reason": "learned",
                "n_samples": 128,
            }
        },
    )
    sentinel.save_artifact(sentinel_path)
    assert sentinel_path.is_file(), "sentinel calibration artifact was not written"

    probe = CalibrationEngine(artifact_path=str(sentinel_path), enabled=True)
    assert probe.calibrator is not None, "sentinel artifact is unreadable (harness defect, not product RED)"
    _probe_types = dict(probe.calibrator.by_type or {})
    assert _probe_types.get("prose", {}).get("is_published") is True, _probe_types

    monkeypatch.setattr(
        "atlas_memory.runtime.boot.canonical_artifact_path", lambda: sentinel_path, raising=True
    )
    assert canonical_artifact_path() == sentinel_path, "canonical path patch did not land (harness defect)"

    assert not (atlas_dir / "calibration.json").exists()
    assert not (atlas_dir / "calibration_artifact.json").exists()

    daemon, _sock, _pid = _make_daemon(atlas_dir, enable_calibrated_thresholds=True)
    try:
        components = (daemon.boot_validation or {}).get("components") or []
        detail = "".join(
            str(comp.get("detail") or "") for comp in components if str(comp.get("name")) == "calibration_engine"
        )
        assert detail, "boot_validation exposes no calibration_engine component (harness defect)"
        assert "cal_state=UNPUBLISHED_BOOTSTRAP" in detail, (
            f"isolated daemon loaded a calibration artifact from the default root: {detail!r}"
        )
        assert "prose" not in detail, f"default-root published types leaked into an isolated boot: {detail!r}"
    finally:
        with contextlib.suppress(Exception):
            asyncio.run(daemon.stop())


# ===========================================================================
# R5-1-T2: daemon.py — ConformalPID protection, sleep_ctrl target, lock, stop() order
# ===========================================================================
@pytest.mark.asyncio
async def test_t2_feedback_loop_preserves_learned_conformal_pid(boot_daemon: dict[str, Any]) -> None:
    """R5-1-T2: one feedback pass must not overwrite a trained ConformalPID quantile (steps > 0)."""
    daemon = boot_daemon["daemon"]
    prefetch = _attr(daemon, "prefetch_engine", "daemon")
    pid = _attr(prefetch, "_conformal_pid", "daemon.prefetch_engine")
    learned = 0.8125
    pid.quantile = learned
    pid.steps = 9
    prefetch._last_conformal_quantile = learned

    # Real telemetry records: the loop only acts when read_telemetry_window() is non-empty.
    for tick in range(3):
        emit_metrics_record(
            event="recall",
            outcome="admitted",
            subsystem="r51.contract",
            latency_ms=1.0 + tick,
            fields={
                "jepa_divergence": 0.9,
                "query_novelty_cosine_dist": 0.3,
                "cpof_severity_prob": 0.8,
                "tokens_pruned": 2.0,
            },
        )

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setenv("ATLAS_TELEMETRY_FEEDBACK_INTERVAL_S", "0.01")
    monkeypatch.setenv("ATLAS_TELEMETRY_WINDOW_S", "900")
    daemon._stopping = False
    task = asyncio.create_task(daemon._telemetry_feedback_loop())
    try:
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline and getattr(daemon, "_last_telemetry_stats", None) is None:
            await asyncio.sleep(0.02)
        stats = getattr(daemon, "_last_telemetry_stats", None)
        assert stats is not None, "feedback loop never completed a pass (harness defect, not product RED)"

        assert pid.steps == 9, "ConformalPID step counter was reset by the feedback loop"
        assert abs(float(pid.quantile) - learned) < 1e-9, (
            f"learned ConformalPID quantile {learned} was overwritten by the static base_thr gate: {pid.quantile}"
        )
        assert abs(float(prefetch._last_conformal_quantile) - learned) < 1e-9, (
            "prefetch_engine._last_conformal_quantile was overwritten by the static gate"
        )
    finally:
        daemon._stopping = True
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        monkeypatch.undo()


def test_t2_sleep_trigger_targets_existing_sleep_ctrl_handler(boot_daemon: dict[str, Any]) -> None:
    """R5-1-T2: autonomous sleep must be dispatched on sleep_ctrl, not the non-existent daemon method."""
    loop_src = inspect.getsource(DaemonIOHandler._telemetry_feedback_loop)
    assert "d._handle_trigger_sleep_consolidation" not in loop_src, (
        "feedback loop still calls the non-existent AtlasDaemon._handle_trigger_sleep_consolidation"
    )
    assert "sleep_ctrl" in loop_src, "feedback loop does not dispatch autonomous sleep on sleep_ctrl"
    assert "cognitive_tension > 0.75" in loop_src, "high-tension sleep precondition disappeared from the feedback loop"
    assert not hasattr(AtlasDaemon, "_handle_trigger_sleep_consolidation"), (
        "AtlasDaemon must not grow a fake _handle_trigger_sleep_consolidation shim"
    )

    daemon = boot_daemon["daemon"]
    sleep_ctrl = _attr(daemon, "sleep_ctrl", "daemon")
    assert hasattr(sleep_ctrl, "_handle_trigger_sleep_consolidation"), (
        f"sleep_ctrl ({type(sleep_ctrl).__name__}) does not expose _handle_trigger_sleep_consolidation"
    )
    assert callable(sleep_ctrl._handle_trigger_sleep_consolidation), "sleep handler is not callable"


class _R51SleepRecorder:
    """Hand-built recording sleep controller (no mock library, no unittest.mock)."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self._is_sleeping = False

    async def _handle_trigger_sleep_consolidation(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.calls.append(dict(payload or {}))
        return {"ok": True}


class _R51ContainerStub:
    """Minimal runtime container exposing only the sleep-controller seam used by the feedback loop."""

    def __init__(self, sleep_ctrl: Any) -> None:
        self.sleep_ctrl = sleep_ctrl


@pytest.mark.asyncio
async def test_t2_high_tension_dispatches_autonomous_sleep_on_sleep_ctrl(boot_daemon: dict[str, Any]) -> None:
    """R5-1-T2: cognitive_tension > 0.75 must actually INVOKE sleep_ctrl's consolidation handler."""
    daemon = boot_daemon["daemon"]
    original_container = daemon.container
    recorder = _R51SleepRecorder()
    daemon.container = _R51ContainerStub(recorder)

    high_tension = [
        {"fields": {"jepa_divergence": 0.99, "cpof_severity_prob": 0.99, "tokens_pruned": 3.0}, "state": {}}
    ]
    patch = pytest.MonkeyPatch()
    patch.setattr(
        "atlas_memory.runtime.daemon.read_telemetry_window", lambda **kwargs: list(high_tension), raising=True
    )
    patch.setattr(
        "atlas_memory.runtime.daemon.get_cognitive_homeostasis_metrics",
        lambda **kwargs: {"adverse_half_life_rate": 1.0},
        raising=True,
    )
    patch.setenv("ATLAS_TELEMETRY_FEEDBACK_INTERVAL_S", "0.01")
    patch.setenv("ATLAS_TELEMETRY_WINDOW_S", "900")
    daemon._stopping = False
    task = asyncio.create_task(daemon._telemetry_feedback_loop())
    try:
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline and not recorder.calls:
            await asyncio.sleep(0.02)
        assert recorder.calls, (
            "cognitive_tension=0.9935 never dispatched autonomous sleep on "
            "sleep_ctrl._handle_trigger_sleep_consolidation"
        )
        assert str(recorder.calls[0].get("trigger_source") or "") == "high_cognitive_tension", recorder.calls[0]
    finally:
        daemon._stopping = True
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        for leftover in list(daemon._bg_tasks):
            if not leftover.done():
                leftover.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await leftover
        daemon.container = original_container
        patch.undo()


@pytest.mark.asyncio
async def test_t2_lock_held_while_serving_and_stop_flushes_isolated_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R5-1-T2: atlas.lock is flock-held for the daemon lifetime; stop() flushes STOPPED before closing stores."""
    default_root = tmp_path / "default_root_atlas"
    atlas_dir = tmp_path / "iso_atlas"
    _attach_models(default_root)
    _attach_models(atlas_dir)
    _redirect_data_roots(monkeypatch, atlas_dir, default_root=default_root)

    daemon, sock_path, pid_path = _make_daemon(atlas_dir)
    await daemon.start()
    try:
        assert sock_path.exists(), "daemon did not bind its UDS socket"
        assert pid_path.exists(), "daemon did not write its PID file"
        assert is_daemon_pid_alive(sock_path) is True
        assert can_safely_unlink_socket(sock_path) is False

        # Lock evidence must survive PID-file removal (the flock, not the PID file, keeps the socket safe).
        pid_path.unlink(missing_ok=True)
        sock_path.with_suffix(".pid").unlink(missing_ok=True)
        held = [str(p) for p in _lock_candidates(sock_path, atlas_dir) if _flock_held(p)]
        assert held, "atlas.lock is not flock-held for the daemon lifetime (stale socket could be murdered)"
        assert is_daemon_pid_alive(sock_path) is True, "liveness probe lost the daemon flock after PID removal"
        assert can_safely_unlink_socket(sock_path) is False

        buffer = _attr(_attr(daemon, "engine", "daemon"), "trajectory_buffer", "engine")
        buffer.append_transition(_transition(int(buffer.state_dim), 1), session_id="sess_r51")
        assert len(buffer.trajectories) >= 1
    finally:
        await daemon.stop()
        for leftover in list(daemon._bg_tasks):
            if not leftover.done():
                leftover.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await leftover

    released = [str(p) for p in _lock_candidates(sock_path, atlas_dir) if _flock_held(p)]
    assert not released, f"atlas.lock still flock-held after stop(): {released}"
    assert is_daemon_pid_alive(sock_path) is False
    assert can_safely_unlink_socket(sock_path) is True
    assert all(task.done() for task in daemon._bg_tasks), "stop() left background tasks running"
    assert (atlas_dir / "trajectories.parquet").is_file(), (
        "trajectory buffer was not flushed into the daemon's own base_dir on stop()"
    )
    default_parquet = default_root / "trajectories.parquet"
    assert not default_parquet.exists(), f"stop() flushed trajectories into the default root: {default_parquet}"


def test_t2_stop_sequence_contract() -> None:
    """R5-1-T2: stop() must emit STOPPED, flush telemetry and sync trajectories to base_dir BEFORE closing stores."""
    stop_src = inspect.getsource(AtlasDaemon.stop)
    stopped_at = stop_src.find("STOPPED")
    close_at = stop_src.find("_close_underlying_stores")
    flush_at = stop_src.find("flush_metrics_ring")
    assert stopped_at != -1 and close_at != -1 and flush_at != -1, (
        "stop() lost one of: STOPPED emission, flush_metrics_ring, _close_underlying_stores"
    )
    assert stopped_at < close_at, (
        "stop() emits the STOPPED lifecycle event AFTER _close_underlying_stores() (record lost on closed stores)"
    )
    assert flush_at < close_at, "stop() does not flush the metrics ring before closing stores"
    assert re.search(r"sync_to_default_parquet\(\s*[^)\s]", stop_src), (
        "stop() calls traj_buf.sync_to_default_parquet() without the engine base_dir argument"
    )


# ===========================================================================
# R5-1-T3: ipc_client.py + cpp23_loader.py + boot_dag.py
# ===========================================================================
class _OversizeFakeServer(threading.Thread):
    """Real UDS peer: answers every request with an oversized >I frame header and stays silent."""

    def __init__(self, path: Path, declared_len: int) -> None:
        super().__init__(daemon=True, name="r51-oversize-peer")
        self.path = path
        self.declared_len = declared_len
        self._stop = threading.Event()
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._sock.settimeout(5.0)
        self._sock.bind(str(path))
        self._sock.listen(4)
        self._conns: list[socket.socket] = []

    def run(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except OSError:
                return
            self._conns.append(conn)
            try:
                conn.settimeout(5.0)
                header = b""
                while len(header) < 4:
                    chunk = conn.recv(4 - len(header))
                    if not chunk:
                        break
                    header += chunk
                if len(header) == 4:
                    (req_len,) = struct.unpack(">I", header)
                    body = b""
                    while len(body) < req_len:
                        chunk = conn.recv(min(65536, req_len - len(body)))
                        if not chunk:
                            break
                        body += chunk
                    conn.sendall(struct.pack(">I", self.declared_len))
            except OSError:
                pass

    def close(self) -> None:
        self._stop.set()
        with contextlib.suppress(OSError):
            self._sock.close()
        for conn in self._conns:
            with contextlib.suppress(OSError):
                conn.close()
        self.join(timeout=2.0)
        self.path.unlink(missing_ok=True)


def test_t3_sync_transport_refuses_oversize_frame_before_allocation(tmp_path: Path) -> None:
    """R5-1-T3: resp_len > MAX_RPC_PAYLOAD_BYTES raises ipc_oversize_frame without allocating or blocking."""
    sock_path = make_short_uds_socket_path("r51sync")
    declared = int(MAX_RPC_PAYLOAD_BYTES) + 1
    server = _OversizeFakeServer(sock_path, declared)
    server.start()
    try:
        started = time.perf_counter()
        with pytest.raises(AtlasTransportError) as excinfo:
            send_uds_request_sync(sock_path, method="ping", timeout=8.0)
        elapsed = time.perf_counter() - started
        assert excinfo.value.reason == "ipc_oversize_frame", (
            f"oversize sync frame raised reason={excinfo.value.reason!r}, expected 'ipc_oversize_frame'"
        )
        assert elapsed < 2.0, f"sync oversize frame was not refused before allocation (took {elapsed:.2f}s)"
    finally:
        server.close()
        sock_path.unlink(missing_ok=True)


def _async_oversize_handler(declared_len: int):
    async def _handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            with contextlib.suppress(Exception):
                length = await asyncio.wait_for(reader.readexactly(4), timeout=2.0)
                (req_len,) = struct.unpack(">I", length)
                if req_len:
                    await asyncio.wait_for(reader.readexactly(req_len), timeout=2.0)
            writer.write(struct.pack(">I", declared_len))
            await writer.drain()
            await asyncio.sleep(3.0)
        except (asyncio.CancelledError, OSError):
            return
        finally:
            with contextlib.suppress(OSError):
                writer.close()

    return _handler


def test_t3_async_transport_refuses_oversize_frame_before_allocation(tmp_path: Path) -> None:
    """R5-1-T3: AtlasDaemonClient.call() applies the same frame ceiling to the async path."""
    sock_path = make_short_uds_socket_path("r51async")
    declared = int(MAX_RPC_PAYLOAD_BYTES) + 1

    async def _scenario() -> tuple[str, float]:
        server = await asyncio.start_unix_server(_async_oversize_handler(declared), path=str(sock_path))
        client = AtlasDaemonClient(socket_path=sock_path, timeout=2.0)
        try:
            started = time.perf_counter()
            try:
                await client.call("ping", timeout=2.0)
            except AtlasTransportError as exc:
                return str(exc.reason), time.perf_counter() - started
            return "no-error", time.perf_counter() - started
        finally:
            with contextlib.suppress(Exception):
                await client.close()
            server.close()
            await server.wait_closed()
            sock_path.unlink(missing_ok=True)

    reason, elapsed = asyncio.run(_scenario())
    assert reason == "ipc_oversize_frame", (
        f"oversize async frame raised reason={reason!r}, expected 'ipc_oversize_frame'"
    )
    assert elapsed < 1.5, f"async oversize frame blocked the reader for {elapsed:.2f}s (no pre-allocation refusal)"


def test_t3_pool_liveness_uses_poll_not_select_select() -> None:
    """R5-1-T3: SyncUDSConnectionPool._is_alive must not use select.select (FD_SETSIZE=1024 ceiling)."""
    alive_src = inspect.getsource(SyncUDSConnectionPool._is_alive)
    assert "select.select" not in alive_src, "_is_alive still calls select.select() (FD_SETSIZE ceiling)"
    assert "select.poll" in alive_src or "MSG_PEEK" in alive_src, (
        "_is_alive neither uses select.poll() nor MSG_PEEK|MSG_DONTWAIT"
    )

    left, right = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        assert SyncUDSConnectionPool._is_alive(left) is True
        right.close()
        time.sleep(0.05)
        assert SyncUDSConnectionPool._is_alive(left) is False
    finally:
        left.close()
        with contextlib.suppress(OSError):
            right.close()


def test_t3_cpp23_cache_key_includes_flags_and_is_flock_guarded() -> None:
    """R5-1-T3: the .so cache hash covers extra_flags; compile/sweep is flock-guarded on .cpp23_compile.lock."""
    module_src = inspect.getsource(cpp23_loader)
    ensure_src = inspect.getsource(cpp23_loader.ensure_loaded)
    compile_sig = inspect.signature(cpp23_loader.compile_cpp23_shared_lib)
    assert "extra_flags" in compile_sig.parameters, "compile_cpp23_shared_lib lost its extra_flags parameter"
    assert "extra_flags" in ensure_src, (
        "ensure_loaded never threads extra_flags into the cache key (two flag sets would share one .so)"
    )
    hashed_with_flags = re.search(r"hashlib\.(?:sha256|md5|blake2b)\([^)]*flags", module_src, re.DOTALL)
    assert hashed_with_flags is not None, "cache hash does not include extra_flags"
    assert "fcntl" in module_src and "flock" in module_src, "cpp23 loader has no inter-process fcntl.flock guard"
    assert ".cpp23_compile.lock" in module_src, "flock guard is not kept on the .cpp23_compile.lock lock file"
    key_fn = cpp23_loader.cpp23_build_key
    source = "int atlas_r51_probe = 1;"
    assert key_fn(extra_flags=("-O0",), source=source) != key_fn(extra_flags=("-O3",), source=source), (
        "different compiler flags alias the same cache key"
    )


def test_t3_degraded_mandatory_component_is_degraded_not_failed() -> None:
    """R5-1-T3: allow_degraded=True puts a failing MANDATORY component only into health.degraded."""
    graph = BootGraph()
    graph.add(ComponentSpec("kv_store", SubsystemTier.MANDATORY, (), lambda _st: (SubsystemStatus.READY, "ok")))

    def _explode(_st: dict[str, Any]) -> Any:
        raise RuntimeError("r51 mandatory mount failure")

    graph.add(ComponentSpec("vector_engine", SubsystemTier.MANDATORY, ("kv_store",), _explode))
    health, _ctx = graph.run({}, allow_degraded=True, emit_logs=False)
    assert health.status == SubsystemStatus.DEGRADED
    assert "vector_engine" in health.degraded, f"degraded mandatory component missing from degraded: {health.degraded!r}"
    assert "vector_engine" not in health.failed, (
        f"degraded mandatory component reported as failed too: failed={health.failed!r}"
    )
    assert "kv_store" not in health.failed

    with pytest.raises(RuntimeError):
        graph.run({}, allow_degraded=False, emit_logs=False)

    reduced = reduce_system_health(
        (
            ComponentResult(
                name="vector_engine",
                tier=SubsystemTier.MANDATORY,
                status=SubsystemStatus.DEGRADED,
                duration_ms=1.0,
                detail="mandatory_failed_allow_degraded",
                error="RuntimeError: r51 mandatory mount failure",
            ),
        )
    )
    assert "vector_engine" not in reduced.failed, f"reduce_system_health re-files DEGRADED into failed: {reduced.failed!r}"
    assert "vector_engine" in reduced.degraded
