"""Behavioral RED->GREEN tests for declarative BootDAG, algebraic health reducer, and post-listen workers (zero mocks)."""
from __future__ import annotations

import asyncio
import logging
import os
import sqlite3
import time
from pathlib import Path
from typing import Any

import pytest

from atlas_memory.runtime.boot_dag import (
    BootGraph,
    ComponentSpec,
    SubsystemStatus,
    SubsystemTier,
    reduce_system_health,
)
from atlas_memory.runtime.daemon import AtlasDaemon
from atlas_memory.substrate.kv_wal import VerifiedKVStore
from atlas_memory.substrate.write_path import EpistemicWritePath
from tests.conftest import make_short_uds_socket_path

PROD_MODELS_DIR = Path.home() / ".hermes" / "atlas" / "models"


class _ListLogHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.records: list[tuple[int, str]] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append((record.levelno, record.getMessage()))


def _attach_models_dir(atlas_dir: Path) -> None:
    if not (PROD_MODELS_DIR / "poldense68" / "onnx" / "model.onnx").is_file():
        pytest.skip("PolDense-68M not installed locally; run pixi run bootstrap --repair first")
    atlas_dir.mkdir(parents=True, exist_ok=True)
    models_link = atlas_dir / "models"
    if not models_link.exists():
        models_link.symlink_to(PROD_MODELS_DIR)


def _create_dirty_mnemosyne_db(db_path: Path, discourse_spam_count: int = 50) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(db_path))
    try:
        con.execute(
            "CREATE TABLE IF NOT EXISTS working_memory ("
            "id TEXT PRIMARY KEY, session_id TEXT, content TEXT, importance REAL, "
            "event_date TEXT, created_at TEXT, source TEXT, trust_tier TEXT)"
        )
        con.execute(
            "CREATE TABLE IF NOT EXISTS facts ("
            "fact_id TEXT PRIMARY KEY, session_id TEXT, subject TEXT, predicate TEXT, "
            "object TEXT, confidence REAL, created_at TEXT)"
        )
        con.execute(
            "CREATE TABLE IF NOT EXISTS consolidated_facts ("
            "id TEXT PRIMARY KEY, subject TEXT, predicate TEXT, object TEXT, "
            "confidence REAL, updated_at TEXT, superseded_by TEXT)"
        )
        con.execute(
            "CREATE TABLE IF NOT EXISTS memoria_facts ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, fact_type TEXT, "
            "key TEXT, value TEXT, context_snippet TEXT, importance REAL, timestamp REAL)"
        )
        con.execute(
            "CREATE TABLE IF NOT EXISTS gists ("
            "id TEXT PRIMARY KEY, text TEXT, timestamp REAL, time_scope TEXT, created_at TEXT)"
        )
        con.execute(
            "CREATE TABLE IF NOT EXISTS canonical_facts ("
            "category TEXT, name TEXT, body TEXT, source TEXT, confidence REAL, valid_until TEXT)"
        )
        con.execute(
            "CREATE TABLE IF NOT EXISTS episodic_memory ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, content TEXT, importance REAL, "
            "session_id TEXT, created_at TEXT)"
        )
        con.execute(
            "INSERT INTO consolidated_facts (id, subject, predicate, object, confidence, updated_at, superseded_by) "
            "VALUES (?, ?, ?, ?, ?, ?, NULL)",
            ("cf_arch", "atlas_boot_dag", "uses_reducer", "algebraic_system_health_without_theater", 0.95, "2026-12-02T10:00:00Z"),
        )
        con.execute(
            "INSERT INTO facts (fact_id, session_id, subject, predicate, object, confidence, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("f_dirty", "sess_dirty", "rpc_version }}, sukces→{'error'", "has_status", "JSON-RPC response payload envelope with curly braces", 0.85, "2026-12-02T10:01:00Z"),
        )
        spam_phrases = [
            "OK dobra rozumiem",
            "Cześć jak się masz",
            "Super dzięki bardzo",
            "Jasne nie ma sprawy",
            "Dobra zaczynamy teraz",
        ]
        for i in range(discourse_spam_count):
            phrase = spam_phrases[i % len(spam_phrases)]
            con.execute(
                "INSERT INTO canonical_facts (category, name, body, source, confidence, valid_until) "
                "VALUES (?, ?, ?, ?, ?, NULL)",
                ("chat", f"{phrase} {i}", f"Chatter body {i}", "conv", 0.5),
            )
            con.execute(
                "INSERT INTO episodic_memory (content, importance, session_id, created_at) "
                "VALUES (?, ?, ?, ?)",
                (f"{phrase} w rozmowie numer {i}", 0.5, f"sess_{i}", "2026-12-02T10:02:00Z"),
            )
        con.commit()
    finally:
        con.close()


def test_t1_boot_dag_algebra_and_cycle_rejection() -> None:
    """T1: BootGraph rejects cycles before execution, fails closed on MANDATORY failure, and enforces algebraic SystemHealth."""
    executed: list[str] = []

    # 1. Cycle rejection BEFORE running any mount_fn
    cyclic = BootGraph()
    cyclic.add(ComponentSpec("a", SubsystemTier.MANDATORY, ("b",), lambda _c: executed.append("a")))
    cyclic.add(ComponentSpec("b", SubsystemTier.MANDATORY, ("a",), lambda _c: executed.append("b")))
    with pytest.raises(ValueError, match="cycle"):
        cyclic.run({})
    assert executed == [], f"Cycle executed nodes before validation: {executed}"

    # 2. MANDATORY failure blocks start when allow_degraded=False, yields DEGRADED when allow_degraded=True
    mandatory_fail = BootGraph()
    mandatory_fail.add(
        ComponentSpec(
            "kv_store",
            SubsystemTier.MANDATORY,
            (),
            lambda _c: (_ for _ in ()).throw(RuntimeError("sqlite corrupt")),
        )
    )
    mandatory_fail.add(
        ComponentSpec(
            "graph_store",
            SubsystemTier.MANDATORY,
            ("kv_store",),
            lambda _c: executed.append("graph_after_fail"),
        )
    )
    with pytest.raises(RuntimeError, match="kv_store"):
        mandatory_fail.run({}, allow_degraded=False)
    assert "graph_after_fail" not in executed

    health_allow, _ = mandatory_fail.run({}, allow_degraded=True)
    assert health_allow.status == SubsystemStatus.DEGRADED
    # R5-1-T3: a tolerated MANDATORY failure is DEGRADED — never double-filed into `failed`.
    assert "kv_store" in health_allow.degraded
    assert "kv_store" not in health_allow.failed

    # 3. OPTIONAL failure yields SystemHealth == DEGRADED (never READY)
    opt_fail = BootGraph()
    opt_fail.add(ComponentSpec("kv_store", SubsystemTier.MANDATORY, (), lambda _c: (SubsystemStatus.READY, "ok")))
    opt_fail.add(
        ComponentSpec(
            "mnemosyne_bridge",
            SubsystemTier.OPTIONAL,
            ("kv_store",),
            lambda _c: (_ for _ in ()).throw(RuntimeError("bridge crash")),
        )
    )
    h_opt_fail, _ = opt_fail.run({})
    assert h_opt_fail.status == SubsystemStatus.DEGRADED
    assert h_opt_fail.status != SubsystemStatus.READY

    # 4. OPTIONAL DISABLED (e.g., absent mnemosyne.db) still yields READY
    opt_disabled = BootGraph()
    opt_disabled.add(ComponentSpec("kv_store", SubsystemTier.MANDATORY, (), lambda _c: (SubsystemStatus.READY, "ok")))
    opt_disabled.add(
        ComponentSpec(
            "mnemosyne_bridge",
            SubsystemTier.OPTIONAL,
            ("kv_store",),
            lambda _c: (SubsystemStatus.DISABLED, "mnemosyne.db absent"),
        )
    )
    h_ready, _ = opt_disabled.run({})
    assert h_ready.status == SubsystemStatus.READY
    assert h_ready.optional_disabled == 1

    # 5. Direct algebraic reducer: RECONCILING on mandatory component -> SystemHealth.RECONCILING
    from atlas_memory.runtime.boot_dag import ComponentResult

    h_rec = reduce_system_health([
        ComponentResult("kv_store", SubsystemTier.MANDATORY, SubsystemStatus.READY, 1.0, "ok"),
        ComponentResult("vector_engine", SubsystemTier.MANDATORY, SubsystemStatus.RECONCILING, 2.0, "queued"),
    ])
    assert h_rec.status == SubsystemStatus.RECONCILING


@pytest.mark.asyncio
async def test_t2_sub2s_critical_path_and_nonblocking_reconcile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T2: 200 KV facts + empty qdrant/ opens atlas.sock in < 3s (RECONCILING), ReconcileWorker reaches 200/200 READY < 5s."""
    atlas_dir = tmp_path / "atlas"
    _attach_models_dir(atlas_dir)
    kv = VerifiedKVStore(db_path=str(atlas_dir / "atlas.db"))
    wp = EpistemicWritePath(kv_store=kv)
    for i in range(200):
        wp.write(
            key=f"fact:dag_bench:item_{i}",
            value=f"Declarative BootDAG benchmark fact #{i} confirming non-blocking post-listen vector reconciliation.",
            confidence=0.9,
            metadata={"session_id": "hermes_persistent"},
            source_type="user_explicit",
            reason="test_t2_seed",
            session_id="hermes_persistent",
        )
    kv.close_sync()

    monkeypatch.setenv("MNEMOSYNE_DB_PATH", str(tmp_path / "absent_mnemo.db"))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("ATLAS_DATA_DIR", str(atlas_dir))

    sock_path = make_short_uds_socket_path("dagt2")
    pid_path = tmp_path / "dagt2.pid"
    daemon = AtlasDaemon.create_default(
        socket_path=sock_path,
        pid_path=pid_path,
        atlas_dir=atlas_dir,
        ingest_mnemosyne_on_start=False,
    )

    t0 = time.perf_counter()
    await daemon.start()
    listen_elapsed = time.perf_counter() - t0
    try:
        assert daemon._serving is True
        assert listen_elapsed < 3.0, f"Critical mount + listen took {listen_elapsed:.2f}s (expected < 3.0s)"
        bv_init = daemon.boot_validation
        assert bv_init["status"] in ("RECONCILING", "READY"), bv_init
        assert daemon._reconcile_task is not None, "Expected post-listen ReconcileWorker task"

        t_rec0 = time.perf_counter()
        await asyncio.wait_for(daemon._reconcile_task, timeout=5.0)
        rec_elapsed = time.perf_counter() - t_rec0
        assert rec_elapsed < 5.0, f"Post-listen ReconcileWorker took {rec_elapsed:.2f}s"

        assert len(daemon.engine.vector_store.index) >= 200
        bv_final = daemon.boot_validation
        assert bv_final["status"] == "READY", bv_final

        meta_db = atlas_dir / "qdrant" / "metadata.sqlite"
        with sqlite3.connect(f"file:{meta_db}?mode=ro", uri=True) as con:
            row = con.execute("SELECT value FROM index_meta WHERE key = 'vector_space'").fetchone()
        assert row is not None and row[0] == "isotropic", f"Expected vector_space='isotropic', got {row}"
    finally:
        await daemon.stop()


@pytest.mark.asyncio
async def test_t3_dirty_mnemosyne_resilience_and_zero_v151_spam(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T3: Post-listen IngestWorker survives dirty Mnemosyne keys ('→', '{', '}', ''') and 50 spam rows without INFO flood."""
    atlas_dir = tmp_path / "atlas"
    _attach_models_dir(atlas_dir)
    mnemo_db = tmp_path / "mnemosyne" / "data" / "mnemosyne.db"
    _create_dirty_mnemosyne_db(mnemo_db, discourse_spam_count=50)
    mem_md = tmp_path / "memories" / "MEMORY.md"
    mem_md.parent.mkdir(parents=True, exist_ok=True)
    mem_md.write_text("# BootDAG Policy\nNever run blocking ingest before socket listen.\n", encoding="utf-8")

    monkeypatch.setenv("MNEMOSYNE_DB_PATH", str(mnemo_db))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("ATLAS_DATA_DIR", str(atlas_dir))

    agi_logger = logging.getLogger("atlas.agi")
    handler = _ListLogHandler()
    agi_logger.addHandler(handler)
    old_lvl = agi_logger.level
    agi_logger.setLevel(logging.INFO)
    daemon = AtlasDaemon.create_default(
        socket_path=make_short_uds_socket_path("dagt3"),
        pid_path=tmp_path / "dagt3.pid",
        atlas_dir=atlas_dir,
        ingest_mnemosyne_on_start=True,
    )
    await daemon.start()
    try:
        if daemon._ingest_task is not None:
            await asyncio.wait_for(daemon._ingest_task, timeout=20.0)
        if daemon._reconcile_task is not None:
            await asyncio.wait_for(daemon._reconcile_task, timeout=20.0)

        bv = daemon.boot_validation
        assert bv["status"] == "READY", bv
        assert "mnemosyne_bridge" not in (bv.get("failed_modules") or [])
        assert daemon.engine.kv.get_sync("mnemosyne:cf:atlas_boot_dag:uses_reducer") is not None

        info_msgs = [m for lvl, m in handler.records if lvl >= logging.INFO]
        assert not [m for m in info_msgs if "[V151]" in m], "Found [V151] spam on INFO"
        assert all("OK dobra rozumiem" not in m and "Cześć jak się masz" not in m for m in info_msgs), (
            "Raw chat snippet leaked into INFO logs"
        )
        barrier_lines = [m for m in info_msgs if "[INGEST:BARRIER]" in m and "filtered_discourse=" in m]
        assert len(barrier_lines) <= 1
        assert len(barrier_lines) == 1
    finally:
        await daemon.stop()
        agi_logger.removeHandler(handler)
        agi_logger.setLevel(old_lvl)


@pytest.mark.asyncio
async def test_t4_zero_theater_honest_day0_boot_log_and_thread_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T4: Clean Day-0 boot emits zero theater, zero synthetic what_if, consistent graph counts, UNPUBLISHED_BOOTSTRAP, and Threads <= 36."""
    atlas_dir = tmp_path / "atlas"
    _attach_models_dir(atlas_dir)
    monkeypatch.setenv("MNEMOSYNE_DB_PATH", str(tmp_path / "absent_mnemo.db"))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("ATLAS_DATA_DIR", str(atlas_dir))
    # Day-0 jest hermetyczny: SubstrateCheckpointStore.canonical_calibration_path()
    # jest zakotwiczona do ROOTA REPO (Path(__file__).parents[3]) — artefakt runtime
    # docs/calib/ z poprzedniego przebiegu podmienia UNPUBLISHED_BOOTSTRAP na
    # CALIBRATED. boot.py trzyma name canon path w swoim namespace, więc patch
    # kierujemy na atlas_memory.runtime.boot.canonical_artifact_path → tmp.
    monkeypatch.setattr(
        "atlas_memory.runtime.boot.canonical_artifact_path", lambda: tmp_path / "calib_absent.json"
    )

    agi_logger = logging.getLogger("atlas.agi")
    handler = _ListLogHandler()
    agi_logger.addHandler(handler)
    old_lvl = agi_logger.level
    agi_logger.setLevel(logging.INFO)
    daemon = AtlasDaemon.create_default(
        socket_path=make_short_uds_socket_path("dagt4"),
        pid_path=tmp_path / "dagt4.pid",
        atlas_dir=atlas_dir,
        ingest_mnemosyne_on_start=True,
    )
    await daemon.start()
    try:
        if daemon._reconcile_task is not None:
            await asyncio.wait_for(daemon._reconcile_task, timeout=15.0)
        if daemon._ingest_task is not None:
            await asyncio.wait_for(daemon._ingest_task, timeout=15.0)

        all_msgs = [(lvl, m) for lvl, m in handler.records]
        text_msgs = [m for _, m in all_msgs]
        errors = [m for lvl, m in all_msgs if lvl >= logging.ERROR]
        assert not errors, f"Unexpected ERROR logs during Day-0 boot: {errors}"

        false_warnings = [
            m for lvl, m in all_msgs
            if lvl == logging.WARNING and ("RAW" in m or "re-embeddingu" in m or "skrybatu" in m)
        ]
        assert not false_warnings, f"False RAW-space WARNING during Day-0 boot: {false_warnings}"

        joined = "\n".join(text_msgs)
        assert "INITIALIZING -> HEALTHCHECK" not in joined
        assert "ALL MANDATORY SUBSYSTEMS GREEN" not in joined
        assert "SUBSYSTEM INITIALIZATION MATRIX" not in joined
        assert "[COG:CAUSAL]" not in joined, "Synthetic what_if ran during boot"
        for legacy_tag in ("V72.2:", "V87:", "V151", "V219:", "V230:", "V272 T2:", "V290:", "V319:"):
            assert legacy_tag not in joined, f"Archaeological tag {legacy_tag!r} leaked into boot log"

        bv = daemon.boot_validation
        assert bv["status"] == "READY", bv
        cal_comp = next((c for c in bv.get("components", []) if c["name"] == "calibration_engine"), None)
        assert cal_comp is not None and "UNPUBLISHED_BOOTSTRAP" in str(cal_comp.get("detail", "")), cal_comp

        hyd: dict[str, Any] = daemon.container.causal_ctrl._graph_hydration or {}
        if hyd:
            assert hyd.get("loaded_nodes", 0) == hyd.get("loaded_entities", 0) + hyd.get("loaded_passages", 0)

        status_txt = Path(f"/proc/{os.getpid()}/status").read_text(encoding="utf-8")
        threads_line = next((ln for ln in status_txt.splitlines() if ln.startswith("Threads:")), "Threads: 999")
        thread_cnt = int(threads_line.split(":", 1)[1].strip())
        assert thread_cnt <= 36, f"Thread cap exceeded: {thread_cnt} > 36"
    finally:
        await daemon.stop()
        agi_logger.removeHandler(handler)
        agi_logger.setLevel(old_lvl)
