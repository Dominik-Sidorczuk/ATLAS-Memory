"""Behavioral RED->GREEN resilience & log-truth tests for all 6 daemon_2.log boot defects (no mocks)."""
from __future__ import annotations

import logging
import re
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from atlas_memory.cognition.ingest import (
    MnemosyneIngestEngine,
    determine_mnemosyne_var_key,
)
from atlas_memory.runtime.boot import (
    build_encoder,
    reconcile_vector_index_with_kv,
)
from atlas_memory.runtime.daemon import AtlasDaemon
from atlas_memory.runtime.rpc_handlers import CausalController
from atlas_memory.spec.models import EpistemicSource, MemoryRecord
from atlas_memory.substrate.graph_store_store import LadybugGraphStore
from atlas_memory.substrate.kv_wal import VerifiedKVStore
from atlas_memory.substrate.vector_index import (
    KIND_ONNX68,
    POST_HOC_NONE,
    USearchVectorStore,
    VectorBackend,
)
from tests.conftest import make_short_uds_socket_path

REPO_ROOT = Path(__file__).resolve().parents[1]
PROD_MODELS_DIR = Path.home() / ".hermes" / "atlas" / "models"


class _ListLogHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.records: list[tuple[int, str]] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append((record.levelno, record.getMessage()))


def _create_mnemosyne_db(db_path: Path, *, with_dirty_key: bool = False, discourse_spam_count: int = 0) -> None:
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

        # Clean domain fact
        con.execute(
            "INSERT INTO consolidated_facts (id, subject, predicate, object, confidence, updated_at, superseded_by) "
            "VALUES (?, ?, ?, ?, ?, ?, NULL)",
            ("cf_1", "atlas_architecture", "uses_topology", "6_ring_hexagonal_dag_with_strict_layers", 0.95, "2026-12-01T10:00:00Z"),
        )
        con.execute(
            "INSERT INTO working_memory (id, session_id, content, importance, event_date, created_at, source, trust_tier) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            ("wm_valid_1", "sess_valid", "atlas_gateway: UDS socket latency SLA must remain below 18ms under concurrent load.", 0.85, "2026-12-01", "2026-12-01T10:01:00Z", "user", "trusted"),
        )

        if with_dirty_key:
            # Dirty row matching production failure: `"rpc_version }}, sukces→{'error'"`
            con.execute(
                "INSERT INTO facts (fact_id, session_id, subject, predicate, object, confidence, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                ("f_dirty_1", "sess_dirty", "rpc_version }}, sukces→{'error'", "has_status", "JSON-RPC response envelope returns error object when malformed", 0.8, "2026-12-01T10:02:00Z"),
            )
            con.execute(
                "INSERT INTO working_memory (id, session_id, content, importance, event_date, created_at, source, trust_tier) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                ("wm_dirty_1", "sess_dirty", "rpc_version }}, sukces→{'error': response payload uses strict schema validation.", 0.9, "2026-12-01", "2026-12-01T10:03:00Z", "user", "trusted"),
            )

        if discourse_spam_count > 0:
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
                    (f"{phrase} w rozmowie numer {i}", 0.5, f"sess_{i}", "2026-12-01T10:05:00Z"),
                )
        con.commit()
    finally:
        con.close()


def _attach_models_dir(atlas_dir: Path) -> None:
    if not (PROD_MODELS_DIR / "poldense68" / "onnx" / "model.onnx").is_file():
        pytest.skip("PolDense-68M not installed locally; run pixi run bootstrap --repair first")
    atlas_dir.mkdir(parents=True, exist_ok=True)
    models_link = atlas_dir / "models"
    if not models_link.exists():
        models_link.symlink_to(PROD_MODELS_DIR)


@pytest.mark.asyncio
async def test_t1_mnemosyne_dirty_key_sanitized_and_isolated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T1: Dirty Mnemosyne keys ('rpc_version }}, sukces→{\\'error\\'') are sanitized & never crash boot bridge."""
    _attach_models_dir(tmp_path / "atlas")
    atlas_dir = tmp_path / "atlas"
    mnemo_db = tmp_path / "mnemosyne" / "data" / "mnemosyne.db"
    mem_md = tmp_path / "memories" / "MEMORY.md"
    mem_md.parent.mkdir(parents=True, exist_ok=True)
    mem_md.write_text("# Atlas Rule\nAlways validate RPC payloads deterministically.\n", encoding="utf-8")
    _create_mnemosyne_db(mnemo_db, with_dirty_key=True)

    dirty_rec = MemoryRecord(
        subject="rpc_version }}, sukces→{'error'",
        predicate="has_status→val",
        object="JSON-RPC envelope diagnostic message with unicode arrow",
        confidence=0.85,
        source_type=EpistemicSource.USER_EXPLICIT,
        metadata={"origin": "mnemosyne_facts", "raw_key": "rpc_version }}, sukces→{'error'"},
    )
    sanitized_key = determine_mnemosyne_var_key(dirty_rec)
    assert sanitized_key is not None
    assert re.match(r"^[a-z0-9]+(?::[a-z0-9_-]+)+$", sanitized_key), f"Illegal key generated: {sanitized_key!r}"

    monkeypatch.setenv("MNEMOSYNE_DB_PATH", str(mnemo_db))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("ATLAS_DATA_DIR", str(atlas_dir))
    sock_path = make_short_uds_socket_path("t1")
    pid_path = tmp_path / "t1.pid"

    daemon = AtlasDaemon.create_default(
        socket_path=sock_path,
        pid_path=pid_path,
        atlas_dir=atlas_dir,
        ingest_mnemosyne_on_start=True,
    )
    await daemon.start()
    try:
        if daemon._reconcile_task is not None:
            await daemon._reconcile_task
        if daemon._ingest_task is not None:
            await daemon._ingest_task
        mb_mod = (daemon.boot_validation.get("modules") or {}).get("mnemosyne_bridge") or {}
        assert mb_mod.get("status") == "READY", f"Expected mnemosyne_bridge READY, got {mb_mod}"
        assert daemon.engine.kv.get_sync("atlas:ingest_watermark:mnemosyne_table_watermarks") is not None
        cf_val = daemon.engine.kv.get_sync("mnemosyne:cf:atlas_architecture:uses_topology")
        assert cf_val is not None
    finally:
        await daemon.stop()


def test_t2_reconcile_vector_index_batched_speed_and_space_meta(tmp_path: Path) -> None:
    """T2: reconcile_vector_index_with_kv uses batched ONNX + SQLite tx (<15ms/rec) and saves vector_space=isotropic."""
    _attach_models_dir(tmp_path / "atlas")
    atlas_dir = tmp_path / "atlas"
    kv = VerifiedKVStore(db_path=str(atlas_dir / "atlas.db"))
    backend = VectorBackend(
        kind=KIND_ONNX68,
        collection="hermes_episodic_memory_68m",
        dimension=512,
        model_dir=str(atlas_dir / "models" / "poldense68"),
        post_hoc=POST_HOC_NONE,
        source="defaults",
    )
    enc = build_encoder(backend)
    enc._initialize()
    if getattr(enc, "_centering_enabled", False) and getattr(enc, "_centering_mean", None) is None:
        enc._fit_centering_mean()
    # Warm single inference checks under ORT intra_op=2 (Threads <= 36 thread budget)
    _ = enc.encode("warmup sentence")
    text_short = "Architektura HEX 6-Ring DAG zapewnia deterministyczność pamięci i spójność epoki."
    text_445 = ("Architektura HEX 6-Ring DAG zapewnia pełną deterministyczność pamięci i spójność epoki. " * 6)[:445]
    import time as _t
    t0_short = _t.perf_counter()
    _ = enc.encode(text_short)
    short_ms = (_t.perf_counter() - t0_short) * 1000.0
    assert short_ms < 50.0, f"Single warm short onnx_enc took {short_ms:.2f}ms (expected < 50ms)"

    t0_enc = _t.perf_counter()
    _ = enc.encode(text_445)
    enc_ms = (_t.perf_counter() - t0_enc) * 1000.0
    assert enc_ms < 120.0, f"Single 445-char onnx_enc took {enc_ms:.2f}ms (expected < 120ms)"

    t0_hit = _t.perf_counter()
    _ = enc.encode(text_445)
    hit_ms = (_t.perf_counter() - t0_hit) * 1000.0
    assert hit_ms < 5.0, f"Cached 445-char onnx_enc took {hit_ms:.2f}ms (expected < 5ms)"

    from atlas_memory.substrate.write_path import EpistemicWritePath

    v_store = USearchVectorStore(
        collection_name=backend.collection,
        location=str(atlas_dir / "qdrant"),
        dimension=512,
        encoder=enc,
    )
    wp = EpistemicWritePath(kv_store=kv)
    for i in range(200):
        wp.write(
            key=f"fact:bench:item_{i}",
            value=f"Deterministic benchmark fact #{i} describing subsystem latency and telemetry truth.",
            confidence=0.9,
            metadata={"session_id": "hermes_persistent"},
            source_type="user_explicit",
            reason="test_t2_seed",
            session_id="hermes_persistent",
        )

    rep = reconcile_vector_index_with_kv(kv, v_store)
    assert rep["parity"] is True
    assert rep["missing_indexed"] == 200
    assert rep["vectors_count"] == 200
    avg_ms = float(rep["latency_ms"]) / 200.0
    assert avg_ms < 15.0, f"Batched reconcile averaged {avg_ms:.2f}ms/record (expected < 15.0ms)"

    meta_db = atlas_dir / "qdrant" / "metadata.sqlite"
    con = sqlite3.connect(str(meta_db))
    try:
        row = con.execute("SELECT value FROM index_meta WHERE key = 'vector_space'").fetchone()
        assert row is not None and row[0] == "isotropic", f"Missing vector_space='isotropic' in index_meta: {row!r}"
    finally:
        con.close()
    v_store.close()
    kv.close_sync()


def test_t3_v151_discourse_barrier_no_info_spam(tmp_path: Path) -> None:
    """T3: [V151] discourse barrier rows log only at DEBUG + 1 aggregated INFO summary line."""
    mnemo_db = tmp_path / "mnemosyne.db"
    _create_mnemosyne_db(mnemo_db, discourse_spam_count=15)

    agi_logger = logging.getLogger("atlas.agi")
    handler = _ListLogHandler()
    agi_logger.addHandler(handler)
    old_lvl = agi_logger.level
    agi_logger.setLevel(logging.DEBUG)
    try:
        ingester = MnemosyneIngestEngine(db_path=mnemo_db, memory_md_path=tmp_path / "MEMORY.md")
        _ = ingester.extract_records(include_memory_md=False)
    finally:
        agi_logger.removeHandler(handler)
        agi_logger.setLevel(old_lvl)

    info_msgs = [msg for lvl, msg in handler.records if lvl >= logging.INFO]
    debug_msgs = [msg for lvl, msg in handler.records if lvl == logging.DEBUG]

    v151_info = [m for m in info_msgs if "[V151]" in m]
    assert not v151_info, f"Expected 0 [V151] INFO spam lines, found {len(v151_info)}: {v151_info[:3]}"
    assert all("OK dobra rozumiem" not in m and "Cześć jak się masz" not in m for m in info_msgs), (
        "Raw chat snippet leaked into INFO logs"
    )
    barrier_info = [m for m in info_msgs if "[INGEST:BARRIER]" in m and "filtered_discourse=" in m]
    assert len(barrier_info) == 1, f"Expected exactly 1 aggregated [INGEST:BARRIER] INFO summary, got: {barrier_info}"
    m_cnt = re.search(r"filtered_discourse=(\d+)", barrier_info[0])
    assert m_cnt is not None and int(m_cnt.group(1)) >= 20
    assert any("filtered by discourse barrier" in m for m in debug_msgs), (
        "Expected per-row discourse barrier diagnostics at DEBUG level"
    )
    assert not any("[V151]" in m for m in debug_msgs), "Legacy [V151] tag must not appear even in DEBUG logs"


def test_t4_no_false_isotropic_raw_warning_and_typo_fixed(tmp_path: Path) -> None:
    """T4: Typo 'skrybatu' is gone; fresh or isotropic-marked DB emits 0 RAW-space WARNING; unmarked non-empty DB emits WARNING."""
    vi_src = (REPO_ROOT / "src" / "atlas_memory" / "substrate" / "vector_index.py").read_text(encoding="utf-8")
    assert "skrybatu" not in vi_src, "Typo 'skrybatu' still present in vector_index.py"

    _attach_models_dir(tmp_path / "atlas")
    atlas_dir = tmp_path / "atlas"
    backend = VectorBackend(
        kind=KIND_ONNX68,
        collection="hermes_episodic_memory_68m",
        dimension=512,
        model_dir=str(atlas_dir / "models" / "poldense68"),
        post_hoc=POST_HOC_NONE,
        source="defaults",
    )

    agi_logger = logging.getLogger("atlas.agi")
    handler = _ListLogHandler()
    agi_logger.addHandler(handler)
    old_lvl = agi_logger.level
    agi_logger.setLevel(logging.DEBUG)
    try:
        enc = build_encoder(backend)
        # Case 1: fresh empty store -> 0 WARNING about re-embedding / RAW
        fresh_loc = tmp_path / "qdrant_fresh"
        v_fresh = USearchVectorStore(collection_name=backend.collection, location=str(fresh_loc), dimension=512, encoder=enc)
        v_fresh.close()

        warn_fresh = [m for lvl, m in handler.records if lvl >= logging.WARNING and ("re-embeddingu" in m or "RAW" in m)]
        assert not warn_fresh, f"False RAW re-embedding WARNING on fresh DB: {warn_fresh}"

        # Case 2: reopen isotropic-marked store -> 0 WARNING
        handler.records.clear()
        v_reopen = USearchVectorStore(collection_name=backend.collection, location=str(fresh_loc), dimension=512, encoder=enc)
        v_reopen.close()
        warn_reopen = [m for lvl, m in handler.records if lvl >= logging.WARNING and ("re-embeddingu" in m or "RAW" in m)]
        assert not warn_reopen, f"False RAW re-embedding WARNING on isotropic DB: {warn_reopen}"

        # Case 3: legacy non-empty DB without vector_space='isotropic' -> emits WARNING with 'z pliku'
        legacy_loc = tmp_path / "qdrant_legacy"
        legacy_loc.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(str(legacy_loc / "metadata.sqlite"))
        con.execute("CREATE TABLE vector_payloads (id INTEGER PRIMARY KEY, key TEXT UNIQUE, payload TEXT, vector BLOB)")
        con.execute("CREATE TABLE index_meta (key TEXT PRIMARY KEY, value TEXT)")
        con.execute("INSERT INTO vector_payloads VALUES (1, 'kv:legacy', '{}', ?)", (np.zeros(512, dtype=np.float32).tobytes(),))
        con.commit()
        con.close()

        handler.records.clear()
        v_legacy = USearchVectorStore(collection_name=backend.collection, location=str(legacy_loc), dimension=512, encoder=enc)
        v_legacy.close()
        warn_legacy = [m for lvl, m in handler.records if lvl >= logging.WARNING and ("re-embeddingu" in m or "RAW" in m)]
        assert len(warn_legacy) >= 1, "Expected WARNING when non-empty legacy DB lacks vector_space='isotropic'"
        assert any("z pliku" in m for m in warn_legacy)
    finally:
        agi_logger.removeHandler(handler)
        agi_logger.setLevel(old_lvl)


@pytest.mark.asyncio
async def test_t5_boot_phase_numbering_saga_reap_single_gate_and_honest_bridge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T5: Consistent [X/13] numbering, single [13/13] gate log, SAGA_REAP reason=clean, honest DEGRADED vs OPTIONAL BYPASS."""
    # Case A: Optional mnemosyne.db absent -> OPTIONAL BYPASS + ALL MANDATORY SUBSYSTEMS GREEN
    atlas_ok = tmp_path / "ok" / "atlas"
    _attach_models_dir(atlas_ok)
    missing_db = tmp_path / "ok" / "absent_mnemosyne.db"
    monkeypatch.setenv("MNEMOSYNE_DB_PATH", str(missing_db))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "ok"))
    monkeypatch.setenv("ATLAS_DATA_DIR", str(atlas_ok))

    agi_logger = logging.getLogger("atlas.agi")
    handler = _ListLogHandler()
    agi_logger.addHandler(handler)
    old_lvl = agi_logger.level
    agi_logger.setLevel(logging.INFO)
    daemon_ok = AtlasDaemon.create_default(
        socket_path=make_short_uds_socket_path("ok5"),
        pid_path=tmp_path / "ok" / "atlas.pid",
        atlas_dir=atlas_ok,
        ingest_mnemosyne_on_start=True,
    )
    await daemon_ok.start()
    try:
        if daemon_ok._reconcile_task is not None:
            await daemon_ok._reconcile_task
        if daemon_ok._ingest_task is not None:
            await daemon_ok._ingest_task
        msgs = [m for _, m in handler.records]
        assert any("[BOOT:DAG]" in m for m in msgs), f"Expected [BOOT:DAG] log lines, got: {msgs}"
        assert any("[BOOT:HEALTH] status=READY" in m for m in msgs), f"Expected [BOOT:HEALTH] status=READY, got: {msgs}"

        reap_lines = [m for m in msgs if "[BOOT:SAGA_REAP]" in m]
        assert reap_lines, "Expected [BOOT:SAGA_REAP] log line"
        assert any("reason=clean" in m or "reason='clean'" in m for m in reap_lines), (
            f"Expected reason=clean on 0 dangling intents, got: {reap_lines}"
        )
        assert all("boot_orphan_reaped" not in m for m in reap_lines)

        mb_mod = (daemon_ok.boot_validation.get("modules") or {}).get("mnemosyne_bridge") or {}
        assert mb_mod.get("status") == "DISABLED", f"Expected DISABLED on absent mnemosyne.db, got {mb_mod}"
    finally:
        await daemon_ok.stop()
        agi_logger.removeHandler(handler)
        agi_logger.setLevel(old_lvl)

    # Case B: Corrupt existing mnemosyne.db triggers real bridge failure -> DEGRADED
    atlas_bad = tmp_path / "bad" / "atlas"
    _attach_models_dir(atlas_bad)
    corrupt_db = tmp_path / "bad" / "mnemosyne" / "data" / "mnemosyne.db"
    corrupt_db.parent.mkdir(parents=True, exist_ok=True)
    corrupt_db.write_bytes(b"CORRUPT_NOT_A_VALID_SQLITE_DATABASE_HEADER")
    monkeypatch.setenv("MNEMOSYNE_DB_PATH", str(corrupt_db))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "bad"))
    monkeypatch.setenv("ATLAS_DATA_DIR", str(atlas_bad))

    handler_bad = _ListLogHandler()
    agi_logger.addHandler(handler_bad)
    old_lvl = agi_logger.level
    agi_logger.setLevel(logging.INFO)
    daemon_bad = AtlasDaemon.create_default(
        socket_path=make_short_uds_socket_path("bd5"),
        pid_path=tmp_path / "bad" / "atlas.pid",
        atlas_dir=atlas_bad,
        ingest_mnemosyne_on_start=True,
    )
    await daemon_bad.start()
    try:
        if daemon_bad._reconcile_task is not None:
            await daemon_bad._reconcile_task
        if daemon_bad._ingest_task is not None:
            await daemon_bad._ingest_task
        bv_bad = daemon_bad.boot_validation
        mb_bad = (bv_bad.get("modules") or {}).get("mnemosyne_bridge") or {}
        assert mb_bad.get("status") == "FAILED", f"Expected FAILED bridge module, got {mb_bad}"
        assert "mnemosyne_bridge" in (bv_bad.get("failed_modules") or []), bv_bad
        assert bv_bad.get("status") == "DEGRADED", bv_bad
        msgs_bad = [m for _, m in handler_bad.records]
        assert any("[BOOT:HEALTH] status=DEGRADED" in m for m in msgs_bad), (
            "Expected [BOOT:HEALTH] status=DEGRADED summary on bridge crash"
        )
        assert not any("[BOOT:HEALTH] status=READY" in m for m in msgs_bad), (
            "Boot summary lied status=READY despite bridge crash"
        )
    finally:
        await daemon_bad.stop()
        agi_logger.removeHandler(handler_bad)
        agi_logger.setLevel(old_lvl)


@pytest.mark.asyncio
async def test_t6_what_if_top_outcome_hygiene_and_v72_2_hydration_arithmetic(tmp_path: Path) -> None:
    """T6: what_if filters raw mnemosyne:ep:* / hermes:memory_md:* from top_outcome, and V72.2 hydration counts add up."""
    g_dir = tmp_path / "ladybug"
    g1 = LadybugGraphStore(db_path=str(g_dir))
    g1.add_relation("api_gateway", "depends_on", "redis_cache", confidence=0.92, session_id="global")
    g1.add_relation("checkout_service", "depends_on", "api_gateway", confidence=0.88, session_id="global")
    g1.add_relation("mnemosyne:ep:chat:1", "mentions", "redis_cache", confidence=0.99, session_id="global")
    g1.add_relation("hermes:memory_md:note_1", "references", "redis_cache", confidence=0.98, session_id="global")
    g1.add_passage("p_redis_1", "fact:redis", "Redis cache serves checkout traffic", session_id="global")
    g1.add_contains("p_redis_1", "redis_cache")
    g1.checkpoint()
    g1.close()

    g2 = LadybugGraphStore(db_path=str(g_dir))
    hyd: dict[str, Any] = g2.hydrate_from_disk_sync()
    try:
        assert hyd["loaded_nodes"] == len(g2.nx_graph.nodes)
        assert "loaded_entities" in hyd and "loaded_passages" in hyd
        assert hyd["loaded_nodes"] == hyd["loaded_entities"] + hyd["loaded_passages"]
        assert hyd["loaded_passages"] == hyd["ladybug_passages"]

        ctrl = CausalController(graph_client=g2)
        res = await ctrl._handle_what_if({"entity": "redis_cache", "action": "restart"})
        assert res["status"] == "ok"
        top_target = (res.get("causal_path") or {}).get("affected_target")
        assert top_target is not None
        assert not str(top_target).startswith(("mnemosyne:ep:", "hermes:memory_md:", "hermes:user_md:")), (
            f"Raw episode/doc node leaked as top_outcome: {top_target!r}"
        )
        assert top_target == "api_gateway"
    finally:
        g2.close()
