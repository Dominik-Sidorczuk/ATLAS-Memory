"""V309: True Black-Box UDS E2E Verification of All 18 Modules, Boot Gate & Full Mnemosyne Proof."""

from __future__ import annotations

import concurrent.futures
import json
import os
import shutil
import socket
import sqlite3
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from conftest import atlas_test_models_dir, make_short_uds_socket_path

from atlas_memory.runtime.hermes_plugin import AtlasMemoryProvider

# CANONICAL_SLOW (konsolidacja 2026-12-03): ciężki kontrakt e2e — poza domyślnym `pixi run test`.
pytestmark = pytest.mark.slow

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _uds_call(sock_path: Path, method: str, params: dict[str, Any]) -> dict[str, Any]:
    payload = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).encode("utf-8")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(25.0)
        s.connect(str(sock_path))
        s.sendall(struct.pack(">I", len(payload)) + payload)
        hdr = s.recv(4)
        n = struct.unpack(">I", hdr)[0]
        buf = b""
        while len(buf) < n:
            chunk = s.recv(n - len(buf))
            if not chunk:
                break
            buf += chunk
        return json.loads(buf.decode("utf-8"))


def _wait_daemon(sock_path: Path, timeout_s: float = 25.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if sock_path.exists():
            try:
                res = _uds_call(sock_path, "ping", {})
                if (res.get("result") or {}).get("status") == "ok":
                    return
            except (OSError, ValueError, KeyError, json.JSONDecodeError):
                pass
        time.sleep(0.2)
    raise TimeoutError(f"Isolated AtlasDaemon not ready at {sock_path}")


def _spawn_daemon(sock_path: Path, pid_path: Path, env: dict[str, str], log_path: Path) -> subprocess.Popen[bytes]:
    runner = (
        "import asyncio\n"
        "from atlas_memory.runtime.daemon import AtlasDaemon\n"
        "async def _run():\n"
        f"    d = AtlasDaemon.create_default(socket_path={str(sock_path)!r}, pid_path={str(pid_path)!r})\n"
        "    await d.start()\n"
        "    await asyncio.Event().wait()\n"
        "asyncio.run(_run())\n"
    )
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "ab") as out_stream:
        return subprocess.Popen(
            [sys.executable, "-c", runner],
            cwd=str(_REPO_ROOT),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=out_stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
        )


def _stop_daemon(proc: subprocess.Popen[bytes] | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=3.0)


def _read_metrics(metrics_path: Path) -> list[dict[str, Any]]:
    from tests.conftest import read_arrow_telemetry_rows
    return read_arrow_telemetry_rows(metrics_path)


def _row_fields(row: dict[str, Any]) -> dict[str, Any]:
    return row["fields"] if isinstance(row.get("fields"), dict) else row


def _seed_5_table_mnemosyne_db(mnem_db: Path) -> None:
    with sqlite3.connect(str(mnem_db)) as m_conn:
        m_conn.execute(
            "CREATE TABLE memoria_facts ("
            "id INTEGER PRIMARY KEY, key TEXT, value TEXT, context_snippet TEXT, "
            "fact_type TEXT, session_id TEXT, importance REAL DEFAULT 1.0, timestamp REAL DEFAULT 1700000000.0)"
        )
        m_conn.execute(
            "CREATE TABLE gists ("
            "id TEXT PRIMARY KEY, text TEXT, timestamp REAL DEFAULT 1700000000.0, "
            "time_scope TEXT DEFAULT 'session', created_at TEXT DEFAULT '2026-11-18')"
        )
        m_conn.execute(
            "CREATE TABLE working_memory ("
            "id INTEGER PRIMARY KEY, content TEXT, session_id TEXT, importance REAL DEFAULT 0.85, "
            "timestamp REAL DEFAULT 1700000000.0, superseded_by TEXT DEFAULT NULL, "
            "created_at TEXT DEFAULT '2026-11-18', source TEXT DEFAULT 'user', trust_tier TEXT DEFAULT 'verified', event_date TEXT DEFAULT '2026-11-18')"
        )
        m_conn.execute(
            "CREATE TABLE facts ("
            "fact_id TEXT PRIMARY KEY, session_id TEXT, subject TEXT, predicate TEXT, "
            "object TEXT, confidence REAL DEFAULT 0.92, created_at TEXT DEFAULT '2026-11-18')"
        )
        m_conn.execute(
            "CREATE TABLE consolidated_facts ("
            "id INTEGER PRIMARY KEY, subject TEXT, predicate TEXT, object TEXT, "
            "confidence REAL DEFAULT 0.94, updated_at REAL DEFAULT 1700000000.0, superseded_by TEXT DEFAULT NULL)"
        )

        # Valid rows across all 5 tables + 2 contaminated/junk rows
        m_conn.execute(
            "INSERT INTO memoria_facts (id, key, value, context_snippet, fact_type, session_id, importance, timestamp) VALUES "
            "(1, 'atlas:federation:quorum', 'Federated Mnemosyne quorum uses deterministic FTS5 index.', "
            "'ATLAS federated Mnemosyne quorum uses deterministic FTS5 index.', 'technical', 'v309_s1', 0.95, 1700000000.0),"
            "(2, 'cachyos_version', '192.168.10', 'cachyos_version = 192.168.10 contaminated IP address as version', 'technical', 'v309_s1', 0.95, 1700000001.0)"
        )
        m_conn.execute(
            "INSERT INTO gists (id, text, timestamp, time_scope, created_at) VALUES "
            "('gist_v309_1', 'Podsumowanie sesji: architektura pamięci hybrydowej łączy graf przyczynowy LadybugDB z wektorami USearch.', 1700000000.0, 'session', '2026-11-18'),"
            "('gist_v309_junk', '[TOOL_CALL] remember(key=\"loop\", value=\"ouroboros echo noise\")', 1700000001.0, 'session', '2026-11-18')"
        )
        m_conn.execute(
            "INSERT INTO working_memory (id, content, session_id, importance, timestamp) VALUES "
            "(1, 'Ustalenie robocze: kompilator procedur L3 wypieka deterministyczne umiejętności z trajektorii narzędzi.', 'v309_s1', 0.90, 1700000000.0)"
        )
        m_conn.execute(
            "INSERT INTO facts (fact_id, session_id, subject, predicate, object, confidence, created_at) VALUES "
            "('f_v309_1', 'v309_s1', 'HippoRAG2_Engine', 'uses_traversal', 'Personalized PageRank on Dual-Node Passage Graph', 0.93, '2026-11-18')"
        )
        m_conn.execute(
            "INSERT INTO consolidated_facts (id, subject, predicate, object, confidence, updated_at) VALUES "
            "(1, 'Stiefel_Manifold', 'projects_dimensions', 'Orthonormal 512 to 64 to 32 manifold projection', 0.96, 1700000000.0),"
            "(2, 'cachyos_version', 'version_is', '192.168.10', 0.95, 1700000001.0)"
        )
        m_conn.commit()


def test_v308_all_18_modules_blackbox_uds_flow(tmp_path: Path) -> None:
    """100% black-box UDS E2E verification of all 18 mandatory ATLAS modules + Boot Gate + Full Mnemosyne."""
    iso_home = tmp_path / "home"
    iso_hermes = iso_home / ".hermes"
    iso_atlas = iso_hermes / "atlas"
    iso_mnem_dir = iso_hermes / "mnemosyne" / "data"
    for d in (iso_home, iso_hermes, iso_atlas, iso_mnem_dir):
        d.mkdir(parents=True, exist_ok=True)

    real_models = atlas_test_models_dir()
    if real_models.exists():
        (iso_atlas / "models").symlink_to(real_models)

    mnem_db = iso_mnem_dir / "mnemosyne.db"
    _seed_5_table_mnemosyne_db(mnem_db)

    sock_path = make_short_uds_socket_path("atlas-v309")
    pid_path = tmp_path / "test.pid"
    atlas_db = iso_atlas / "atlas.db"
    metrics_path = iso_atlas / "metrics.jsonl"
    daemon_log = iso_atlas / "daemon.log"

    env = os.environ.copy()
    for _leaky in ("ATLAS_DIR", "ATLAS_DB_PATH", "ATLAS_AUDIT_DIR", "ATLAS_AUDIT_PATH", "ATLAS_METRICS_DIR", "ATLAS_LOCK_PATH"):
        env.pop(_leaky, None)
    env.update({
        "HOME": str(iso_home),
        "HERMES_HOME": str(iso_hermes),
        "ATLAS_SOCKET_PATH": str(sock_path),
        "ATLAS_PID_PATH": str(pid_path),
        "ATLAS_REQUIRE_DISK": "1",
        "ATLAS_HIPPORAG": "1",
        "ATLAS_STRICT_BOOT": "1",
        "MNEMOSYNE_DB_PATH": str(mnem_db),
        "ATLAS_METRICS_PATH": str(metrics_path),
    })

    proc1 = None
    proc2 = None
    modules_report: list[tuple[int, str, str, str]] = []
    try:
        proc1 = _spawn_daemon(sock_path, pid_path, env, daemon_log)
        _wait_daemon(sock_path)

        # Verify declarative BootDAG & algebraic SystemHealth convergence (post-listen workers may start in RECONCILING)
        bv_boot: dict[str, Any] = {}
        for _ in range(150):
            st_boot = (_uds_call(sock_path, "get_stats", {}) or {}).get("result") or {}
            bv_boot = st_boot.get("boot_validation") or {}
            if bv_boot.get("status") == "READY":
                break
            time.sleep(0.1)
        assert bv_boot.get("status") == "READY", f"Boot validation not READY: {bv_boot}"
        assert int(bv_boot.get("mandatory_total", 0)) > 0, bv_boot
        assert int(bv_boot.get("mandatory_ready", 0)) == int(bv_boot.get("mandatory_total", 0)), bv_boot
        assert bv_boot.get("failed_modules") == [], bv_boot
        mn_tables = (bv_boot.get("mnemosyne") or {}).get("tables") or {}
        assert len(mn_tables) == 5, f"Expected all 5 Mnemosyne tables in boot_validation, got {mn_tables}"

        provider = AtlasMemoryProvider(socket_path=str(sock_path))
        provider.initialize(session_id="v309_s1")

        # ------------------------------------------------------------------
        # PHASE 1: Write + ConflictArbiter + Hygiene & Ouroboros Guard
        # ------------------------------------------------------------------
        r_pl = _uds_call(sock_path, "remember", {
            "key": "fact:v309:fleksja",
            "value": "Pamięć epizodyczna ATLAS komunikuje się wyłącznie przez gniazdo Unix Domain Socket.",
            "session_id": "v309_s1",
            "confidence": 0.95,
        })
        assert (r_pl.get("result") or {}).get("persisted") is True, r_pl

        r_old = _uds_call(sock_path, "remember", {
            "key": "fact:v309:transport_old",
            "value": "atlas_transport port = 8080",
            "session_id": "v309_s1",
            "confidence": 0.60,
            "metadata": {"is_state_variable": True, "subject": "atlas_transport", "predicate": "port"},
        })
        assert (r_old.get("result") or {}).get("persisted") is True, r_old

        r_new = _uds_call(sock_path, "remember", {
            "key": "fact:v309:transport_new",
            "value": "atlas_transport port = unix_socket_atlas_sock",
            "session_id": "v309_s1",
            "confidence": 0.96,
            "metadata": {"is_state_variable": True, "subject": "atlas_transport", "predicate": "port"},
        })
        assert (r_new.get("result") or {}).get("persisted") is True, r_new

        for bad_k, bad_v in (
            ("fact:v309:junk_ver", "cachyos_version = 192.168.10"),
            ("fact:v309:junk_tool", "[TOOL_CALL] remember(key='loop', value='echo')"),
        ):
            rj = _uds_call(sock_path, "remember", {
                "key": bad_k,
                "value": bad_v,
                "session_id": "v309_s1",
                "confidence": 0.9,
            })
            assert (rj.get("result") or {}).get("status") == "rejected" and not (rj.get("result") or {}).get("persisted"), f"Junk should be rejected: {rj}"

        with sqlite3.connect(f"file:{atlas_db}?mode=ro", uri=True) as conn:
            old_st = conn.execute(
                "SELECT epistemic_status FROM state_variables WHERE key = 'fact:v309:transport_old:port'"
            ).fetchone()
            new_st = conn.execute(
                "SELECT epistemic_status FROM state_variables WHERE key = 'fact:v309:transport_new:port'"
            ).fetchone()
            junk_cnt = conn.execute(
                "SELECT COUNT(*) FROM state_variables WHERE key IN ('fact:v309:junk_ver', 'fact:v309:junk_tool')"
            ).fetchone()[0]
        assert old_st is not None and old_st[0] == "superseded", f"ConflictArbiter failed: {old_st}"
        assert new_st is not None and new_st[0] == "active", f"New fact not active: {new_st}"
        assert junk_cnt == 0, f"Junk persisted in atlas.db: {junk_cnt}"
        modules_report.append((3, "TextNorm / Hygiene & Ouroboros Guard", "PASS", f"junk_in_db={junk_cnt}"))

        # ------------------------------------------------------------------
        # PHASE 2: Full 5-Table Mnemosyne Ingest + FTS5 Live Federation + Lock
        # ------------------------------------------------------------------
        sync_res = _uds_call(sock_path, "sync_mnemosyne", {"force": True})
        assert (sync_res.get("result") or {}).get("status") == "ok", sync_res

        with sqlite3.connect(f"file:{atlas_db}?mode=ro", uri=True) as conn:
            mnemo_junk_cnt = conn.execute(
                "SELECT COUNT(*) FROM state_variables WHERE value LIKE '%192.168.10%' OR value LIKE '%[TOOL_CALL]%' OR value LIKE '%ouroboros echo%'"
            ).fetchone()[0]
            sv_count_before_lock = conn.execute("SELECT COUNT(*) FROM state_variables").fetchone()[0]
        assert mnemo_junk_cnt == 0, f"Mnemosyne junk leaked into atlas.db: {mnemo_junk_cnt}"

        # Parallel / rapid sync_mnemosyne serialization & debounce test
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(_uds_call, sock_path, "sync_mnemosyne", {"force": False})
            f2 = pool.submit(_uds_call, sock_path, "sync_mnemosyne", {"force": False})
            r_m1 = (f1.result().get("result") or {})
            r_m2 = (f2.result().get("result") or {})
        assert r_m1.get("skipped") is True or r_m2.get("skipped") is True, f"Debounce/lock did not skip redundant sync: {r_m1} / {r_m2}"
        with sqlite3.connect(f"file:{atlas_db}?mode=ro", uri=True) as conn:
            sv_count_after_lock = conn.execute("SELECT COUNT(*) FROM state_variables").fetchone()[0]
        assert sv_count_after_lock == sv_count_before_lock, f"Duplicate rows created during parallel sync_mnemosyne: {sv_count_before_lock} -> {sv_count_after_lock}"

        # Zero-Copy Live FTS5 Federation: insert a new row directly into mnemosyne.db WITHOUT calling sync_mnemosyne
        with sqlite3.connect(str(mnem_db)) as m_conn:
            m_conn.execute(
                "INSERT INTO memoria_facts (id, key, value, context_snippet, fact_type, session_id, importance, timestamp) "
                "VALUES (99, 'atlas:federation:live_fts5', 'Dynamiczna federacja FTS5 odczytuje nowe wiersze z mnemosyne.db bez pełnego ingestu.', "
                "'Dynamiczna federacja FTS5 odczytuje nowe wiersze w locie.', 'technical', 'v309_s1', 0.96, 1700000099.0)"
            )
            m_conn.commit()

        pf_fed = _uds_call(sock_path, "prefetch", {
            "query": "Dynamiczna federacja FTS5 odczytuje nowe wiersze z mnemosyne",
            "session_id": "v309_s1",
            "force": False,
        })
        fed_res = pf_fed.get("result") or {}
        fed_ctx = str(fed_res.get("context_block") or "")
        assert fed_res.get("skipped") is False, f"Live federated FTS5 query skipped: {pf_fed}"
        assert "Dynamiczna federacja FTS5" in fed_ctx, f"Live un-synced Mnemosyne row missing in FTS5 prefetch: {fed_ctx[:300]}"
        modules_report.append((
            8,
            "MnemosyneIngest + FederatedSearcher",
            "PASS",
            f"tables={len(mn_tables)}, hygiene=0_junk, federated_fts5=ok, lock_no_dup=ok",
        ))

        # Polish inflectional query (force=False)
        pf_pl = _uds_call(sock_path, "prefetch", {
            "query": "Jakimi gniazdami komunikuje się pamięć epizodyczna ATLAS?",
            "session_id": "v309_s1",
            "force": False,
        })
        pl_res = pf_pl.get("result") or {}
        pl_ctx = str(pl_res.get("context_block") or "")
        assert pl_res.get("skipped") is False, f"PL inflected query skipped: {pf_pl}"
        assert "Unix Domain Socket" in pl_ctx, f"PL inflected query missed target fact: {pl_ctx[:300]}"
        modules_report.append((4, "PolishNormalizer & Linguistics", "PASS", f"matched_pl=True, ctx_chars={len(pl_ctx)}"))

        # Verify superseded key is absent from winners
        pf_port = _uds_call(sock_path, "prefetch", {
            "query": "atlas_transport port",
            "session_id": "v309_s1",
            "force": False,
        })
        port_winners = [str(r.get("key") or "") for r in ((pf_port.get("result") or {}).get("records") or [])]
        assert "fact:v309:transport_old:port" not in port_winners, f"Superseded key leaked into winners: {port_winners}"
        assert "fact:v309:transport_new:port" in port_winners, f"Active superseding key missing: {port_winners}"
        modules_report.append((2, "ConflictArbiter (JTMS / Supersede)", "PASS", "old=superseded, excluded from winners"))

        # Phatic query MUST be skipped by Epistemic Gate when force=False
        pf_skip = _uds_call(sock_path, "prefetch", {
            "query": "Kontynuj działanie",
            "session_id": "v309_s1",
            "force": False,
        })
        assert (pf_skip.get("result") or {}).get("skipped") is True, f"Phatic query was NOT skipped: {pf_skip}"

        # ------------------------------------------------------------------
        # PHASE 3: Trajectory Ingest + Sync Turn + Synonymous Prefetch (force=False)
        # ------------------------------------------------------------------
        seq = [
            {"tool_name": "read_file", "action": "inspect_cfg", "outcome": "ok", "latency_ms": 1.0},
            {"tool_name": "edit_file", "action": "patch_cfg", "outcome": "ok", "latency_ms": 2.0},
            {"tool_name": "run_command", "action": "verify_cfg", "outcome": "ok", "latency_ms": 3.0},
        ]
        for idx in range(14):
            step_batch = [{**s, "parameters": {"iter": idx}} for s in seq]
            ti = _uds_call(sock_path, "trajectory/ingest", {"session_id": "v309_bake_0", "steps": step_batch})
            assert (ti.get("result") or {}).get("ingested", 0) >= 3, ti

        provider.sync_turn("Jak komunikuje się pamięć epizodyczna?", "Przez Unix Domain Socket.", session_id="v309_s1")
        provider.shutdown()
        st_sync = _uds_call(sock_path, "sync_turn", {
            "user_msg": "Jak komunikuje się pamięć epizodyczna?",
            "assistant_msg": "Przez Unix Domain Socket.",
            "session_id": "v309_s1",
        })
        assert (st_sync.get("result") or {}).get("status") == "ok", st_sync

        pf_syn = _uds_call(sock_path, "prefetch", {
            "query": "interprocess local socket transport for episodic memory",
            "session_id": "v309_s1",
            "force": False,
        })
        syn_res = pf_syn.get("result") or {}
        syn_ctx = str(syn_res.get("context_block") or "")
        assert syn_res.get("skipped") is False, f"Synonymous query skipped: {pf_syn}"
        assert "Unix Domain Socket" in syn_ctx, f"Target fact missing in syn prefetch: {syn_ctx[:300]}"

        _uds_call(sock_path, "telemetry_report", {})
        metrics_rows = _read_metrics(metrics_path)
        recall_rows = [r for r in metrics_rows if r.get("event") in ("recall", "prefetch") and r.get("outcome") == "admitted"]
        assert recall_rows, f"No admitted recall rows in {metrics_path}"
        last_rec_row = recall_rows[-1]
        rec_fields = _row_fields(last_rec_row)
        rec_state = last_rec_row.get("state") or {}

        a_dense = float(rec_fields.get("attrib_dense", 0.0) or 0.0)
        a_ppr = float(rec_fields.get("attrib_ppr", 0.0) or 0.0)
        a_jepa = float(rec_fields.get("attrib_jepa", 0.0) or 0.0)
        a_ttt = float(rec_fields.get("attrib_ttt", 0.0) or 0.0)
        ch_hot = int(rec_fields.get("ch_hot", 0) or 0)
        tokens_used = int(rec_fields.get("tokens_used", 0) or 0)
        hop_e = float(rec_state.get("hopfield_energy", rec_fields.get("hopfield_energy", 0.0)) or 0.0)
        stiefel_err = float(rec_state.get("stiefel_ortho_err", rec_fields.get("stiefel_ortho_err", 0.0)) or 0.0)

        st_mid = (_uds_call(sock_path, "get_stats", {}) or {}).get("result") or {}
        assert st_mid.get("encoder_backend") == "onnx_real", st_mid
        assert int(st_mid.get("graph_drift", -1)) == 0, st_mid
        assert a_dense > 0.30, f"attrib_dense <= 0.30: {a_dense}"
        assert a_ppr > 0.0, f"attrib_ppr <= 0.0: {a_ppr}"
        assert a_jepa > 0.0, f"attrib_jepa <= 0.0: {a_jepa}"
        assert a_ttt > 0.0, f"attrib_ttt <= 0.0: {a_ttt}"
        assert ch_hot > 0, f"HotBuffer channel inactive (ch_hot={ch_hot})"
        assert hop_e > 0.0, f"hopfield_energy <= 0.0: {hop_e}"
        assert 0.0 < stiefel_err < 1e-12, f"stiefel_ortho_err out of range: {stiefel_err}"
        assert tokens_used > 0, f"Knapsack tokens_used <= 0: {tokens_used}"
        assert "cpof_count" in rec_state and "cpof_severity" in rec_state, rec_state

        fe_before = float(st_mid.get("free_energy_F", 0.0) or 0.0)
        assert fe_before > 0.01, f"free_energy_F collapsed ({fe_before} <= 0.01)"

        modules_report.append((6, "LadybugGraphStore + HippoRAG 2 PPR", "PASS", f"drift=0, attrib_ppr={a_ppr:.3f}"))
        modules_report.append((7, "HotBuffer (L1 RAM)", "PASS", f"ch_hot={ch_hot}"))
        modules_report.append((12, "DBSF + C++23 SoA -> Knapsack -> Render", "PASS", f"tokens_used={tokens_used}"))

        # ------------------------------------------------------------------
        # PHASE 4: System-2 CPoF + LatentMCTSPlanner + Pure Read Invariant
        # ------------------------------------------------------------------
        wif = _uds_call(sock_path, "what_if", {"entity": "fact:v309:fleksja", "action": "restart_daemon", "depth": 2})
        assert "result" in wif, wif
        st_after_wif = (_uds_call(sock_path, "get_stats", {}) or {}).get("result") or {}
        fe_after = float(st_after_wif.get("free_energy_F", 0.0) or 0.0)
        assert fe_after == fe_before, f"what_if/get_stats mutated free_energy_F: {fe_before} -> {fe_after}"
        _uds_call(sock_path, "telemetry_report", {})
        m_rows_4 = _read_metrics(metrics_path)
        mcts_rows = [
            _row_fields(r)
            for r in m_rows_4
            if float(_row_fields(r).get("expected_free_energy_G", 0.0) or 0.0) != 0.0
            and float(_row_fields(r).get("mcts_latency_us", 0.0) or 0.0) > 0.0
        ]
        assert mcts_rows, f"No MCTS telemetry in metrics.jsonl after what_if: {m_rows_4[-5:]}"
        modules_report.append((13, "Epistemic Gate + Calibration + Telemetry", "PASS", f"ADMITTED+SKIPPED, F={fe_after:.4f} (>0.01)"))
        modules_report.append((14, "System-2 CPoF + LatentMCTSPlanner", "PASS", f"G={mcts_rows[-1]['expected_free_energy_G']}, lat_us={mcts_rows[-1]['mcts_latency_us']}"))

        # ------------------------------------------------------------------
        # PHASE 5: L3 Sleep via UDS session/end + .zst + Parquet + Restart
        # ------------------------------------------------------------------
        coh_before = float((rec_state.get("hierarchy_coherence_l1_l2")) or 0.0)
        se_res = _uds_call(sock_path, "session/end", {
            "session_id": "v309_s1",
            "turn_count": 3,
            "trigger_sleep": True,
            "min_frequency": 2,
        })
        assert (se_res.get("result") or {}).get("status") == "ok", se_res

        st_pre_restart = (_uds_call(sock_path, "get_stats", {}) or {}).get("result") or {}
        ttt_step_1 = int((st_pre_restart.get("layer_0_dynamic_ttt") or {}).get("ttt_steps", 0) or 0)
        sops_1 = int((st_pre_restart.get("layer_3_procedural_sleep") or {}).get("sops_count", 0) or 0)
        assert ttt_step_1 > 0, f"L0-TTT did not adapt through UDS (ttt_step_1={ttt_step_1})"
        assert int(st_pre_restart.get("graph_drift", -1)) == 0, st_pre_restart
        assert sops_1 >= 1, f"Daemon session/end baked 0 SOPs: {st_pre_restart}"

        _uds_call(sock_path, "telemetry_report", {})
        m_rows_5 = _read_metrics(metrics_path)
        sleep_rows = [
            r for r in m_rows_5
            if r.get("event") in ("sleep", "sleep_consolidation")
            or int(_row_fields(r).get("notears_edges_discovered", 0) or 0) > 0
        ]
        assert sleep_rows, f"No NOTEARS sleep telemetry in metrics.jsonl: {m_rows_5[-5:]}"
        last_sleep_row = sleep_rows[-1]
        last_sleep = _row_fields(last_sleep_row)
        coh_after = float(((last_sleep_row.get("state") or {}).get("hierarchy_coherence_l1_l2")) or last_sleep.get("hierarchy_coherence_l1_l2") or 0.0)
        assert int(last_sleep.get("notears_edges_discovered", 0)) > 0, last_sleep
        assert float(last_sleep.get("notears_acyclicity_h", 1.0)) < 1e-4, last_sleep
        assert coh_after >= coh_before, f"L2->L1 coherence regressed: {coh_before} -> {coh_after}"

        traj_parquet = iso_atlas / "trajectories.parquet"
        zst_stiefel = iso_atlas / "stiefel_projector.zst"
        zst_ttt = iso_atlas / "l0_ttt_state.zst"
        zst_jepa = iso_atlas / "l1_jepa_hopfield.zst"
        assert traj_parquet.exists() and traj_parquet.stat().st_size > 0, f"Missing/empty {traj_parquet}"
        for zf in (zst_stiefel, zst_ttt, zst_jepa):
            assert zf.exists() and zf.stat().st_size > 0, f"Missing/empty checkpoint {zf}"

        modules_report.append((9, "StiefelManifoldProjector (512->64->32)", "PASS", f"ortho_err={stiefel_err:.2e}, zst={zst_stiefel.stat().st_size}B"))
        modules_report.append((11, "L1-JEPA + Modern Hopfield (32-D)", "PASS", f"jepa={a_jepa:.3f}, hop={hop_e:.3f}, zst={zst_jepa.stat().st_size}B"))
        modules_report.append((15, "TrajectoryBuffer (Apache Parquet)", "PASS", f"trajectories.parquet={traj_parquet.stat().st_size}B"))
        modules_report.append((16, "L3 Sleep + NOTEARS + L2->L1 Anchoring", "PASS", f"edges={last_sleep['notears_edges_discovered']}, h={last_sleep['notears_acyclicity_h']:.2e}, coh={coh_before:.3f}->{coh_after:.3f}"))

        _stop_daemon(proc1)
        proc1 = None

        proc2 = _spawn_daemon(sock_path, pid_path, env, daemon_log)
        _wait_daemon(sock_path)
        st_post: dict[str, Any] = {}
        bv_post: dict[str, Any] = {}
        for _ in range(150):
            st_post = (_uds_call(sock_path, "get_stats", {}) or {}).get("result") or {}
            bv_post = st_post.get("boot_validation") or {}
            if bv_post.get("status") == "READY":
                break
            time.sleep(0.1)
        assert bv_post.get("status") == "READY", f"Post-restart boot_validation not READY: {bv_post}"
        assert int(bv_post.get("mandatory_total", 0)) > 0, bv_post
        assert int(bv_post.get("mandatory_ready", 0)) == int(bv_post.get("mandatory_total", 0)), bv_post
        assert bv_post.get("failed_modules") == [], bv_post

        ttt_step_2 = int((st_post.get("layer_0_dynamic_ttt") or {}).get("ttt_steps", 0) or 0)
        sops_2 = int((st_post.get("layer_3_procedural_sleep") or {}).get("sops_count", 0) or 0)
        kv_act = int(st_post.get("kv_active", 0) or 0)
        vec_meta = (st_post.get("layer_2_semantic_stores") or {}).get("vector_store") or {}
        pts_cnt = int(vec_meta.get("points_count", 0) or 0)
        aud = (_uds_call(sock_path, "verify_audit_log", {"deep": True}) or {}).get("result") or {}

        assert ttt_step_2 == ttt_step_1, f"L0-TTT step mismatch across restart: {ttt_step_1} != {ttt_step_2}"
        assert sops_2 >= 1, f"SOPs lost across restart: {sops_2}"
        assert kv_act == pts_cnt and kv_act > 0, f"kv_active={kv_act} != points_count={pts_cnt}"
        assert aud.get("valid") is True and int(aud.get("broken_seq", -1)) == 0, f"verify_audit_log failed: {aud}"

        log_txt = daemon_log.read_text(encoding="utf-8", errors="ignore")
        assert "[BOOT:DAG]" in log_txt and "[BOOT:HEALTH] status=READY" in log_txt
        assert "PPR:DEGRADE" not in log_txt, "PPR:DEGRADE found in daemon.log"
        assert "[ERROR]" not in log_txt, "ERROR entries found in daemon.log"
        assert "Event loop is closed" not in log_txt, "Event loop is closed found in daemon.log"

        modules_report.append((1, "VerifiedKVStore (atlas.db + audit.db)", "PASS", f"kv_active={kv_act}, broken_seq=0"))
        modules_report.append((5, "OnnxDenseEncoder + USearch (512-D)", "PASS", f"onnx_real, kv==pts={pts_cnt}, dense={a_dense:.3f}"))
        modules_report.append((10, "L0-TTT (TTTLayer 64-D)", "PASS", f"ttt={ttt_step_1}->{ttt_step_2} (>0), zst={zst_ttt.stat().st_size}B"))
        modules_report.append((17, "L3 Procedural (SleepBaker)", "PASS", f"sops={sops_1}->{sops_2}"))
        modules_report.append((18, "UDS Transport + 13-Phase Boot + Shadow", "PASS", "boot_validation=GREEN (18/18), 0 ERROR"))
    finally:
        _stop_daemon(proc1)
        _stop_daemon(proc2)
        sock_path.unlink(missing_ok=True)

    modules_report.sort(key=lambda x: x[0])
    print("\n=== V309 18/18 BLACK-BOX UDS MODULE & BOOT GATE VERIFICATION ===")
    for idx, name, status, detail in modules_report:
        print(f"{idx:02d}. {name:42s} | {status:4s} | {detail}")
    assert len(modules_report) == 18, f"Expected 18 module rows, got {len(modules_report)}"


def test_v309_boot_validation_mutation_red_to_green(tmp_path: Path) -> None:
    """Mutation test: removing/corrupting mnemosyne.db or ONNX models flips boot_validation from GREEN to DEGRADED."""
    iso_home = tmp_path / "mut_home"
    iso_hermes = iso_home / ".hermes"
    iso_atlas = iso_hermes / "atlas"
    iso_mnem_dir = iso_hermes / "mnemosyne" / "data"
    for d in (iso_home, iso_hermes, iso_atlas, iso_mnem_dir):
        d.mkdir(parents=True, exist_ok=True)

    mnem_db = iso_mnem_dir / "mnemosyne.db"
    sock_path = make_short_uds_socket_path("atlas-v309m")
    pid_path = tmp_path / "mut.pid"
    daemon_log = iso_atlas / "daemon.log"

    env = os.environ.copy()
    for _leaky in ("ATLAS_DIR", "ATLAS_DB_PATH", "ATLAS_AUDIT_DIR", "ATLAS_AUDIT_PATH", "ATLAS_METRICS_DIR", "ATLAS_LOCK_PATH"):
        env.pop(_leaky, None)
    env.update({
        "HOME": str(iso_home),
        "HERMES_HOME": str(iso_hermes),
        "ATLAS_SOCKET_PATH": str(sock_path),
        "ATLAS_PID_PATH": str(pid_path),
        "ATLAS_REQUIRE_DISK": "1",
        "ATLAS_HIPPORAG": "1",
        "MNEMOSYNE_DB_PATH": str(mnem_db),
        "ATLAS_METRICS_PATH": str(iso_atlas / "metrics.jsonl"),
    })

    # Mutation 1 (RED): mnemosyne.db missing AND ONNX models missing -> explicit degraded boot reports both flagged
    env_mut1 = dict(env)
    env_mut1["ATLAS_ALLOW_DEGRADED"] = "1"
    proc = _spawn_daemon(sock_path, pid_path, env_mut1, daemon_log)
    try:
        _wait_daemon(sock_path)
        bv_red = ((_uds_call(sock_path, "get_stats", {}) or {}).get("result") or {}).get("boot_validation") or {}
        print(f"\n[MUTATION RED] status={bv_red.get('status')} ready={bv_red.get('mandatory_ready')}/{bv_red.get('mandatory_total')} failed={bv_red.get('failed_modules')}")
        assert bv_red.get("status") == "DEGRADED", bv_red
        assert "vector_engine" in (bv_red.get("degraded_modules") or []), bv_red
        assert "vector_engine" not in (bv_red.get("failed_modules") or []), bv_red
        assert ((bv_red.get("modules") or {}).get("mnemosyne_bridge") or {}).get("status") == "DISABLED", bv_red
    finally:
        _stop_daemon(proc)

    # Restore ONNX models and seed 5-table mnemosyne.db -> READY
    real_models = atlas_test_models_dir()
    if (iso_atlas / "models").exists():
        shutil.rmtree(iso_atlas / "models")
    if real_models.exists():
        (iso_atlas / "models").symlink_to(real_models)
    _seed_5_table_mnemosyne_db(mnem_db)

    proc_green = _spawn_daemon(sock_path, pid_path, env, daemon_log)
    try:
        _wait_daemon(sock_path)
        bv_green: dict[str, Any] = {}
        for _ in range(150):
            bv_green = ((_uds_call(sock_path, "get_stats", {}) or {}).get("result") or {}).get("boot_validation") or {}
            if bv_green.get("status") == "READY":
                break
            time.sleep(0.1)
        print(f"[MUTATION READY] status={bv_green.get('status')} ready={bv_green.get('mandatory_ready')}/{bv_green.get('mandatory_total')} failed={bv_green.get('failed_modules')}")
        assert bv_green.get("status") == "READY", bv_green
        assert int(bv_green.get("mandatory_total", 0)) > 0, bv_green
        assert int(bv_green.get("mandatory_ready", 0)) == int(bv_green.get("mandatory_total", 0)), bv_green
        assert bv_green.get("failed_modules") == [], bv_green
    finally:
        _stop_daemon(proc_green)
        sock_path.unlink(missing_ok=True)
