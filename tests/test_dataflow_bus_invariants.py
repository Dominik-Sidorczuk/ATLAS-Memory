"""6-Ring Zero-Copy Dataflow Bus & Single-Source Telemetry Parity Invariants (Zero Mocks)."""
from __future__ import annotations

import ast
import json
import os
import re
import socket
import sqlite3
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import polars as pl
import pyarrow as pa
import pyarrow.ipc as pa_ipc
import pytest
from conftest import atlas_test_models_dir

from tests.conftest import make_short_uds_socket_path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src" / "atlas_memory"

_FORBIDDEN_MATH_CALLS = frozenset({
    "log_event",
    "emit_log_event",
    "get_telemetry_sink",
    "log_cognitive_pulse",
    "getLogger",
    "log_remember",
    "log_recall",
    "log_sleep",
    "log_causal",
})

_LEGACY_LOG_TAGS = ("V72.2:", "V87:", "V151", "V219:", "V230:", "V272 T2:", "V290:", "V319:")
_KV_PAIR_RE = re.compile(r"\b([a-zA-Z_][a-zA-Z0-9_]*)=(\"[^\"]*\"|'[^']*'|[^\s]+)")


def _uds_call(sock_path: Path, method: str, params: dict[str, Any] | None = None, timeout: float = 30.0) -> dict[str, Any]:
    payload = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}}).encode("utf-8")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(timeout)
        s.connect(str(sock_path))
        s.sendall(struct.pack(">I", len(payload)) + payload)
        hdr = b""
        while len(hdr) < 4:
            chunk = s.recv(4 - len(hdr))
            if not chunk:
                break
            hdr += chunk
        if len(hdr) < 4:
            raise ConnectionError("Incomplete UDS header")
        (n,) = struct.unpack(">I", hdr)
        buf = b""
        while len(buf) < n:
            chunk = s.recv(n - len(buf))
            if not chunk:
                break
            buf += chunk
        return json.loads(buf.decode("utf-8"))


def _read_telemetry_table_pl(tel_dir: Path, table_name: str) -> pl.DataFrame:
    frames: list[pl.DataFrame] = []
    pq_dir = tel_dir / "parquet" / table_name
    if pq_dir.is_dir():
        pq_files = sorted(pq_dir.rglob("*.parquet"))
        if pq_files:
            frames.append(pl.scan_parquet([str(p) for p in pq_files]).collect())
    wal_dir = tel_dir / "wal"
    if wal_dir.is_dir():
        for wf in sorted(wal_dir.glob(f"{table_name}*.arrows")):
            if wf.is_file() and wf.stat().st_size > 0:
                with pa_ipc.open_stream(wf) as reader:
                    tbl = reader.read_all()
                if tbl.num_rows > 0:
                    frames.append(pl.from_arrow(tbl))
    if not frames:
        return pl.DataFrame()
    return pl.concat(frames, how="diagonal_relaxed") if len(frames) > 1 else frames[0]


def test_ast_ring1_math_zero_logging_and_telemetry() -> None:
    """Ring 1 (math/) must contain 0 logging imports and 0 logger/telemetry calls."""
    math_dir = SRC_ROOT / "math"
    violations: list[str] = []
    for py_file in sorted(math_dir.rglob("*.py")):
        rel = str(py_file.relative_to(SRC_ROOT))
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] == "logging":
                        violations.append(f"{rel}:{node.lineno} import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod.split(".")[0] == "logging":
                    violations.append(f"{rel}:{node.lineno} from {mod} import ...")
            elif isinstance(node, ast.Call):
                fn = node.func
                name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
                if name in _FORBIDDEN_MATH_CALLS:
                    violations.append(f"{rel}:{node.lineno} call {name}()")
    assert violations == [], "Ring 1 (math/) logging/telemetry violations:\n" + "\n".join(violations)


def test_ast_ring4_telemetry_zero_polars_pandas_importlib() -> None:
    """Ring 4 (telemetry/) must have 0 polars/pandas imports and 0 importlib usage in arrow_ring.py."""
    tel_dir = SRC_ROOT / "telemetry"
    violations: list[str] = []
    for py_file in sorted(tel_dir.rglob("*.py")):
        rel = str(py_file.relative_to(SRC_ROOT))
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in ("polars", "pandas") or (py_file.name == "arrow_ring.py" and top == "importlib"):
                        violations.append(f"{rel}:{node.lineno} import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                top = (node.module or "").split(".")[0]
                if top in ("polars", "pandas") or (py_file.name == "arrow_ring.py" and top == "importlib"):
                    violations.append(f"{rel}:{node.lineno} from {node.module}")
            elif py_file.name == "arrow_ring.py" and isinstance(node, ast.Call):
                fn = node.func
                name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
                if name in ("import_module", "__import__"):
                    violations.append(f"{rel}:{node.lineno} call {name}()")
    assert violations == [], "Ring 4 (telemetry/) Polars/Pandas/importlib violations:\n" + "\n".join(violations)


@pytest.mark.requires_encoder
def test_e2e_log_arrow_1to1_parity_30_ops(tmp_path: Path) -> None:
    """30 live UDS ops yield 1:1 parity of eid/cid/outcome/span_*_ms across daemon.log & Arrow/Parquet, 0 cid=00000000, 0 duplicate keys."""
    iso_home = tmp_path / "home"
    iso_hermes = iso_home / ".hermes"
    iso_atlas = iso_hermes / "atlas"
    iso_mnem = iso_hermes / "mnemosyne" / "data"
    for d in (iso_home, iso_hermes, iso_atlas, iso_mnem):
        d.mkdir(parents=True, exist_ok=True)
    real_models = atlas_test_models_dir()
    if real_models.exists():
        (iso_atlas / "models").symlink_to(real_models)
    mnem_db = iso_mnem / "mnemosyne.db"
    with sqlite3.connect(str(mnem_db)) as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS memoria_facts (id INTEGER PRIMARY KEY, key TEXT, value TEXT, "
            "context_snippet TEXT, fact_type TEXT, session_id TEXT, importance REAL DEFAULT 1.0, timestamp REAL DEFAULT 1700000000.0)"
        )
        conn.commit()

    sock_path = make_short_uds_socket_path("df-parity")
    pid_path = tmp_path / "df.pid"
    daemon_log = iso_atlas / "daemon.log"
    tel_dir = iso_atlas / "telemetry"

    env = os.environ.copy()
    for leaky in ("ATLAS_DIR", "ATLAS_DB_PATH", "ATLAS_AUDIT_DIR", "ATLAS_AUDIT_PATH", "ATLAS_METRICS_DIR", "ATLAS_LOCK_PATH"):
        env.pop(leaky, None)
    _pp = [str(REPO_ROOT / "src"), str(REPO_ROOT)]
    if env.get("PYTHONPATH"):
        _pp.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(_pp)
    env.update({
        "HOME": str(iso_home),
        "HERMES_HOME": str(iso_hermes),
        "ATLAS_SOCKET_PATH": str(sock_path),
        "ATLAS_PID_PATH": str(pid_path),
        "ATLAS_REQUIRE_DISK": "1",
        "ATLAS_HIPPORAG": "1",
        "ATLAS_METRICS": "1",
        "ATLAS_TELEMETRY_DIR": str(tel_dir),
        "MNEMOSYNE_DB_PATH": str(mnem_db),
    })
    runner = (
        "import asyncio\n"
        "from atlas_memory.runtime.daemon import AtlasDaemon\n"
        "async def _run():\n"
        f"    d = AtlasDaemon.create_default(socket_path={str(sock_path)!r}, pid_path={str(pid_path)!r})\n"
        "    await d.start()\n"
        "    await asyncio.Event().wait()\n"
        "asyncio.run(_run())\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", runner],
        cwd=str(REPO_ROOT),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        deadline = time.monotonic() + 25.0
        ready = False
        while time.monotonic() < deadline:
            if sock_path.exists():
                try:
                    if (_uds_call(sock_path, "ping", {}, timeout=5.0).get("result") or {}).get("status") == "ok":
                        ready = True
                        break
                except (OSError, ValueError, json.JSONDecodeError, ConnectionError):
                    pass
            time.sleep(0.1)
        assert ready, "Isolated daemon failed to reach READY state"

        # 30 operations: 12 remember, 12 recall, 4 what_if, 2 trigger_sleep_consolidation
        for i in range(12):
            _uds_call(sock_path, "remember", {
                "key": f"bus:parity:k_{i}",
                "value": f"Component pump_{i} feeds reactor_{i} at nominal pressure {10 + i} bar.",
                "confidence": 0.91,
                "session_id": "bus_s1",
            })
        for i in range(12):
            _uds_call(sock_path, "recall", {
                "query": f"pump_{i} reactor_{i} pressure bar",
                "session_id": "bus_s1",
                "limit": 5,
            })
        for i in range(4):
            _uds_call(sock_path, "what_if", {
                "entity": f"pump_{i}",
                "action": "inspect",
                "session_id": "bus_s1",
            })
        for _ in range(2):
            _uds_call(sock_path, "trigger_sleep_consolidation", {"dry_run": True, "session_id": "bus_s1"})

        time.sleep(0.4)  # Allow Telemetry sink worker to flush WAL before stopping
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=8.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)
        sock_path.unlink(missing_ok=True)

    log_text = daemon_log.read_text(encoding="utf-8")
    for tag in _LEGACY_LOG_TAGS:
        assert tag not in log_text, f"Archaeological log tag {tag!r} found in daemon.log"

    # Check zero duplicate keys on structured lines and inspect telemetry projection lines
    log_by_eid: dict[str, dict[str, str]] = {}
    rpc_lines = 0
    for raw_line in log_text.splitlines():
        if "eid=" not in raw_line:
            continue
        pairs = _KV_PAIR_RE.findall(raw_line)
        keys = [k for k, _ in pairs]
        dups = [k for k in set(keys) if keys.count(k) > 1]
        assert not dups, f"Duplicate keys {dups} in log line: {raw_line}"
        kv = {k: v for k, v in pairs}
        eid = kv.get("eid", "")
        if eid and ("event=" in kv or "[COG:" in raw_line):
            log_by_eid[eid] = kv
        if kv.get("sid") == "bus_s1" and kv.get("event") in ("remember", "recall", "what_if", "sleep"):
            rpc_lines += 1
            assert kv.get("cid") and kv["cid"] != "00000000", f"Missing/zero cid on RPC log line: {raw_line}"

    assert rpc_lines >= 20, f"Expected >=20 typed single-source RPC event log lines, got {rpc_lines}"

    from atlas_memory.spec.events import OUTCOME_NAMES

    df_write = _read_telemetry_table_pl(tel_dir, "ops_write")
    df_recall = _read_telemetry_table_pl(tel_dir, "ops_recall")
    df_sys2 = _read_telemetry_table_pl(tel_dir, "ops_system2")
    df_sleep = _read_telemetry_table_pl(tel_dir, "ops_sleep")

    for tbl_name, df, expected_min in (
        ("ops_write", df_write, 12),
        ("ops_recall", df_recall, 12),
        ("ops_system2", df_sys2, 4),
        ("ops_sleep", df_sleep, 2),
    ):
        assert df.height >= expected_min, f"{tbl_name} expected >={expected_min} rows, got {df.height}"
        assert "eid" in df.columns and "cid" in df.columns, f"{tbl_name} missing eid/cid columns: {df.columns}"
        for row in df.to_dicts():
            eid = str(row["eid"])
            cid = str(row["cid"])
            assert eid in log_by_eid, f"{tbl_name} eid={eid} missing from daemon.log (split-brain)"
            log_row = log_by_eid[eid]
            assert log_row.get("cid") == cid, f"cid mismatch for eid={eid}: log={log_row.get('cid')} arrow={cid}"
            if row.get("session_id") == "bus_s1":
                assert cid != "00000000", f"Arrow {tbl_name} row eid={eid} has cid=00000000"
            if "outcome" in row:
                arrow_oc = OUTCOME_NAMES.get(int(row["outcome"]), str(row["outcome"]))
                assert log_row.get("outcome") == arrow_oc, (
                    f"outcome mismatch for eid={eid}: log={log_row.get('outcome')} arrow={arrow_oc}"
                )
            for col_name, arrow_val in row.items():
                if col_name.startswith("span_") and col_name.endswith("_ms"):
                    assert col_name in log_row, f"Log line for eid={eid} missing {col_name}"
                    assert abs(float(log_row[col_name]) - float(arrow_val)) < 1e-2, (
                        f"Span mismatch {col_name} for eid={eid}: log={log_row[col_name]} arrow={arrow_val}"
                    )


def test_zero_copy_arrow_to_polars_10k_throughput() -> None:
    """Recording 10,000 typed events + Arrow->Polars zero-copy conversion takes < 250 ms without intermediate dicts."""
    from atlas_memory.spec.events import RecallEvent, RecallSpans, WriteEvent, WriteSpans
    from atlas_memory.telemetry.arrow_ring import UnifiedArrowRing

    ring = UnifiedArrowRing(capacity=16384)
    w_ev = WriteEvent(
        eid="e1000001",
        cid="c1000001",
        pid=1234,
        session_id="bench",
        subsystem="cognition.write_pipeline",
        event_kind="remember",
        outcome="persisted",
        source="user_explicit",
        latency_ms=12.5,
        spans=WriteSpans(
            span_nlp_ms=1.1,
            span_arbitrate_ms=0.4,
            span_onnx_enc_ms=3.2,
            span_kv_wal_ms=2.1,
            span_usearch_ms=0.5,
            span_ladybug_ms=4.8,
            span_cpof_ms=0.01,
        ),
        conf=0.95,
        edges_added=3,
        unpromoted_tokens=2,
        vector_indexed=True,
        kv_persisted=True,
        audit_verified=True,
        mono_ns=1_000_000,
        epoch_s=1700000000.0,
    )
    r_ev = RecallEvent(
        eid="e2000001",
        cid="c2000001",
        pid=1234,
        session_id="bench",
        subsystem="cognition.read_pipeline",
        outcome="admitted",
        decision="ADMIT",
        latency_ms=8.2,
        spans=RecallSpans(
            span_onnx_q_ms=1.5,
            span_gather_ms=3.4,
            span_bm25_ms=0.3,
            span_fuse_ms=0.6,
            span_gate_ms=0.2,
            span_mcts_ms=1.8,
            span_knapsack_ms=0.1,
        ),
        ch_kv=3,
        ch_vec=4,
        ch_graph=2,
        ch_hot=1,
        gate_threshold=0.42,
        gate_top_score=0.88,
        tokens_used=240,
        token_budget=1500,
        tokens_pruned=40,
        winners_cnt=3,
        onnx_q_cache_hit=True,
        voc_regime="SYSTEM_1",
        query_type="prose",
        gate_reason="accepted",
        mono_ns=2_000_000,
        epoch_s=1700000001.0,
    )

    t0 = time.perf_counter()
    for i in range(10_000):
        ring.record_typed_event(w_ev if (i & 1) == 0 else r_ev)
    tbl_w: pa.Table = ring.to_arrow_table("ops_write")
    tbl_r: pa.Table = ring.to_arrow_table("ops_recall")
    df_w = pl.from_arrow(tbl_w)
    df_r = pl.from_arrow(tbl_r)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert df_w.height == 5_000 and df_r.height == 5_000
    assert elapsed_ms < 250.0, f"10k typed write + zero-copy Arrow->Polars exceeded 250 ms: {elapsed_ms:.1f} ms"
    # Verify Arrow C Data Interface zero-copy buffer sharing for primitive numeric column
    pa_ptr = tbl_w["latency_ms"].chunks[0].buffers()[1].address
    pl_ptr = df_w["latency_ms"].to_arrow().buffers()[1].address
    assert pa_ptr == pl_ptr, f"Zero-copy pointer mismatch across Arrow->Polars: {pa_ptr:#x} != {pl_ptr:#x}"


# ============================================================================
# V370 Day-0 clean handoff — telemetry truthfulness (RED -> GREEN)
# ============================================================================

def test_graph_mutation_synthetic_zero_row_not_in_ops_write() -> None:
    """Event kind='graph_mutation' (key='graph_mutation', latency_ms=0.0) NIE może trafiać do tabeli ops_write.

    Mediana ops_write była fałszowana przez pomocnicze, zerowe wiersze emitowane przy normalnym
    remember (edges_added i span_ladybug_ms są już w głównym wierszu WriteEvent)."""
    from atlas_memory.spec.events import WriteEvent, WriteSpans
    from atlas_memory.telemetry.arrow_ring import UnifiedArrowRing

    ring = UnifiedArrowRing(capacity=2048)
    ring.record_typed_event(
        WriteEvent(
            eid="e1000001",
            cid="c1000001",
            pid=1,
            session_id="bench",
            event_kind="remember",
            key="fact:day0:test",
            latency_ms=733.374,
            audit_verified=True,
            audit_hash="a" * 64,
            spans=WriteSpans(span_ladybug_ms=3.0),
            edges_added=2,
        )
    )
    ring.record_typed_event(
        WriteEvent(
            eid="e1000002",
            cid="c1000002",
            pid=1,
            session_id="bench",
            subsystem="substrate.write_tx",
            event_kind="graph_mutation",
            key="graph_mutation",
            outcome="mutated",
            action="mutated",
            latency_ms=0.0,
            graph_mutation_latency_ms=0.0,
            spans=WriteSpans(),
            edges_added=0,
        )
    )
    tbl = ring.to_arrow_table("ops_write")
    kinds = tbl.column("event_kind").to_pylist()
    assert 6 not in kinds, "syntetyczny zerowy graph_mutation przeciekł do ops_write (fałszuje medianę)"
    assert tbl.num_rows == 1
    ticks = ring.to_arrow_table("state_ticks")
    assert ticks.num_rows == 2, "graph_mutation ma pozostać widoczny w state_ticks"


def test_graph_mutation_line_path_not_in_ops_write() -> None:
    """Ścieżka parse linii (record_event): event='graph_mutation' NIE tworzy wiersza ops_write."""
    from atlas_memory.telemetry.arrow_ring import UnifiedArrowRing

    ring = UnifiedArrowRing(capacity=2048)
    ring.record_event(
        event="remember",
        eid="e2000001",
        cid="c2000001",
        outcome="ok",
        latency_ms=5.0,
        fields={"key": "fact:day0:test2", "edges": 1, "span_ladybug_ms": 1.5},
    )
    n_before = ring.to_arrow_table("ops_write").num_rows
    ring.record_event(
        event="graph_mutation",
        eid="e2000002",
        cid="c2000002",
        outcome="mutated",
        latency_ms=0.0,
        fields={"key": "graph_mutation", "span_ladybug_ms": 0.0},
    )
    n_after = ring.to_arrow_table("ops_write").num_rows
    assert n_after == n_before, "graph_mutation z linii dodał zerowy wiersz do ops_write"


def test_audit_chain_verified_consistent_with_hash() -> None:
    """audit_chain_verified=true wyłącznie przy zweryfikowanym hashu; audit_verified=True + pusty hash = kontrfałsz."""
    from atlas_memory.spec.events import WriteEvent
    from atlas_memory.telemetry.arrow_ring import UnifiedArrowRing
    from atlas_memory.telemetry.logging_sink import format_event_line

    ev_missing = WriteEvent(
        eid="e3000001",
        cid="c3000001",
        pid=1,
        event_kind="remember",
        key="fact:day0:aud",
        latency_ms=1.0,
        audit_verified=True,
        audit_hash="",
    )
    ring = UnifiedArrowRing(capacity=1024)
    ring.record_typed_event(ev_missing)
    av = ring.to_arrow_table("ops_write").column("audit_verified").to_pylist()
    assert av == [False], "audit_verified w ops_write musi być false gdy hash nie jest zweryfikowany"
    line = format_event_line(ev_missing)
    assert "audit=sha256:<not-verified>" in line
    assert "audit_chain_verified=false" in line, "linia logu sprzeczna z brakiem hasha"

    ev_ok = WriteEvent(
        eid="e3000002",
        cid="c3000002",
        pid=1,
        event_kind="remember",
        key="fact:day0:aud2",
        latency_ms=1.0,
        audit_verified=True,
        audit_hash="deadbeef" * 8,
    )
    line2 = format_event_line(ev_ok)
    assert "audit=sha256:deadbeef" in line2
    assert "audit_chain_verified=true" in line2


def test_span_rem2_ms_covers_anchor_and_jepa_fit() -> None:
    """span_rem2_ms = rem2 + rem2_anchor (barycentric anchoring + fit Lie-JEPA so(32)) — bez czarnej dziury >500 ms."""
    from atlas_memory.spec.events import sleep_spans_from_dict

    ssp = sleep_spans_from_dict({"rem2": 0.552, "rem2_anchor": 534.0})
    assert abs(ssp.span_rem2_ms - 534.552) < 1e-6, (
        f"span_rem2_ms ma pokrywać cały etap REM-2 (anchor + fit), jest: {ssp.span_rem2_ms}"
    )
    ssp2 = sleep_spans_from_dict({"rem2": 0.552})
    assert abs(ssp2.span_rem2_ms - 0.552) < 1e-9, "brak regresji gdy rem2_anchor nieobecny"
