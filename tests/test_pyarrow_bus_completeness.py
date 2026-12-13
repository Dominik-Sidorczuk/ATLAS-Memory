"""PyArrow Bus & Logger Total Closure — 100% Bijection (Zero Bypasses) Gate (Zero Mocks)."""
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
import pyarrow.parquet as pq
import pytest
from conftest import atlas_test_models_dir

from tests.conftest import make_short_uds_socket_path

# CANONICAL_SLOW (konsolidacja 2026-12-03): ciężki kontrakt e2e — poza domyślnym `pixi run test`.
pytestmark = pytest.mark.slow

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src" / "atlas_memory"
SCRIPTS_ROOT = REPO_ROOT / "scripts"

_KV_TOKEN_RE = re.compile(r"\b([a-zA-Z_][a-zA-Z0-9_]*)=(\"[^\"]*\"|'[^']*'|[^\s]+)")
_DICT_REPR_RE = re.compile(r"\{['\"][^'\"]+['\"]\s*:")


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
                raise ConnectionError(f"Short UDS header for {method}")
            hdr += chunk
        msg_len = struct.unpack(">I", hdr)[0]
        body = b""
        while len(body) < msg_len:
            chunk = s.recv(msg_len - len(body))
            if not chunk:
                raise ConnectionError(f"Truncated UDS body for {method}")
            body += chunk
    resp = json.loads(body.decode("utf-8"))
    if "error" in resp and resp["error"] is not None:
        raise RuntimeError(f"RPC error for {method}: {resp['error']}")
    return resp.get("result", resp)


def _read_all_telemetry_eids_and_tables(tel_dir: Path) -> tuple[set[str], dict[str, pl.DataFrame]]:
    from atlas_memory.spec.events import TABLE_SPECS

    frames_by_table: dict[str, list[pa.Table]] = {name: [] for name in TABLE_SPECS}
    for pq_file in sorted(tel_dir.rglob("*.parquet")):
        tbl = pq.read_table(pq_file)
        for name in TABLE_SPECS:
            if name in pq_file.parts:
                frames_by_table[name].append(tbl)
                break

    wal_root = tel_dir / "wal"
    if wal_root.exists():
        for wal_file in sorted(wal_root.rglob("*.arrows")):
            raw = wal_file.read_bytes()
            if not raw:
                continue
            tbl = pa_ipc.open_stream(raw).read_all()
            for name in TABLE_SPECS:
                if name in wal_file.parts or wal_file.stem.startswith(name):
                    frames_by_table[name].append(tbl)
                    break

    merged: dict[str, pl.DataFrame] = {}
    all_eids: set[str] = set()
    for name, tbls in frames_by_table.items():
        if not tbls:
            continue
        pa_tbl = pa.concat_tables(tbls, promote_options="default") if len(tbls) > 1 else tbls[0]
        df = pl.from_arrow(pa_tbl)
        merged[name] = df
        if "eid" in df.columns:
            all_eids.update(str(x) for x in df.get_column("eid").to_list() if x)
    return all_eids, merged


def test_t1_ast_zero_bypass_guard_full_src() -> None:
    """T1: Zero logging.getLogger / direct logger calls outside logging_sink.py, zero warnings.warn in math/, zero log_event bypass."""
    logging_sink_path = SRC_ROOT / "telemetry" / "logging_sink.py"
    telemetry_dir = SRC_ROOT / "telemetry"
    math_dir = SRC_ROOT / "math"

    logger_violations: list[str] = []
    math_warn_violations: list[str] = []
    ring4_violations: list[str] = []
    bypass_violations: list[str] = []

    for py_file in sorted(SRC_ROOT.rglob("*.py")):
        rel = str(py_file.relative_to(SRC_ROOT))
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))

        if py_file != logging_sink_path:
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == "logging" or alias.name.startswith("logging."):
                            logger_violations.append(f"{rel}:{node.lineno} import {alias.name}")
                elif isinstance(node, ast.ImportFrom) and (node.module == "logging" or (node.module or "").startswith("logging.")):
                    logger_violations.append(f"{rel}:{node.lineno} from {node.module}")
                elif isinstance(node, ast.Call):
                    fn = node.func
                    if isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name):
                        if fn.value.id == "logging" and fn.attr == "getLogger":
                            logger_violations.append(f"{rel}:{node.lineno} logging.getLogger()")
                        if "log" in fn.value.id.lower() and fn.attr in ("info", "warning", "error", "debug", "critical", "log"):
                            logger_violations.append(f"{rel}:{node.lineno} {fn.value.id}.{fn.attr}()")

        if py_file.is_relative_to(math_dir):
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == "warnings":
                            math_warn_violations.append(f"{rel}:{node.lineno} import warnings")
                elif isinstance(node, ast.ImportFrom) and node.module == "warnings":
                    math_warn_violations.append(f"{rel}:{node.lineno} from warnings")
                elif isinstance(node, ast.Call):
                    fn_str = ast.unparse(node.func)
                    if fn_str == "warnings.warn" or fn_str.endswith(".warn") and "warnings" in fn_str:
                        math_warn_violations.append(f"{rel}:{node.lineno} {fn_str}()")

        if py_file.is_relative_to(telemetry_dir):
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        if top in ("polars", "pandas", "importlib"):
                            ring4_violations.append(f"{rel}:{node.lineno} import {alias.name}")
                elif isinstance(node, ast.ImportFrom):
                    top = (node.module or "").split(".")[0]
                    if top in ("polars", "pandas", "importlib"):
                        ring4_violations.append(f"{rel}:{node.lineno} from {node.module}")

        if py_file == logging_sink_path:
            for node in tree.body:
                if isinstance(node, ast.FunctionDef) and node.name == "log_event":
                    seg = ast.unparse(node)
                    if "emit_event" not in seg:
                        bypass_violations.append("logging_sink.py:log_event does not delegate to TelemetryEngine.emit_event")
                    for sub in ast.walk(node):
                        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and sub.func.attr == "log":
                            bypass_violations.append(f"logging_sink.py:{sub.lineno} log_event bypasses UnifiedArrowRing via direct logger.log()")

    assert logger_violations == [], "Direct logging outside logging_sink.py:\n" + "\n".join(logger_violations)
    assert math_warn_violations == [], "Forbidden warnings.warn in Ring 1 (math/):\n" + "\n".join(math_warn_violations)
    assert ring4_violations == [], "Forbidden polars/pandas/importlib in Ring 4 (telemetry/):\n" + "\n".join(ring4_violations)
    assert bypass_violations == [], "Direct log_event bypasses in logging_sink.py:\n" + "\n".join(bypass_violations)


def test_t2_100pct_bijection_daemon_log_arrow_parquet(tmp_path: Path) -> None:
    """T2: 100% of daemon.log lines exist in Arrow/Parquet (0 orphans, 0 dict repr, 0 sid=boot leak on live RPCs)."""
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

    sock_path = make_short_uds_socket_path("bij-t2")
    pid_path = tmp_path / "bij.pid"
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
        f"    d = AtlasDaemon.create_default(socket_path={str(sock_path)!r}, pid_path={str(pid_path)!r}, ingest_mnemosyne_on_start=False)\n"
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
    sid = "sess_bijection_t2"
    try:
        deadline = time.monotonic() + 25.0
        while time.monotonic() < deadline:
            if sock_path.exists():
                try:
                    res = _uds_call(sock_path, "health", {})
                    if res.get("status") in ("ok", "ready", "READY"):
                        break
                except (OSError, ConnectionError, RuntimeError):
                    pass
            time.sleep(0.1)

        _uds_call(sock_path, "remember", {
            "key": "fact:bij:policy_a",
            "value": "Bijection cache invalidation triggers circuit fallback in EU gateway.",
            "confidence": 0.94,
            "session_id": sid,
            "source_type": "user_explicit",
        })
        _uds_call(sock_path, "remember", {
            "key": "fact:bij:policy_b",
            "value": "EU gateway requires valid mTLS token before primary cluster routing.",
            "confidence": 0.91,
            "session_id": sid,
            "source_type": "user_explicit",
        })
        _uds_call(sock_path, "recall", {
            "query": "EU gateway circuit fallback mTLS",
            "session_id": sid,
            "limit": 5,
        })
        _uds_call(sock_path, "what_if", {
            "entity": "EU_gateway",
            "action": "invalidate mTLS token",
            "session_id": sid,
            "depth": 2,
        })
        _uds_call(sock_path, "trigger_sleep_consolidation", {
            "session_id": sid,
            "trigger_source": "bijection_t2",
            "dry_run": False,
        }, timeout=30.0)
        _uds_call(sock_path, "telemetry_flush", {})
        time.sleep(0.3)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=8.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=3.0)

    log_lines = [ln for ln in daemon_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(log_lines) >= 15, f"Expected >= 15 daemon.log lines, got {len(log_lines)}"

    arrow_eids, tables = _read_all_telemetry_eids_and_tables(tel_dir)
    assert "module_events" in tables and tables["module_events"].height > 0, "Missing module_events table in Arrow/Parquet"
    assert "ops_rpc" in tables and tables["ops_rpc"].height >= 4, "Missing ops_rpc rows in Arrow/Parquet"

    missing_eids: list[str] = []
    malformed_lines: list[str] = []
    dict_repr_lines: list[str] = []
    dup_key_lines: list[str] = []
    rpc_sid_leaks: list[str] = []

    for ln in log_lines:
        if _DICT_REPR_RE.search(ln):
            dict_repr_lines.append(ln)
        pairs = _KV_TOKEN_RE.findall(ln)
        keys = [k for k, _ in pairs]
        dups = [k for k in set(keys) if keys.count(k) > 1]
        if dups:
            dup_key_lines.append(f"dups={dups} in {ln}")
        kv = {k: v.strip("'\"") for k, v in pairs}
        for req_k in ("eid", "cid", "pid", "sid", "sub", "event", "outcome"):
            if req_k not in kv or not kv[req_k]:
                malformed_lines.append(f"missing {req_k} in: {ln}")
                break
        eid_val = kv.get("eid", "")
        if eid_val and eid_val not in arrow_eids:
            missing_eids.append(f"{eid_val}: {ln}")
        if any(tag in ln for tag in ("[RPC]", "[COG:CAUSAL]", "[COG:SLEEP]")) and kv.get("event") in (
            "remember", "recall", "what_if", "sleep", "rpc_remember", "rpc_recall", "rpc_what_if", "rpc_trigger_sleep_consolidation",
        ):
            if kv.get("cid") == "00000000":
                rpc_sid_leaks.append(f"zero cid in {ln}")
            if "trigger_sleep" in ln or kv.get("event") in ("sleep", "what_if", "recall", "remember"):
                if kv.get("sid") != sid:
                    rpc_sid_leaks.append(f"expected sid={sid}, got {kv.get('sid')!r} in {ln}")

    assert not malformed_lines, "Malformed daemon.log lines (missing eid/cid/pid/sid/sub/event/outcome):\n" + "\n".join(malformed_lines[:10])
    assert not dup_key_lines, "Duplicate k=v tokens:\n" + "\n".join(dup_key_lines[:10])
    assert not dict_repr_lines, "Raw Python dict repr leaked to daemon.log:\n" + "\n".join(dict_repr_lines[:10])
    assert not missing_eids, f"Orphan log lines absent from Arrow/Parquet ({len(missing_eids)}/{len(log_lines)}):\n" + "\n".join(missing_eids[:15])
    assert not rpc_sid_leaks, "Live RPC cid/sid leaks:\n" + "\n".join(rpc_sid_leaks[:10])


def test_t3_typed_module_columns_and_full_rem2_span() -> None:
    """T3: SleepEvent & ops_sleep expose lie_jepa_* + bary_coh_* + accurate non-double-counted span_rem2_ms; module_events & ops_rpc exist."""
    from atlas_memory.spec.events import (
        TABLE_SPECS,
        ModuleEvent,
        RpcEvent,
        SleepEvent,
        sleep_spans_from_dict,
    )
    from atlas_memory.telemetry.arrow_ring import UnifiedArrowRing

    assert "module_events" in TABLE_SPECS
    assert "ops_rpc" in TABLE_SPECS
    sleep_cols = {c[0]: c[1] for c in TABLE_SPECS["ops_sleep"]}
    for col in (
        "lie_jepa_pairs",
        "lie_jepa_mean_cos",
        "lie_jepa_delta_cos",
        "bary_coh_l0_l1_before",
        "bary_coh_l0_l1_after",
        "bary_coh_l1_l2_before",
        "bary_coh_l1_l2_after",
    ):
        assert col in sleep_cols, f"Missing typed column {col} in ops_sleep"

    ssp_seq = sleep_spans_from_dict({"rem2_procedural": 12.0, "rem2_anchor": 534.0, "rem2": 0.552})
    assert abs(ssp_seq.span_rem2_ms - 546.552) < 1e-6, ssp_seq
    ssp_single = sleep_spans_from_dict({"span_rem2_ms": 100.0})
    assert abs(ssp_single.span_rem2_ms - 100.0) < 1e-6, f"Double count bug: {ssp_single.span_rem2_ms}"

    ring = UnifiedArrowRing(capacity=1024)
    ring.record_typed_event(
        SleepEvent(
            eid="s1000001",
            cid="c1000001",
            pid=1,
            session_id="sess_t3",
            spans=ssp_seq,
            lie_jepa_pairs=1022,
            lie_jepa_mean_cos=0.3516,
            lie_jepa_delta_cos=0.0755,
            bary_coh_l0_l1_before=0.579,
            bary_coh_l0_l1_after=0.829,
            bary_coh_l1_l2_before=0.777,
            bary_coh_l1_l2_after=0.905,
        )
    )
    ring.record_typed_event(
        RpcEvent(
            eid="r1000001",
            cid="c1000001",
            pid=1,
            session_id="sess_t3",
            method="remember",
            status="ok",
            latency_ms=18.2,
            sig="edges=8",
        )
    )
    ring.record_typed_event(
        ModuleEvent(
            eid="m1000001",
            cid="c1000001",
            pid=1,
            session_id="sess_t3",
            subsystem="cognition.read_pipeline",
            tag="CORTEX:RETRIEVE",
            event_kind="cortex_retrieve",
            outcome="ok",
            detail="fused=2 top_score=0.98",
        )
    )

    slp_df = pl.from_arrow(ring.to_arrow_table("ops_sleep"))
    assert abs(float(slp_df["span_rem2_ms"][0]) - 546.552) < 1e-2
    assert int(slp_df["lie_jepa_pairs"][0]) == 1022
    assert abs(float(slp_df["lie_jepa_mean_cos"][0]) - 0.3516) < 1e-4
    assert ring.to_arrow_table("ops_rpc").num_rows == 1
    assert ring.to_arrow_table("module_events").num_rows == 1


def test_t4_ops_write_purity_and_audit_contract() -> None:
    """T4: ops_write excludes synthetic graph_mutation noise; audit_chain_verified=false whenever hash is absent/unverified."""
    from atlas_memory.spec.events import WriteEvent, WriteSpans
    from atlas_memory.telemetry.arrow_ring import UnifiedArrowRing
    from atlas_memory.telemetry.logging_sink import format_event_line

    ring = UnifiedArrowRing(capacity=1024)
    ev_real = WriteEvent(
        eid="w4000001",
        cid="c4000001",
        pid=1,
        session_id="sess_t4",
        event_kind="remember",
        key="fact:day0:clean",
        latency_ms=22.5,
        audit_verified=True,
        audit_hash="b" * 64,
        spans=WriteSpans(span_ladybug_ms=4.5),
        edges_added=3,
    )
    ev_unverified = WriteEvent(
        eid="w4000002",
        cid="c4000002",
        pid=1,
        session_id="sess_t4",
        event_kind="remember",
        key="fact:day0:nohash",
        latency_ms=11.0,
        audit_verified=True,
        audit_hash="",
    )
    ev_gm = WriteEvent(
        eid="w4000003",
        cid="c4000003",
        pid=1,
        session_id="sess_t4",
        event_kind="graph_mutation",
        key="graph_mutation",
        latency_ms=0.0,
    )
    ring.record_typed_event(ev_real)
    ring.record_typed_event(ev_unverified)
    ring.record_typed_event(ev_gm)

    wr_tbl = ring.to_arrow_table("ops_write")
    assert wr_tbl.num_rows == 2, f"Synthetic graph_mutation leaked into ops_write: rows={wr_tbl.num_rows}"
    assert 6 not in wr_tbl.column("event_kind").to_pylist()
    assert wr_tbl.column("audit_verified").to_pylist() == [True, False]
    assert "audit_chain_verified=false" in format_event_line(ev_unverified)


def test_t5_zero_copy_arrow_write_polars_read_across_modules(tmp_path: Path) -> None:
    """T5: Zero-copy C Data Interface pointer parity (pa_ptr == pl_ptr) across UnifiedArrowRing, ArrowTrajectoryBuffer & scripts/atlas_ds/loader."""
    from atlas_memory.spec.events import ModuleEvent, RpcEvent, SleepEvent, sleep_spans_from_dict
    from atlas_memory.substrate.checkpoints import ArrowTrajectoryBuffer
    from atlas_memory.telemetry.arrow_ring import UnifiedArrowRing

    ring = UnifiedArrowRing(capacity=512)
    ring.record_typed_event(
        SleepEvent(
            eid="z5000001",
            cid="c5000001",
            pid=1,
            session_id="sess_t5",
            spans=sleep_spans_from_dict({"rem2_procedural": 5.0, "rem2_anchor": 45.0, "rem2": 1.0}),
            lie_jepa_pairs=64,
            lie_jepa_mean_cos=0.41,
            lie_jepa_delta_cos=0.09,
        )
    )
    ring.record_typed_event(RpcEvent(eid="z5000002", cid="c5000001", pid=1, session_id="sess_t5", method="sleep", status="ok", latency_ms=51.0))
    ring.record_typed_event(ModuleEvent(eid="z5000003", cid="c5000001", pid=1, session_id="sess_t5", subsystem="runtime.rpc_sleep", tag="SLEEP:REM-2", event_kind="sleep_rem2", outcome="ok"))

    for tbl_name, num_col in (("ops_sleep", "span_rem2_ms"), ("ops_rpc", "latency_ms"), ("module_events", "pid")):
        pa_tbl = ring.to_arrow_table(tbl_name)
        pl_df = pl.from_arrow(pa_tbl)
        pa_ptr = pa_tbl[num_col].chunks[0].buffers()[1].address
        pl_ptr = pl_df[num_col].to_arrow().buffers()[1].address
        assert pa_ptr == pl_ptr, f"{tbl_name}.{num_col} zero-copy pointer mismatch: {pa_ptr:#x} != {pl_ptr:#x}"

    tbuf = ArrowTrajectoryBuffer()
    tbuf.record_real_trajectory([{"action": "act", "reward": 1.0}], session_id="sess_t5")
    t_tbl = tbuf.to_arrow_table()
    t_df = pl.from_arrow(t_tbl)
    assert t_tbl["step_id"].chunks[0].buffers()[1].address == t_df["step_id"].to_arrow().buffers()[1].address

    ring.compact_to_parquet(tmp_path / "tel")
    if str(SCRIPTS_ROOT) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_ROOT))
    from atlas_ds.loader import load_lakehouse  # type: ignore[import-not-found]

    bundle = load_lakehouse(tmp_path / "tel", max_rows_per_table=100)
    assert bundle.ops_sleep.height == 1
    assert "lie_jepa_mean_cos" in bundle.ops_sleep.columns
    assert bundle.module_events.height >= 1
    assert bundle.ops_rpc.height == 1
