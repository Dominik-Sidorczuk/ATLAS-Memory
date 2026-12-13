"""TDD RED -> GREEN suite for ATLAS_DS Repair Wave 1/3 (strict RO, ingestion, overlap, geometry, ITS, memory_map)."""

from __future__ import annotations

import contextlib
import json
import os
import sqlite3
import sys
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.ipc as pa_ipc
import pyarrow.parquet as pq
import pytest

from atlas_memory.telemetry.arrow_ring import TABLE_SPECS, build_arrow_schema

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def test_w1_db_ro_busy_does_not_fallback_to_immutable_and_retries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Locked/busy SQLite must retry 3x and raise without silently switching to immutable=1."""
    from atlas_ds.db_ro import connect_sqlite_ro

    db_path = tmp_path / "live.db"
    with contextlib.closing(sqlite3.connect(db_path)) as con:
        con.execute("CREATE TABLE t (x INT)")
        con.execute("INSERT INTO t VALUES (1)")
        con.commit()

    calls: list[str] = []
    sleeps: list[float] = []
    real_connect = sqlite3.connect

    def fake_connect(dsn: str, *args: Any, **kwargs: Any) -> sqlite3.Connection:
        calls.append(dsn)
        if "immutable=1" in dsn:
            raise AssertionError("connect_sqlite_ro must never fall back to immutable=1 on SQLITE_BUSY/locked")
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr("atlas_ds.db_ro.sqlite3.connect", fake_connect)
    monkeypatch.setattr("atlas_ds.db_ro.time.sleep", lambda s: sleeps.append(s))

    with pytest.raises(sqlite3.OperationalError, match="locked"):
        with connect_sqlite_ro(db_path, retries=3, retry_backoff_s=0.05):
            pass

    assert len(calls) == 3
    assert all("immutable=1" not in c for c in calls)
    assert len(sleeps) == 2

    # Permission / RO-dir errors DO legitimately fall back to immutable=1
    monkeypatch.setattr("atlas_ds.db_ro.sqlite3.connect", real_connect)
    os.chmod(db_path, 0o444)
    os.chmod(tmp_path, 0o555)
    try:
        with connect_sqlite_ro(db_path) as con:
            assert con.execute("SELECT x FROM t").fetchone()[0] == 1
    finally:
        os.chmod(tmp_path, 0o755)
        os.chmod(db_path, 0o644)


def test_w1_loader_arrows_stream_no_warning_and_build_event_frame_asof_and_rpc(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`.arrows` IPC stream reads cleanly without InvalidFooter warnings; build_event_frame supports exact/asof_5s + ops_rpc."""
    from atlas_ds.loader import build_event_frame, load_telemetry_bundle

    tel_dir = tmp_path / "telemetry"
    wal_dir = tel_dir / "wal"
    (tel_dir / "parquet").mkdir(parents=True)
    wal_dir.mkdir(parents=True)

    st_spec = TABLE_SPECS["state_ticks"]
    st_schema = build_arrow_schema(st_spec)
    n_rows = 4
    seqs = np.arange(1, n_rows + 1, dtype=np.int64)
    epochs = 1796120000.0 + seqs * 10.0
    st_cols: dict[str, Any] = {}
    for col, kind, default in st_spec:
        if col == "seq_id":
            arr: Any = seqs
        elif col == "pid":
            arr = np.full(n_rows, 900, dtype=np.int32)
        elif col == "epoch_s":
            arr = epochs
        elif col == "mono_ns":
            arr = (epochs * 1e9).astype(np.int64)
        elif col == "cid":
            arr = seqs.astype(np.uint64)
        elif col in ("cid_hex", "eid"):
            arr = [f"{col}_{int(s)}" for s in seqs]
        else:
            dt = {"i64": np.int64, "i32": np.int32, "u64": np.uint64, "u8": np.uint8, "f64": np.float64, "f32": np.float32}[kind]
            arr = np.full(n_rows, default, dtype=dt)
        st_cols[col] = pa.array(arr, type=st_schema.field(col).type)
    wal_tbl = pa.Table.from_pydict(st_cols, schema=st_schema)
    with pa_ipc.new_stream(wal_dir / "state_ticks_001.arrows", wal_tbl.schema) as writer:
        writer.write_table(wal_tbl)

    bundle = load_telemetry_bundle(tel_dir, qualifying_min_events=1, snapshot_parent=tmp_path / "snap")
    captured = capsys.readouterr()
    assert bundle.state_ticks.height == 4
    assert "InvalidFooter" not in captured.err
    assert "WAL streaming scan fallback" not in captured.err

    # Build synthetic tables testing exact_seq, asof_5s, none, and ops_rpc external feedback
    st_df = pl.DataFrame({
        "pid": [1, 1],
        "seq_id": [10, 20],
        "epoch_s": [100.0, 200.0],
        "query_novelty_dist": [0.15, 0.45],
        "free_energy_nats": [1.2, 2.4],
        "jepa_divergence": [0.1, 0.2],
        "jepa_cosine_dist": [0.05, 0.12],
        "u_alea_nats": [0.1, 0.2],
        "u_epist_nats": [0.3, 0.6],
        "u_contra_nats": [0.0, 0.1],
        "cpof_severity_prob": [0.05, 0.25],
        "coh_l0_l1": [0.9, 0.8],
        "coh_l1_l2": [0.85, 0.75],
        "ttt_step": [1, 2],
    })
    rec_df = pl.DataFrame({
        "pid": [1, 1, 1],
        "seq_id": [10, 999, 1000],
        "epoch_s": [100.0, 203.0, 220.0],
        "outcome": [2, 2, 3],
        "decision": [1, 1, 2],
        "gate_top_score": [0.9, 0.8, 0.2],
    })
    rpc_df = pl.DataFrame({
        "pid": [1, 1],
        "seq_id": [501, 502],
        "epoch_s": [101.0, 204.0],
        "cid": ["c1", "c2"],
        "method": ["task_feedback", "record_action_outcome"],
        "status": ["ok", "failed"],
        "outcome": [1, 9],
        "latency_ms": [4.2, 7.5],
    })
    frame = build_event_frame({"state_ticks": st_df, "ops_recall": rec_df, "ops_rpc": rpc_df})
    assert "ctx_join_mode" in frame.columns

    rec_rows = frame.filter(pl.col("event") == "recall").sort("seq_id")
    modes = dict(zip(rec_rows["seq_id"].to_list(), rec_rows["ctx_join_mode"].to_list(), strict=True))
    assert modes[10] == "exact_seq"
    assert modes[999] == "asof_5s"
    assert modes[1000] == "none"

    novelties = dict(zip(rec_rows["seq_id"].to_list(), rec_rows["query_novelty_dist"].to_list(), strict=True))
    assert novelties[10] == pytest.approx(0.15)
    assert novelties[999] == pytest.approx(0.45)
    assert novelties[1000] is None

    rpc_rows = frame.filter(pl.col("event") == "rpc").sort("seq_id")
    assert rpc_rows.height == 2
    assert rpc_rows["method"].to_list() == ["task_feedback", "record_action_outcome"]
    assert rpc_rows["external_feedback_ok"].to_list() == [1.0, 0.0]


def test_w1_cross_telemetry_overlap_dynamic_vec_table_trajectory_geometry_cliffs_and_block_boot(
    tmp_path: Path,
) -> None:
    """Overlap math splits internal vs synced; vector table discovery handles kv:; trajectories compute covariance/rank; block bootstrap on AR(1)."""
    from atlas_ds.cross_telemetry import (
        _bootstrap_quantiles,
        audit_atlas_state_ro,
        audit_cross_overlap_ro,
        audit_trajectories_parquet_ro,
        diff_cross_telemetry_reports,
    )

    atlas_db = tmp_path / "atlas.db"
    vec_db = tmp_path / "metadata.sqlite"
    mnem_db = tmp_path / "mnemosyne.db"

    with contextlib.closing(sqlite3.connect(atlas_db)) as con:
        con.execute(
            "CREATE TABLE state_variables (key TEXT PRIMARY KEY, value TEXT, epistemic_status TEXT DEFAULT 'active', metadata TEXT DEFAULT '{}')"
        )
        con.executemany(
            "INSERT INTO state_variables VALUES (?, ?, ?, ?)",
            [
                ("mnemosyne:fact:1", "Coral salinity is 1.025 PSU", "active", "{}"),
                ("mnemosyne:gist:2", "Light schedule runs 10h daily", "active", "{}"),
                ("fact:dup_copy", "Light schedule runs 10h daily", "active", "{}"),
            ],
        )
        con.commit()

    with contextlib.closing(sqlite3.connect(vec_db)) as vcon:
        vcon.execute("CREATE TABLE vector_records (id INTEGER PRIMARY KEY, record_key TEXT UNIQUE, embedding BLOB)")
        vcon.executemany(
            "INSERT INTO vector_records VALUES (?, ?, ?)",
            [
                (1, "kv:mnemosyne:fact:1", b"\x00" * 16),
                (2, "kv:mnemosyne:gist:2", b"\x00" * 16),
                (3, "kv:fact:dup_copy", b"\x00" * 16),
            ],
        )
        vcon.commit()

    with contextlib.closing(sqlite3.connect(mnem_db)) as mcon:
        mcon.execute("CREATE TABLE gists (id TEXT PRIMARY KEY, content TEXT NOT NULL)")
        mcon.executemany(
            "INSERT INTO gists VALUES (?, ?)",
            [
                ("g1", "Coral salinity is 1.025 PSU"),
                ("g2", "Light schedule runs 10h daily"),
                ("g2_dup", "Light schedule runs 10h daily"),
            ],
        )
        mcon.commit()

    ov = audit_cross_overlap_ro(atlas_db, mnem_db)
    assert ov["synced_content_matches"] == 2
    assert ov["internal_mnemosyne_duplicates"] == 1
    assert ov["atlas_internal_duplicates"] == 1
    assert ov["redundant_duplicate_count"] == 2

    st = audit_atlas_state_ro(atlas_db, vec_db)
    parity = st["kv_vector_parity"]
    assert parity["available"] is True
    assert parity["matched_active"] == 3
    assert parity["missing_in_vector"] == 0
    assert parity["orphan_in_vector"] == 0

    # Trajectories tensor geometry with 1 dead dim & 2 sessions
    rng = np.random.default_rng(7)
    vecs = np.column_stack([
        rng.normal(0.0, 2.0, 20),
        rng.normal(0.0, 0.5, 20),
        rng.normal(0.0, 0.1, 20),
        np.ones(20) * 3.14,  # dead dim (std == 0)
    ]).astype(np.float32)
    t_arr = pa.FixedShapeTensorArray.from_numpy_ndarray(vecs)
    traj_tbl = pa.table({
        "session_id": pa.array(["s1"] * 10 + ["s2"] * 10),
        "state_vec": t_arr,
    })
    pq.write_table(traj_tbl, tmp_path / "trajectories.parquet")

    traj = audit_trajectories_parquet_ro(tmp_path)
    assert traj["available"] is True
    geom = traj["tensor_geometry"]
    assert geom["shape"] == [20, 4]
    assert geom["dead_dims"] == 1
    assert len(geom["top5_eigenvalues"]) == 4
    assert geom["condition_number"] is None or geom["condition_number"] > 100.0
    assert geom["n_sessions"] == 2

    # AR(1) triggers block bootstrap; i.i.d. stays iid
    ar = np.empty(80, dtype=np.float64)
    eps = rng.normal(0.0, 0.2, 80)
    ar[0] = eps[0]
    for i in range(1, 80):
        ar[i] = 0.88 * ar[i - 1] + eps[i]
    boot_ar = _bootstrap_quantiles(ar, n_boot=120, seed=1)
    assert boot_ar["bootstrap_mode"] == "block"
    assert boot_ar["block_len"] > 1

    iid = rng.normal(0.0, 1.0, 80)
    boot_iid = _bootstrap_quantiles(iid, n_boot=120, seed=1)
    assert boot_iid["bootstrap_mode"] == "iid"

    # Cliff's delta via stats_core preserves direction: B < A -> negative
    diff_res = diff_cross_telemetry_reports(
        {"raw_samples": {"recall_latency_ms": [20.0, 22.0, 24.0, 25.0]}},
        {"raw_samples": {"recall_latency_ms": [5.0, 6.0, 7.0, 8.0]}},
    )
    assert diff_res["metrics"]["recall_latency_ms"]["cliffs_delta"] == pytest.approx(-1.0)


def test_w1_causal_sleep_non_overlapping_its_and_ladybug_predicate_audit(tmp_path: Path) -> None:
    """Close sleep cycles cap ITS windows to <=0.45*gap with 0 tick overlap; Ladybug audit captures dirty predicates."""
    from atlas_ds.causal_sleep import _audit_ladybug_ro, _tick_window_its

    try:
        import ladybug as lb
    except ImportError:
        import real_ladybug as lb

    tick_epochs = np.arange(80.0, 141.0, 1.0)
    st = pl.DataFrame({
        "epoch_s": tick_epochs,
        "free_energy_nats": np.linspace(2.0, 1.0, tick_epochs.size),
    })
    slp = pl.DataFrame({"epoch_s": [100.0, 120.0]})

    its = _tick_window_its(st, slp, window_s=300.0)
    assert its["overlap_tick_count"] == 0
    # Gap between 100 and 120 is 20s -> max half-window 9s -> cycle 0 post <= 109, cycle 1 pre >= 111
    fe = its["metrics"]["free_energy_nats"]
    assert fe["pre_n"] <= 30 and fe["post_n"] <= 30

    lb_dir = tmp_path / "lb"
    db = lb.Database(str(lb_dir))
    conn = lb.Connection(db)
    conn.execute("CREATE NODE TABLE Entity(name STRING, PRIMARY KEY(name))")
    conn.execute("CREATE NODE TABLE Passage(passage_id STRING, source_key STRING, text STRING, PRIMARY KEY(passage_id))")
    conn.execute("CREATE REL TABLE RELATION(FROM Entity TO Entity, predicate STRING, confidence DOUBLE)")
    conn.execute("CREATE REL TABLE CONTAINS(FROM Passage TO Entity)")
    conn.execute("CREATE REL TABLE SYNONYM(FROM Entity TO Entity)")
    conn.execute("CREATE REL TABLE FALSIFIED(FROM Entity TO Entity)")
    conn.execute("CREATE (:Entity {name: 'a'})")
    conn.execute("CREATE (:Entity {name: 'b'})")
    conn.execute("MATCH (x:Entity {name: 'a'}), (y:Entity {name: 'b'}) CREATE (x)-[:RELATION {predicate: 'depends_on', confidence: 0.9}]->(y)")
    conn.execute("MATCH (x:Entity {name: 'a'}), (y:Entity {name: 'b'}) CREATE (x)-[:RELATION {predicate: 'bad\npred\t1', confidence: 0.5}]->(y)")
    conn.close()
    db.close()

    res = _audit_ladybug_ro(lb_dir)
    assert res["dirty_predicate_count"] == 1
    preds = {item["predicate"]: item["count"] for item in res["top_predicates"]}
    assert preds["depends_on"] == 1


def test_w1_memory_map_single_query_json_meta_and_no_zero_vector_padding(tmp_path: Path) -> None:
    """load_atlas_kv_rows_ro uses 1 SELECT and parses JSON metadata; load_us_vectors_or_fallback never returns zero vectors."""
    from atlas_ds.memory_map import load_atlas_kv_rows_ro, load_us_vectors_or_fallback

    atlas_db = tmp_path / "atlas.db"
    vec_dir = tmp_path / "qdrant"
    vec_dir.mkdir(parents=True)
    vec_db = vec_dir / "metadata.sqlite"

    with contextlib.closing(sqlite3.connect(atlas_db)) as con:
        con.execute(
            "CREATE TABLE state_variables (key TEXT PRIMARY KEY, value TEXT, epistemic_status TEXT, metadata TEXT)"
        )
        con.executemany(
            "INSERT INTO state_variables VALUES (?, ?, ?, ?)",
            [
                ("fact:a", "Alpha knowledge", "active", json.dumps({"origin": "user"})),
                ("fact:b", "Beta knowledge", "active", json.dumps({"is_superseded": True})),
                ("fact:c", "Gamma knowledge", "active", "{}"),
                ("fact:d", "Delta knowledge", "active", "{}"),
            ],
        )
        con.commit()

    real_connect = sqlite3.connect
    select_queries: list[str] = []

    def traced_connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        con = real_connect(*args, **kwargs)
        con.set_trace_callback(lambda sql: select_queries.append(sql) if "state_variables" in sql and "SELECT" in sql.upper() else None)
        return con

    old_connect = sqlite3.connect
    sqlite3.connect = traced_connect  # type: ignore[assignment]
    try:
        kv_rows = load_atlas_kv_rows_ro(atlas_db)
    finally:
        sqlite3.connect = old_connect  # type: ignore[assignment]
    assert len(select_queries) == 1, f"Expected single SELECT without N+1, got {select_queries}"
    keys = [r["key"] for r in kv_rows]
    assert "fact:a" in keys and "fact:c" in keys and "fact:d" in keys
    assert "fact:b" not in keys

    v0 = np.array([1.0, 0.0, 0.0, 0.0] * 8, dtype=np.float32)
    v2 = np.array([0.0, 1.0, 0.0, 0.0] * 8, dtype=np.float32)
    with contextlib.closing(sqlite3.connect(vec_db)) as vcon:
        vcon.execute("CREATE TABLE vector_payloads (id INTEGER PRIMARY KEY, key TEXT UNIQUE, vector BLOB)")
        vcon.execute("INSERT INTO vector_payloads VALUES (1, 'fact:a', ?)", (v0.tobytes(),))
        vcon.execute("INSERT INTO vector_payloads VALUES (2, 'fact:c', ?)", (v2.tobytes(),))
        vcon.commit()

    rows_input = [
        {"key": "fact:a", "text": "Alpha knowledge"},
        {"key": "fact:missing1", "text": "Missing vector"},
        {"key": "fact:c", "text": "Gamma knowledge"},
        {"key": "fact:missing2", "text": "Missing vector 2"},
    ]
    mat, src = load_us_vectors_or_fallback(rows_input, usearch_dir=tmp_path)
    assert src.startswith("usearch_sqlite_")
    assert mat.shape == (2, 32)
    assert np.all(np.linalg.norm(mat, axis=1) > 0.9)

    mat2, kept_idx, src2 = load_us_vectors_or_fallback(rows_input, usearch_dir=tmp_path, return_indices=True)
    assert kept_idx == [0, 2]
    assert mat2.shape == (2, 32)
    assert src2 == src
