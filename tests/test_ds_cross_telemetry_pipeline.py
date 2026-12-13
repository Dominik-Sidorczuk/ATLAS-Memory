"""Behavioral tests for Read-Only Cross-Telemetry ATLAS <-> Mnemosyne DS & EDA pipeline (0 mocks, 0 PII)."""

from __future__ import annotations

import contextlib
import importlib.util
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.ipc as pa_ipc
import pyarrow.parquet as pq

from atlas_memory.telemetry.arrow_ring import TABLE_SPECS, build_arrow_schema

REPO_ROOT = Path(__file__).resolve().parents[1]
CLI_PATH = REPO_ROOT / "scripts" / "atlas_ds_cli.py"


def _seed_databases(root: Path) -> tuple[Path, Path, Path]:
    atlas_dir = root / "atlas"
    qdrant_dir = atlas_dir / "qdrant"
    mnem_dir = root / "mnemosyne" / "data"
    qdrant_dir.mkdir(parents=True, exist_ok=True)
    mnem_dir.mkdir(parents=True, exist_ok=True)

    atlas_db = atlas_dir / "atlas.db"
    vec_db = qdrant_dir / "metadata.sqlite"
    mnem_db = mnem_dir / "mnemosyne.db"

    with contextlib.closing(sqlite3.connect(atlas_db)) as con:
        con.execute(
            """
            CREATE TABLE state_variables (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                confidence REAL NOT NULL,
                timestamp REAL NOT NULL,
                metadata TEXT,
                epistemic_status TEXT DEFAULT 'active'
            )
            """
        )
        rows = [
            ("hermes:memory_md:coral_care", "Coral tank prefers salinity 1.025 PSU.", 0.95, 1796120001.0, "{}", "active"),
            ("hermes:user_md:pref_lang", "User prefers concise technical answers.", 0.90, 1796120002.0, "{}", "active"),
            ("mnemosyne:fact:f1", "Aquarium heater target is 25 Celsius", 0.88, 1796120003.0, "{}", "active"),
            ("fact:rodi:filter", "RODI resin cartridge replaced on cycle 4", 0.82, 1796120004.0, "{}", "NEEDS_REVERIFICATION"),
            ("module:pump:flow", "Return pump flow nominal at 2000 L/h", 0.85, 1796120005.0, "{}", "suspended"),
            ("sense:sensor:no3", "Nitrate probe needs calibration", 0.78, 1796120006.0, "{}", "active"),
        ]
        con.executemany("INSERT INTO state_variables VALUES (?, ?, ?, ?, ?, ?)", rows)
        con.commit()

    with contextlib.closing(sqlite3.connect(vec_db)) as vcon:
        vcon.execute("CREATE TABLE vector_payloads (id INTEGER PRIMARY KEY, key TEXT UNIQUE, payload TEXT, vector BLOB)")
        vrows = [
            (1, "hermes:memory_md:coral_care", "Coral tank prefers salinity 1.025 PSU.", b"\x00" * 8),
            (2, "hermes:user_md:pref_lang", "User prefers concise technical answers.", b"\x00" * 8),
            (3, "mnemosyne:fact:f1", "Aquarium heater target is 25 Celsius", b"\x00" * 8),
            (4, "fact:orphan_deleted", "Orphan vector key", b"\x00" * 8),
        ]
        vcon.executemany("INSERT INTO vector_payloads VALUES (?, ?, ?, ?)", vrows)
        vcon.commit()

    with contextlib.closing(sqlite3.connect(mnem_db)) as mcon:
        mcon.execute(
            """
            CREATE TABLE facts (
                fact_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                subject TEXT NOT NULL,
                predicate TEXT NOT NULL,
                object TEXT NOT NULL,
                confidence REAL DEFAULT 1.0
            )
            """
        )
        mcon.execute("CREATE TABLE gists (id TEXT PRIMARY KEY, content TEXT NOT NULL)")
        mcon.execute("CREATE TABLE working_memory (id TEXT PRIMARY KEY, content TEXT NOT NULL)")
        mcon.execute("CREATE TABLE episodes (id TEXT PRIMARY KEY, content TEXT NOT NULL)")
        mcon.executemany(
            "INSERT INTO facts VALUES (?, ?, ?, ?, ?, ?)",
            [
                ("f1", "s1", "Aquarium", "heater target", "is 25 Celsius", 0.9),
                ("f2", "s1", "Skimmer", "cup", "cleaned weekly", 0.85),
            ],
        )
        mcon.execute("INSERT INTO gists VALUES ('g1', 'Coral tank prefers salinity 1.025 PSU.')")
        mcon.execute("INSERT INTO working_memory VALUES ('w1', 'Pending water change scheduled for Sunday.')")
        mcon.execute("INSERT INTO episodes VALUES ('e1', 'Completed pump maintenance inspection.')")
        mcon.commit()

    return atlas_db, vec_db, mnem_db


def _build_table(
    name: str,
    n_rows: int,
    seed: int,
    *,
    latency_shift_ms: float = 0.0,
    score_shift: float = 0.0,
    seq_start: int = 1,
) -> pa.Table:
    rng = np.random.default_rng(seed)
    spec = TABLE_SPECS[name]
    schema = build_arrow_schema(spec)
    seqs = np.arange(seq_start, seq_start + n_rows, dtype=np.int64)
    epochs = 1796120000.0 + seqs.astype(np.float64) * 0.5
    cols: dict[str, pa.Array] = {}

    for col_name, kind, default in spec:
        if col_name == "seq_id":
            arr: Any = seqs
        elif col_name == "pid":
            arr = np.full(n_rows, 4242, dtype=np.int32)
        elif col_name == "epoch_s":
            arr = epochs
        elif col_name == "mono_ns":
            arr = (epochs * 1e9).astype(np.int64)
        elif col_name == "cid" and kind == "u64":
            arr = seqs.astype(np.uint64) + 500
        elif col_name == "cid":
            arr = [f"cid_{int(s)}" for s in seqs]
        elif col_name == "eid":
            arr = [f"eid_{int(s)}" for s in seqs]
        elif col_name == "outcome":
            arr = np.where((seqs % 4) == 0, 3, 2).astype(np.uint8)
        elif col_name == "decision":
            arr = np.where((seqs % 4) == 0, 2, 1).astype(np.uint8)
        elif col_name == "latency_ms":
            base = 22.0 if name == "ops_recall" else (14.0 if name == "ops_write" else 40.0)
            arr = np.clip(base + latency_shift_ms + rng.normal(0.0, 2.5, n_rows), 0.5, 500.0).astype(np.float32)
        elif col_name == "what_if_latency_ms":
            arr = np.clip(18.0 + latency_shift_ms + rng.normal(0.0, 2.0, n_rows), 1.0, 400.0).astype(np.float32)
        elif col_name == "span_gather_ms":
            arr = np.clip(9.5 + rng.uniform(0.5, 2.5, n_rows), 0.2, 80.0).astype(np.float32)
        elif col_name == "span_bm25_ms":
            arr = np.clip(1.2 + rng.uniform(0.1, 0.8, n_rows), 0.05, 40.0).astype(np.float32)
        elif col_name.startswith("span_"):
            arr = np.clip(rng.uniform(0.2, 1.8, n_rows), 0.05, 40.0).astype(np.float32)
        elif col_name == "ch_kv":
            arr = np.full(n_rows, 3, dtype=np.int32)
        elif col_name == "ch_vec":
            arr = np.full(n_rows, 5, dtype=np.int32)
        elif col_name == "ch_graph":
            arr = np.full(n_rows, 2, dtype=np.int32)
        elif col_name == "ch_hot":
            arr = np.full(n_rows, 1, dtype=np.int32)
        elif col_name == "gate_top_score":
            base_s = np.where((seqs % 4) == 0, 0.28, 0.72) + score_shift
            arr = np.clip(base_s + rng.normal(0.0, 0.05, n_rows), 0.01, 0.99).astype(np.float32)
        elif col_name == "gate_threshold":
            arr = np.full(n_rows, 0.45, dtype=np.float32)
        elif col_name == "gate_reason" and name == "ops_recall":
            arr = ["mnemosyne_fallback" if (int(s) % 3 == 0) else "admitted" for s in seqs]
        elif col_name == "free_energy_nats":
            arr = np.clip(0.45 + (0.08 if score_shift < 0 else -0.08) + rng.normal(0.0, 0.03, n_rows), 0.02, 2.0).astype(np.float32)
        elif col_name == "jepa_divergence":
            arr = np.clip(0.30 + rng.normal(0.0, 0.04, n_rows), 0.01, 2.0).astype(np.float32)
        elif col_name == "ttt_step_energy":
            arr = np.clip(0.15 + rng.normal(0.0, 0.02, n_rows), 0.001, 2.0).astype(np.float32)
        elif col_name == "records_analyzed":
            arr = np.full(n_rows, 12, dtype=np.uint32)
        elif col_name == "records_consolidated":
            arr = np.full(n_rows, 4, dtype=np.uint32)
        elif col_name == "sops_newly_baked":
            arr = np.full(n_rows, 1, dtype=np.int32)
        elif col_name == "notears_edges":
            arr = np.full(n_rows, 3, dtype=np.int32)
        elif col_name == "method" and name == "ops_rpc" and kind in ("str", "dict_str", "utf8"):
            arr = ["task_feedback" if (int(s) % 2 == 0) else "mnemosyne_sync" for s in seqs]
        elif col_name == "detail" and name == "module_events" and kind in ("str", "dict_str", "utf8"):
            arr = ["mnemosyne candidate=1" if (int(s) % 3 == 0) else "atlas_native" for s in seqs]
        elif kind == "bool":
            arr = (seqs % 2) == 0
        elif kind in ("str", "dict_str", "utf8"):
            arr = [str(default) for _ in range(n_rows)]
        else:
            np_dt = {
                "i64": np.int64,
                "i32": np.int32,
                "u64": np.uint64,
                "u32": np.uint32,
                "u16": np.uint16,
                "u8": np.uint8,
                "f64": np.float64,
                "f32": np.float32,
            }[kind]
            arr = np.full(n_rows, default, dtype=np_dt)
        field = schema.field(col_name)
        cols[col_name] = pa.array(arr, type=field.type)
    return pa.Table.from_pydict(cols, schema=schema)


def _write_telemetry_tree(
    tel_dir: Path,
    *,
    seed: int,
    n_rows: int = 40,
    latency_shift_ms: float = 0.0,
    score_shift: float = 0.0,
    include_wal_tensor: bool = True,
) -> None:
    pq_root = tel_dir / "parquet"
    wal_dir = tel_dir / "wal"
    wal_dir.mkdir(parents=True, exist_ok=True)
    for tbl_name in ("state_ticks", "ops_recall", "ops_write", "ops_sleep", "ops_system2", "ops_rpc", "module_events"):
        tbl = _build_table(tbl_name, n_rows if tbl_name != "ops_sleep" else 6, seed, latency_shift_ms=latency_shift_ms, score_shift=score_shift)
        t_dir = pq_root / tbl_name
        t_dir.mkdir(parents=True, exist_ok=True)
        pq.write_table(tbl, t_dir / "part_000.parquet")

    if include_wal_tensor:
        base_st = _build_table(
            "state_ticks",
            8,
            seed + 99,
            latency_shift_ms=latency_shift_ms,
            score_shift=score_shift,
            seq_start=n_rows + 1,
        )
        vecs = np.arange(32, dtype=np.float32).reshape(8, 4)
        tensor_arr = pa.FixedShapeTensorArray.from_numpy_ndarray(vecs)
        wal_tbl = base_st.append_column(pa.field("latent_vec", tensor_arr.type), tensor_arr)
        with pa_ipc.new_stream(wal_dir / "state_ticks_001.arrows", wal_tbl.schema) as writer:
            writer.write_table(wal_tbl)


def test_ds_t1_strict_readonly_chmod_0444(tmp_path: Path) -> None:
    """DS-T1: With chmod 0444 DB files & 0555 parent dirs, DS pipeline creates 0 WAL/SHM files and exits 0."""
    atlas_db, vec_db, mnem_db = _seed_databases(tmp_path / "ro_root")
    tel_dir = tmp_path / "telemetry"
    out_dir = tmp_path / "ds_out"
    _write_telemetry_tree(tel_dir, seed=7, n_rows=32)

    ro_files = [atlas_db, vec_db, mnem_db]
    ro_dirs = [atlas_db.parent, vec_db.parent, mnem_db.parent]
    for fp in ro_files:
        os.chmod(fp, 0o444)
    for dp in ro_dirs:
        os.chmod(dp, 0o555)

    try:
        proc = subprocess.run(
            [
                sys.executable,
                str(CLI_PATH),
                "run",
                "--metrics-path",
                str(tel_dir),
                "--db",
                str(atlas_db),
                "--vec-db",
                str(vec_db),
                "--mnemosyne-db",
                str(mnem_db),
                "--out-dir",
                str(out_dir),
                "--no-plots",
                "--overwrite",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert proc.returncode == 0, f"RO DS run failed ({proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        for dbp in ro_files:
            assert not dbp.with_name(dbp.name + "-wal").exists(), f"WAL created on RO DB {dbp}"
            assert not dbp.with_name(dbp.name + "-shm").exists(), f"SHM created on RO DB {dbp}"

        rep = json.loads((out_dir / "ds_report.json").read_text(encoding="utf-8"))
        assert rep["status"] == "ok"
        assert rep["atlas_state"]["available"] is True
        assert rep["mnemosyne_state"]["available"] is True
        assert (out_dir / "ds_report.md").is_file() and (out_dir / "ds_report.md").stat().st_size > 200
    finally:
        for dp in ro_dirs:
            os.chmod(dp, 0o755)
        for fp in ro_files:
            os.chmod(fp, 0o644)


def test_ds_t2_cross_telemetry_bootstrap_cliffs_delta_and_fdr(tmp_path: Path) -> None:
    """DS-T2: Verifies Arrow fixed_shape_tensor ingestion, Mnemosyne attribution, overlap, CI95, and diff U/Cliff/FDR."""
    atlas_db, vec_db, mnem_db = _seed_databases(tmp_path / "db_root")

    tel_a = tmp_path / "tel_a"
    tel_b = tmp_path / "tel_b"
    out_a = tmp_path / "out_a"
    out_b = tmp_path / "out_b"
    diff_json = tmp_path / "diff.json"
    diff_md = tmp_path / "diff.md"

    _write_telemetry_tree(tel_a, seed=11, n_rows=48, latency_shift_ms=25.0, score_shift=-0.10, include_wal_tensor=True)
    _write_telemetry_tree(tel_b, seed=22, n_rows=48, latency_shift_ms=-6.0, score_shift=0.12, include_wal_tensor=True)

    for tel_p, out_p in ((tel_a, out_a), (tel_b, out_b)):
        proc = subprocess.run(
            [
                sys.executable,
                str(CLI_PATH),
                "run",
                "--metrics-path",
                str(tel_p),
                "--db",
                str(atlas_db),
                "--vec-db",
                str(vec_db),
                "--mnemosyne-db",
                str(mnem_db),
                "--out-dir",
                str(out_p),
                "--no-plots",
                "--overwrite",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert proc.returncode == 0, f"run failed:\n{proc.stdout}\n{proc.stderr}"

    rep_a = json.loads((out_a / "ds_report.json").read_text(encoding="utf-8"))
    rep_b = json.loads((out_b / "ds_report.json").read_text(encoding="utf-8"))

    # WAL state_ticks (8 rows) + Parquet state_ticks (48 rows) = 56 rows proves fixed_shape_tensor WAL ingestion
    assert rep_b["telemetry_tables"]["state_ticks"] == 56
    assert rep_b["atlas_state"]["prefix_distribution"]["hermes:memory_md:"] == 1
    assert rep_b["atlas_state"]["epistemic_status_distribution"]["NEEDS_REVERIFICATION"] == 1
    assert rep_b["atlas_state"]["kv_vector_parity"]["orphan_in_vector"] == 1
    assert rep_b["mnemosyne_state"]["canonical_counts"]["facts"] == 2
    assert rep_b["mnemosyne_state"]["canonical_counts"]["gists"] == 1
    assert rep_b["mnemosyne_state"]["canonical_counts"]["working_memory"] == 1
    assert rep_b["mnemosyne_state"]["canonical_counts"]["episodes"] == 1

    attr = rep_b["cross_attribution"]
    assert attr["mnemosyne_assisted"]["count"] > 0
    assert attr["atlas_native"]["count"] > 0
    assert attr["channel_candidate_totals"]["graph"] == 96

    ov = rep_b["cross_overlap"]
    assert ov["exact_content_overlap"] >= 2
    assert ov["unsynced_in_atlas"] >= 2

    rec_ci = rep_b["latency_bootstrap_ci"]["recall"]
    assert rec_ci["n"] == 48
    assert rec_ci["ci_95"]["p50"][0] <= rec_ci["p50"] <= rec_ci["ci_95"]["p50"][1]
    assert rep_b["hot_path_spans"]["bottleneck_span"] == "gather"

    # Cross-epoch statistical diff
    diff_proc = subprocess.run(
        [
            sys.executable,
            str(CLI_PATH),
            "diff",
            str(out_a / "ds_contract.json"),
            str(out_b / "ds_contract.json"),
            "--out",
            str(diff_md),
            "--json-out",
            str(diff_json),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert diff_proc.returncode == 0, f"diff failed:\n{diff_proc.stdout}\n{diff_proc.stderr}"
    diff_obj = json.loads(diff_json.read_text(encoding="utf-8"))
    ct_diff = diff_obj["cross_telemetry_diff"]
    assert ct_diff["fdr_method"] == "benjamini_hochberg"
    assert ct_diff["metrics"]["recall_latency_ms"]["verdict"] == "IMPROVED"
    assert ct_diff["metrics"]["recall_latency_ms"]["significant_fdr"] is True
    assert ct_diff["metrics"]["recall_latency_ms"]["cliffs_delta"] < -0.5
    assert "Mann-Whitney U" in diff_md.read_text(encoding="utf-8")
    assert rep_a["data_status"] == "populated"


def test_ds_t3_graceful_cold_start_empty_telemetry(tmp_path: Path) -> None:
    """DS-T3: Missing/empty Day-0 telemetry produces clean `data_status='empty_window'` report."""
    missing_tel = tmp_path / "missing_telemetry"
    out_dir = tmp_path / "cold_out"
    proc = subprocess.run(
        [
            sys.executable,
            str(CLI_PATH),
            "run",
            "--metrics-path",
            str(missing_tel),
            "--db",
            str(tmp_path / "no_atlas.db"),
            "--vec-db",
            str(tmp_path / "no_vec.sqlite"),
            "--mnemosyne-db",
            str(tmp_path / "no_mnem.db"),
            "--out-dir",
            str(out_dir),
            "--no-plots",
            "--overwrite",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"Cold start DS run crashed:\n{proc.stdout}\n{proc.stderr}"
    rep = json.loads((out_dir / "ds_report.json").read_text(encoding="utf-8"))
    assert rep["status"] == "ok"
    assert rep["data_status"] == "empty_window"
    assert rep["total_telemetry_rows"] == 0


def test_ds_t4_eda_plots_generated_when_matplotlib_available(tmp_path: Path) -> None:
    """DS-T4: Renders all 4 300-DPI PNG EDA plots (> 5 KB each) cleanly in `eda` environment."""
    atlas_db, vec_db, mnem_db = _seed_databases(tmp_path / "db_root")
    tel_dir = tmp_path / "telemetry"
    out_dir = tmp_path / "eda_out"
    _write_telemetry_tree(tel_dir, seed=33, n_rows=36)

    proc = subprocess.run(
        [
            sys.executable,
            str(CLI_PATH),
            "run",
            "--metrics-path",
            str(tel_dir),
            "--db",
            str(atlas_db),
            "--vec-db",
            str(vec_db),
            "--mnemosyne-db",
            str(mnem_db),
            "--out-dir",
            str(out_dir),
            "--overwrite",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=45,
        check=False,
    )
    assert proc.returncode == 0, f"EDA plot run failed:\n{proc.stdout}\n{proc.stderr}"

    has_mpl = importlib.util.find_spec("matplotlib") is not None
    expected = (
        "01_latency_ecdf_and_spans.png",
        "02_mnemosyne_vs_atlas_attribution.png",
        "03_cognitive_homeostasis_timeseries.png",
        "04_calibration_and_sleep_yield.png",
    )
    rep = json.loads((out_dir / "ds_report.json").read_text(encoding="utf-8"))
    if has_mpl:
        assert rep["eda_plots"]["available"] is True
        for name in expected:
            p = out_dir / name
            assert p.is_file(), f"Missing EDA plot: {p}"
            assert p.stat().st_size > 5120, f"EDA plot too small ({p.stat().st_size} B): {p}"
    else:
        assert rep["eda_plots"]["available"] is False
