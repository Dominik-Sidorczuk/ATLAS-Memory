"""RED -> GREEN verification suite for SOTA Hardening of `scripts/atlas_ds/` (Parts 1-4)."""

from __future__ import annotations

import contextlib
import json
import os
import sqlite3
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.ipc as pa_ipc
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def test_h1_jepa_calibration_paired_bootstrap_theil_sen_and_psi() -> None:
    """H1: Verifies math & statistics hardening (JEPA, paired bootstrap, discrete MI, unified OLS/HAC, PSI)."""
    from atlas_ds.agi_eval import evaluate_calibration_and_gate, evaluate_jepa_world_model
    from atlas_ds.causal_sleep import _paired_coherence_eval
    from atlas_ds.stats_core import block_bootstrap_theil_sen, psi_detailed

    # 1. JEPA separates dist_lag1_mae stability metric from cosine quality floor (no 1 - |Δdist| baseline)
    st_jepa = pl.DataFrame(
        {
            "pid": [1] * 20,
            "seq_id": list(range(1, 21)),
            "jepa_cosine_dist": [0.25 + 0.01 * (i % 3) for i in range(20)],
            "jepa_divergence": [0.05] * 20,
        }
    )
    jepa_res = evaluate_jepa_world_model(st_jepa, pl.DataFrame())
    assert "dist_lag1_mae" in jepa_res and jepa_res["dist_lag1_mae"] is not None
    assert "persistence_baseline_score" not in jepa_res
    assert jepa_res["beats_quality_floor"] is True

    # 2. _paired_coherence_eval uses paired bootstrap preserving sleep-cycle pairing
    slp = pl.DataFrame(
        {
            "coh_l0_l1_before": [0.20, 0.35, 0.50, 0.65, 0.80, 0.40],
            "coh_l0_l1_after": [0.30, 0.45, 0.60, 0.75, 0.90, 0.50],
        }
    )
    coh_res = _paired_coherence_eval(slp, "coh_l0_l1_before", "coh_l0_l1_after", seed=42)
    assert coh_res["n"] == 6
    assert coh_res["bootstrap_diff"]["paired"] is True
    assert abs(coh_res["bootstrap_diff"]["ci_low"] - 0.10) < 1e-6
    assert abs(coh_res["bootstrap_diff"]["ci_high"] - 0.10) < 1e-6

    # 3. evaluate_calibration_and_gate splits gate_consistency vs external_truth and uses discrete MI
    rec = pl.DataFrame(
        {
            "outcome": [2, 2, 2, 3, 2, 3, 2, 2, 3, 2, 2, 3],
            "gate_top_score": [0.85, 0.78, 0.91, 0.22, 0.80, 0.19, 0.88, 0.76, 0.25, 0.92, 0.71, 0.30],
            "gate_threshold": [0.45] * 12,
        }
    )
    cal = evaluate_calibration_and_gate(rec, pl.DataFrame())
    assert "gate_consistency" in cal and "external_truth" in cal
    assert cal["external_truth"]["available"] is False
    assert cal["gate_mi_estimator"] == "mutual_info_classif_discrete"
    assert cal["gate_mi_nats"] is not None and cal["gate_mi_nats"] >= 0.0

    # 4. block_bootstrap_theil_sen uses a single consistent OLS+HAC estimator (point == center of residuals)
    rng = np.random.default_rng(7)
    t = np.arange(40, dtype=np.float64)
    x = 2.0 + 0.5 * t + rng.normal(0.0, 0.2, size=40)
    trend = block_bootstrap_theil_sen(x, t, n_boot=200, seed=7)
    assert trend.get("estimator") == "ols_block_bootstrap_hac"
    assert trend["ci_low"] < trend["slope"] < trend["ci_high"]

    # 5. psi_detailed always renormalizes to sum 1.0 and exposes empty_bin_clipped
    a = np.linspace(0.0, 1.0, 50)
    b = np.linspace(0.8, 1.8, 50)
    p_info = psi_detailed(a, b, bins=10)
    assert p_info["empty_bin_clipped"] is True
    assert p_info["psi"] > 0.5


def test_h2_plots_contract_joins_and_spans(tmp_path: Path) -> None:
    """H2: Verifies fig2 pid/seq_id join, fig3 paired null filter, fig4 sleep spans+annotations, fig5 var_a/var_b."""
    import matplotlib.pyplot as plt
    from atlas_ds.visuals import _plot_fig2, _plot_fig3, _plot_fig4, _plot_fig5, _plot_fig6

    captured_labels: list[str] = []
    orig_barh = plt.Axes.barh

    def _spy_barh(self, y, width, *args, **kwargs):
        return orig_barh(self, y, width, *args, **kwargs)

    st = pl.DataFrame(
        {
            "pid": [1] * 12,
            "seq_id": list(range(101, 113)),
            "u_epist_nats": [0.1 * i for i in range(12)],
            "free_energy_nats": [0.4 + 0.02 * i for i in range(12)],
            "effective_rank": [8.0 + 0.1 * i for i in range(12)],
            "jepa_cosine_dist": [0.2 + 0.01 * i for i in range(12)],
            "coh_l0_l1": [0.6] * 12,
        }
    )
    # Different row count from st (8 vs 12) + matching pid/seq_id on subset
    rec = pl.DataFrame(
        {
            "pid": [1] * 8,
            "seq_id": list(range(101, 109)),
            "outcome": [2, 2, 3, 2, 2, 3, 2, 2],
            "gate_top_score": [0.8, 0.7, 0.3, 0.9, 0.85, 0.2, 0.75, 0.88],
            "gate_threshold": [0.45] * 8,
            "mcts_simulations": [16, 32, 64, 128, 32, 64, 96, 128],
            "span_gather_ms": [2.0, 3.0, 4.0, 2.5, 3.5, 4.5, 3.0, 2.0],
            "onnx_q_cache_hit": [True, True, True, True, False, False, False, False],
            "latency_ms": [2.0, 2.5, 3.0, 95.0, 12.0, 14.0, 18.0, 250.0],
        }
    )
    slp = pl.DataFrame(
        {
            "coh_l0_l1_before": [0.5, None, 0.6, 0.65],
            "coh_l0_l1_after": [0.6, 0.7, None, 0.75],
            "coh_l1_l2_before": [0.4, 0.5, None, 0.55],
            "coh_l1_l2_after": [0.5, None, 0.6, 0.65],
            "span_rem2_ms": [120.0, 145.0, 110.0, 130.0],
        }
    )
    contract = {
        "dependence_drift": {
            "top_dcor_pairs": [{"var_a": "free_energy_nats", "var_b": "effective_rank", "dcor": 0.77}],
        }
    }

    orig_yticks = plt.Axes.set_yticks

    def _spy_yticks(self, ticks, labels=None, *args, **kwargs):
        if labels is not None:
            captured_labels.extend(str(lbl) for lbl in labels)
        return orig_yticks(self, ticks, labels, *args, **kwargs)

    orig_ax_text = plt.Axes.text
    captured_texts: list[str] = []

    def _spy_text(self, x, y, s, *args, **kwargs):
        captured_texts.append(str(s))
        return orig_ax_text(self, x, y, s, *args, **kwargs)

    plt.Axes.set_yticks = _spy_yticks  # type: ignore[method-assign]
    plt.Axes.text = _spy_text  # type: ignore[method-assign]
    try:
        _plot_fig2(contract, rec, st, pl.DataFrame(), tmp_path / "fig2.png")
        _plot_fig3(contract, slp, tmp_path / "fig3.png")
        _plot_fig4(contract, rec, pl.DataFrame(), tmp_path / "fig4.png", slp=slp)
        _plot_fig5(contract, st, tmp_path / "fig5.png")
        _plot_fig6(contract, st, tmp_path / "fig6.png")
    finally:
        plt.Axes.set_yticks = orig_yticks  # type: ignore[method-assign]
        plt.Axes.text = orig_ax_text  # type: ignore[method-assign]

    assert all("? ~ ?" not in lbl for lbl in captured_labels), f"Detected '? ~ ?' label in fig5: {captured_labels}"
    assert any("free_energy_nats" in lbl and "effective_rank" in lbl for lbl in captured_labels), captured_labels
    assert any(lbl == "rem2" for lbl in captured_labels), f"Missing ops_sleep span_rem2_ms in fig4 labels: {captured_labels}"
    assert any("p95=" in t and "max=" in t for t in captured_texts), f"Missing p95/max outlier annotation in fig4: {captured_texts}"
    for fn in ("fig2.png", "fig3.png", "fig4.png", "fig5.png", "fig6.png"):
        assert (tmp_path / fn).is_file() and (tmp_path / fn).stat().st_size > 1000


def test_h3_loader_dedup_7_tables_and_report_contracts(tmp_path: Path) -> None:
    """H3: Verifies parquet+WAL dedup, 7/7 tables + ops_rpc SLA + appendix sections, and 3 report contract fixes."""
    from atlas_ds.causal_sleep import H3_FAIL_THRESHOLD, H3_WARN_THRESHOLD
    from atlas_ds.census import SLA_THRESHOLDS_MS, run_vectorized_census
    from atlas_ds.loader import load_telemetry_bundle
    from atlas_ds.report import _render_census_appendix_md, build_executive_scorecard_dict

    from atlas_memory.telemetry.arrow_ring import TABLE_SPECS, build_arrow_schema

    tel_dir = tmp_path / "telemetry"
    pq_dir = tel_dir / "parquet" / "ops_rpc"
    wal_dir = tel_dir / "wal"
    pq_dir.mkdir(parents=True)
    wal_dir.mkdir(parents=True)

    spec_rpc = TABLE_SPECS["ops_rpc"]
    schema_rpc = build_arrow_schema(spec_rpc)
    # seq_id=1..3 in parquet, overlapping seq_id=3..4 in WAL => deduplicated to 4 rows total (not 5!)
    for part_name, seqs, lats in (("pq", [1, 2, 3], [5.0, 10.0, 99.0]), ("wal", [3, 4], [12.0, 15.0])):
        cols = {}
        n = len(seqs)
        for col_name, kind, default in spec_rpc:
            if col_name == "seq_id":
                arr = seqs
            elif col_name == "pid":
                arr = [55] * n
            elif col_name == "epoch_s":
                arr = [1796120000.0 + s for s in seqs]
            elif col_name == "latency_ms":
                arr = lats
            elif kind in ("str", "dict_str", "utf8"):
                arr = [str(default)] * n
            else:
                arr = [default] * n
            cols[col_name] = pa.array(arr, type=schema_rpc.field(col_name).type)
        tbl = pa.Table.from_pydict(cols, schema=schema_rpc)
        if part_name == "pq":
            pq.write_table(tbl, pq_dir / "part_0.parquet")
        else:
            with pa_ipc.new_stream(wal_dir / "ops_rpc_001.arrows", tbl.schema) as w:
                w.write_table(tbl)

    bundle = load_telemetry_bundle(tel_dir, qualifying_min_events=1)
    assert bundle.table_counts["ops_rpc"] == 4, f"Expected 4 deduplicated ops_rpc rows, got {bundle.table_counts}"

    census = run_vectorized_census(bundle)
    assert "ops_rpc.latency_ms" not in SLA_THRESHOLDS_MS, "legacy mixed RPC SLA key must stay removed"
    assert "ops_rpc.all_latency_ms" in SLA_THRESHOLDS_MS
    assert "ops_rpc.all_latency_ms" in census["sla_checks"]
    assert census["sla_checks"]["ops_rpc.all_latency_ms"]["n"] == 4
    assert "missingness_by_event" in census and "constant_columns" in census

    # Verify the 3 contract fixes in report.py
    contract = {
        "meta": {"tables": bundle.table_counts},
        "census": census,
        "world_model_jepa": {"status": "PASS", "mean_cos": 0.85, "dist_lag1_mae": 0.04},
        "system2_z3_oed": {
            "status": "PASS",
            "oed_z3": {"smt_unsat_rate": 0.0125, "oed_closure_ratio": 0.75},
            "smt_unsat_triggered_count": 56,
        },
        "substrate_purity": {
            "status": "PASS",
            "h3_raw_chat_share": 0.02,
            "sqlite": {"n_active": 42},
        },
    }
    sc = build_executive_scorecard_dict(contract)
    ax4 = next(a for a in sc["axes"] if a["axis"].startswith("4."))
    ax8 = next(a for a in sc["axes"] if a["axis"].startswith("8."))
    assert "SMT_unsat=0.013" in ax4["evidence"], f"Expected smt_unsat_rate 0.0125 formatted as 0.013, got {ax4}"
    assert "56.000" not in ax4["evidence"]
    assert "active=42" in ax8["evidence"], f"Expected active=42 from sqlite.n_active, got {ax8}"

    # Verify unified H3 WARN/FAIL thresholds
    assert H3_WARN_THRESHOLD == 0.10 and H3_FAIL_THRESHOLD == 0.20
    c_warn = {**contract, "substrate_purity": {"status": "WARN", "h3_raw_chat_share": 0.12, "sqlite": {"n_active": 10}}}
    assert next(a for a in build_executive_scorecard_dict(c_warn)["axes"] if a["axis"].startswith("8."))["status"] == "WARN"

    appendix = _render_census_appendix_md(contract, bundle)
    assert "`ops_rpc`" in appendix and "`module_events`" in appendix
    assert "**Active Records:** `42`" in appendix
    for sec in ("Constant Columns", "Saturated Columns", "Empty Subspans", "Missingness"):
        assert sec in appendix, f"Missing census appendix section {sec}"


def test_h4_strict_ro_4_sqlite_dbs_ladybug_snapshot_mnemosyne_overlap_and_trajectories(tmp_path: Path) -> None:
    """H4: Verifies chmod 0444 across 4 SQLite DBs, LadybugDB snapshot RO, audit DB stats, normalized Mnemosyne overlap & trajectories.parquet."""
    try:
        import ladybug as lb
    except ImportError:
        import real_ladybug as lb
    from atlas_ds.causal_sleep import _audit_ladybug_ro, audit_substrate_ro
    from atlas_ds.cross_telemetry import (
        audit_audit_db_ro,
        audit_cross_overlap_ro,
        audit_trajectories_parquet_ro,
    )
    from atlas_ds.db_ro import is_active_kv_record

    atlas_dir = tmp_path / "atlas"
    qdrant_dir = atlas_dir / "qdrant"
    mnem_dir = tmp_path / "mnemosyne" / "data"
    lb_dir = atlas_dir / "ladybug"
    for d in (atlas_dir, qdrant_dir, mnem_dir):
        d.mkdir(parents=True, exist_ok=True)

    atlas_db = atlas_dir / "atlas.db"
    audit_db = atlas_dir / "atlas_audit.db"
    vec_db = qdrant_dir / "metadata.sqlite"
    mnem_db = mnem_dir / "mnemosyne.db"

    assert is_active_kv_record("hermes:wm:k1", "active", {}) is True
    assert is_active_kv_record("system:watermark:abc", "active", {}) is False
    assert is_active_kv_record("fact:old", "active", {"is_superseded": True}) is False
    assert is_active_kv_record("fact:susp", "suspended", {}) is False

    with contextlib.closing(sqlite3.connect(atlas_db)) as con:
        con.execute(
            "CREATE TABLE state_variables (key TEXT PRIMARY KEY, value TEXT NOT NULL, confidence REAL, timestamp REAL, metadata TEXT, epistemic_status TEXT DEFAULT 'active')"
        )
        con.executemany(
            "INSERT INTO state_variables VALUES (?, ?, ?, ?, ?, ?)",
            [
                ("mnemosyne:wm:akwarium:r1", json.dumps({"object": "Zasolenie wody wynosi 1.025 PSU."}), 0.9, 1.0, json.dumps({"origin": "mnemosyne_working_memory", "mnemosyne_id": "w1"}), "active"),
                ("mnemosyne:gist:koral:g1", "Koral miękki lubi umiarkowaną cyrkulację!", 0.9, 2.0, json.dumps({"origin": "mnemosyne_gists", "gist_id": "gist_1"}), "active"),
                ("system:watermark:v1", "123", 1.0, 3.0, "{}", "active"),
                ("fact:old_sup", "Stara wartość", 0.5, 4.0, json.dumps({"is_superseded": True}), "superseded"),
            ],
        )
        con.commit()

    with contextlib.closing(sqlite3.connect(audit_db)) as acon:
        acon.execute("CREATE TABLE state_audit_log (id INTEGER PRIMARY KEY, key TEXT, source_type TEXT, entry_hash TEXT)")
        acon.executemany(
            "INSERT INTO state_audit_log VALUES (?, ?, ?, ?)",
            [
                (1, "mnemosyne:wm:akwarium:r1", "mnemosyne_working_memory", "h1"),
                (2, "mnemosyne:wm:akwarium:r1", "mnemosyne_working_memory", "h2"),
                (3, "fact:old_sup", "user_explicit", "h3"),
            ],
        )
        acon.commit()

    with contextlib.closing(sqlite3.connect(vec_db)) as vcon:
        vcon.execute("CREATE TABLE vector_payloads (id INTEGER PRIMARY KEY, key TEXT UNIQUE, payload TEXT, vector BLOB)")
        vcon.execute("INSERT INTO vector_payloads VALUES (1, 'mnemosyne:wm:akwarium:r1', 'v', ?)", (b"\x00" * 16,))
        vcon.commit()

    with contextlib.closing(sqlite3.connect(mnem_db)) as mcon:
        mcon.execute("CREATE TABLE working_memory (id TEXT PRIMARY KEY, content TEXT NOT NULL)")
        mcon.execute("CREATE TABLE gists (id TEXT PRIMARY KEY, content TEXT NOT NULL)")
        mcon.execute("INSERT INTO working_memory VALUES ('w1', 'zasolenie wody wynosi 1 025 psu')")
        mcon.execute("INSERT INTO gists VALUES ('gist_1', 'Koral miekki lubi umiarkowana cyrkulacje')")
        mcon.execute("INSERT INTO working_memory VALUES ('w2', 'Niesynchronizowany rekord testowy')")
        mcon.commit()

    # Seed LadybugDB with full schema tables
    db = lb.Database(str(lb_dir))
    conn = lb.Connection(db)
    conn.execute("CREATE NODE TABLE Entity(name STRING, PRIMARY KEY(name))")
    conn.execute("CREATE NODE TABLE Passage(passage_id STRING, source_key STRING, text STRING, PRIMARY KEY(passage_id))")
    conn.execute("CREATE REL TABLE RELATION(FROM Entity TO Entity, predicate STRING, confidence DOUBLE)")
    conn.execute("CREATE REL TABLE CONTAINS(FROM Passage TO Entity)")
    conn.execute("CREATE REL TABLE SYNONYM(FROM Entity TO Entity)")
    conn.execute("CREATE REL TABLE FALSIFIED(FROM Entity TO Entity)")
    conn.execute("CREATE (:Entity {name: 'akwarium'})")
    conn.execute("CREATE (:Entity {name: 'koral'})")
    conn.execute("CREATE (:Passage {passage_id: 'p1', source_key: 'k1', text: 'test'})")
    conn.execute("MATCH (a:Entity {name: 'akwarium'}), (b:Entity {name: 'koral'}) CREATE (a)-[:RELATION {predicate: 'zawiera', confidence: 0.9}]->(b)")
    conn.close()
    db.close()

    # Seed trajectories.parquet with pa.fixed_shape_tensor column
    vecs = np.arange(16, dtype=np.float32).reshape(4, 4)
    tensor_arr = pa.FixedShapeTensorArray.from_numpy_ndarray(vecs)
    traj_tbl = pa.table({"seq_id": pa.array([1, 2, 3, 4], type=pa.int64()), "state_vec": tensor_arr})
    pq.write_table(traj_tbl, atlas_dir / "trajectories.parquet")

    # Lock down all 4 SQLite DBs & dirs with chmod 0444 / 0555
    ro_files = [atlas_db, audit_db, vec_db, mnem_db]
    ro_dirs = [atlas_dir, qdrant_dir, mnem_dir]
    for fp in ro_files:
        os.chmod(fp, 0o444)
    for dp in ro_dirs:
        os.chmod(dp, 0o555)

    try:
        sub = audit_substrate_ro(atlas_db, lb_dir)
        assert sub["sqlite"]["n_active"] == 2  # excludes watermark + superseded!

        lb_res = _audit_ladybug_ro(lb_dir)
        assert lb_res["available"] is True
        assert lb_res["used_snapshot"] is True
        assert lb_res["node_count"] == 2
        assert lb_res["passage_count"] == 1
        assert lb_res["edge_count"] == 1
        assert lb_res["contains_count"] == 0
        assert lb_res["synonym_count"] == 0
        assert lb_res["falsified_count"] == 0

        aud_res = audit_audit_db_ro(audit_db, kv_total=4)
        assert aud_res["available"] is True and aud_res["errors"] == []
        assert aud_res["total_audit_rows"] == 3
        assert aud_res["audit_kv_ratio"] == 0.75
        assert aud_res["top_overwritten_keys"][0]["key"] == "mnemosyne:wm:akwarium:r1"
        assert aud_res["source_type_distribution"]["mnemosyne_working_memory"] == 2

        ov = audit_cross_overlap_ro(atlas_db, mnem_db)
        assert ov["errors"] == []
        assert ov["exact_content_overlap"] >= 2, f"Expected >=2 normalized overlaps, got {ov}"
        assert ov["unsynced_in_atlas"] == 1

        traj = audit_trajectories_parquet_ro(atlas_dir)
        assert traj["available"] is True
        assert traj["row_count"] == 4
        assert any(c["name"] == "state_vec" and c["shape"] == [4] for c in traj["fixed_shape_tensor_columns"])
    finally:
        for dp in ro_dirs:
            os.chmod(dp, 0o755)
        for fp in ro_files:
            os.chmod(fp, 0o644)
