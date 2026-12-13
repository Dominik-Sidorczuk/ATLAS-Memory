"""Wave A (Data Truth): tests for swallow/zst RO readers, cid multi-ring trace, RPC taxonomy, external feedback, and semantic parity."""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import msgspec
import numpy as np
import polars as pl
import pytest
import zstandard as zstd

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.append(str(SCRIPTS_DIR))


def test_wa_swallow_ledger_reader_partial_line_and_aggregation(tmp_path: Path) -> None:
    """Swallow ledger reader handles truncated trailing JSON lines and aggregates normalized signatures."""
    from atlas_ds.ring_diagnostics import read_swallow_ledger_ro

    missing = read_swallow_ledger_ro(tmp_path / "missing_swallow.jsonl")
    assert missing["available"] is False
    assert missing["total_swallowed"] == 0
    assert missing["groups"] == []

    ledger = tmp_path / "swallow_ledger.jsonl"
    lines = [
        json.dumps({"module": "telemetry.pipeline", "key": "sensor_read", "exc_type": "RuntimeError", "exc_msg": "sensor 0x12af exploded at 100", "ts": 1000.0}),
        json.dumps({"module": "telemetry.pipeline", "key": "sensor_read", "exc_type": "RuntimeError", "exc_msg": "sensor 0x99fe exploded at 205", "ts": 1020.0}),
        json.dumps({"module": "l2.ladybug", "key": "tx", "exc_type": "RuntimeError", "exc_msg": "No active transaction for COMMIT.", "ts": 1010.0}),
        json.dumps({"module": "l2.ladybug", "key": "tx", "exc_type": "RuntimeError", "exc_msg": "No active transaction for COMMIT.", "ts": 1030.0}),
        '{"module":"telemetry.pipeline","exc_type":"RuntimeError","ts":104',  # truncated partial write
    ]
    ledger.write_text("\n".join(lines), encoding="utf-8")

    res = read_swallow_ledger_ro(ledger)
    assert res["available"] is True
    assert res["total_swallowed"] == 4
    assert res["partial_lines_skipped"] == 1
    assert res["unique_signatures"] == 2
    assert len(res["groups"]) == 2
    counts = {g["module"]: g["count"] for g in res["groups"]}
    assert counts["telemetry.pipeline"] == 2
    assert counts["l2.ladybug"] == 2
    tp_grp = next(g for g in res["groups"] if g["module"] == "telemetry.pipeline")
    assert tp_grp["first_ts"] == pytest.approx(1000.0)
    assert tp_grp["last_ts"] == pytest.approx(1020.0)


def test_wa_zst_model_state_inspector_ro(tmp_path: Path) -> None:
    """Zstd/Msgpack model state inspector computes Frobenius norms, effective rank, Stiefel ortho error, and handles corrupt files."""
    from atlas_ds.ring_diagnostics import inspect_model_states_ro

    cctx = zstd.ZstdCompressor()

    (tmp_path / "cognitive_control_state.zst").write_bytes(
        cctx.compress(
            msgspec.msgpack.encode({
                "schema_version": 1,
                "regime_low": 0.55,
                "regime_high": 0.80,
                "sleep_cycles_completed": 12,
                "conformal_quantile": 0.95,
                "conformal_steps": 40,
                "open_frontier": ["q1", "q2"],
            })
        )
    )

    w_t = np.eye(32, dtype=np.float64) * 2.0
    (tmp_path / "l0_ttt_state.zst").write_bytes(
        cctx.compress(
            msgspec.msgpack.encode({
                "w_t": w_t.tobytes(),
                "w_t_shape": [32, 32],
                "w_t_dtype": "float64",
                "step_count": 100,
                "session_step_count": 40,
                "lifetime_step_count": 100,
                "step_energy_ewma": 0.5,
            })
        )
    )

    rng = np.random.default_rng(7)
    u, _, vt = np.linalg.svd(rng.normal(size=(32, 32)))
    w_s = (u @ vt).astype(np.float64)
    (tmp_path / "l1_jepa_hopfield.zst").write_bytes(
        cctx.compress(
            msgspec.msgpack.encode({
                "w_s": w_s.tobytes(),
                "w_s_s": [32, 32],
                "w_s_d": "float64",
                "div": 0.4,
                "vic": 0.3,
                "f_hier": 1.2,
                "hist": [{"step": 1}, {"step": 2}],
            })
        )
    )

    q, _ = np.linalg.qr(rng.normal(size=(512, 64)))
    q64 = np.ascontiguousarray(q, dtype=np.float64)
    (tmp_path / "stiefel_projector.zst").write_bytes(
        cctx.compress(
            msgspec.msgpack.encode({
                "raw_p_512_64": q64.tobytes(),
                "last_evr_gain": 0.012,
                "last_orthogonality_error": 1e-14,
                "adaptation_count": 15,
            })
        )
    )

    res = inspect_model_states_ro(tmp_path)
    cog = res["cognitive_control_state"]
    assert cog["status"] == "ok"
    assert cog["regime_low"] == pytest.approx(0.55)
    assert cog["regime_high"] == pytest.approx(0.80)
    assert cog["open_frontier_len"] == 2

    l0 = res["l0_ttt_state"]
    assert l0["status"] == "ok"
    assert l0["w_t_stats"]["frob_norm"] == pytest.approx(np.linalg.norm(w_t, "fro"), rel=1e-6)
    assert l0["w_t_stats"]["effective_rank"] == pytest.approx(32.0, rel=1e-4)

    l1 = res["l1_jepa_hopfield"]
    assert l1["status"] == "ok"
    assert l1["w_s_stats"]["frob_norm"] == pytest.approx(np.linalg.norm(w_s, "fro"), rel=1e-6)
    assert l1["hist_len"] == 2

    stiefel = res["stiefel_projector"]
    assert stiefel["status"] == "ok"
    assert stiefel["raw_p_512_64_stats"]["shape"] == [512, 64]
    assert stiefel["raw_p_512_64_stats"]["ortho_err"] < 1e-10
    assert stiefel["raw_p_512_64_stats"]["s_min"] == pytest.approx(1.0, abs=1e-6)
    assert stiefel["raw_p_512_64_stats"]["s_max"] == pytest.approx(1.0, abs=1e-6)

    # Corrupt file resilience
    corrupt_dir = tmp_path / "corrupt"
    corrupt_dir.mkdir()
    (corrupt_dir / "l0_ttt_state.zst").write_bytes(b"not_zstd_data")
    cres = inspect_model_states_ro(corrupt_dir)
    assert cres["l0_ttt_state"]["status"] == "error"
    assert cres["cognitive_control_state"]["status"] == "missing"


def test_wa_cid_recall_trace_anti_fanout_and_coverage() -> None:
    """Multi-ring cid trace joins ops_recall 1:1 with ops_rpc, state_ticks, and module_events with strict anti-fanout."""
    from atlas_ds.loader import TelemetryBundle
    from atlas_ds.ring_diagnostics import build_cid_recall_trace

    rec_df = pl.DataFrame({
        "pid": [1, 1, 1],
        "seq_id": [10, 20, 30],
        "cid": ["c1", "c2", "c3"],
        "epoch_s": [100.0, 110.0, 120.0],
        "latency_ms": [12.0, 25.0, 8.0],
    })
    rpc_df = pl.DataFrame({
        "pid": [1, 1, 1],
        "seq_id": [1, 2, 3],
        "cid": ["c1", "c2", "other_rpc"],
        "method": ["prefetch", "atlas_recall", "remember"],
        "status": ["ok", "error", "ok"],
        "outcome": [1, 8, 1],
        "latency_ms": [14.0, 30.0, 5.0],
    })
    # Multiple ticks for c1 (including event_kind=1) and c2 (none event_kind=1 -> nearest seq_id=19)
    st_df = pl.DataFrame({
        "pid": [1, 1, 1, 1, 1],
        "seq_id": [8, 11, 12, 16, 19],
        "cid_hex": ["c1", "c1", "c1", "c2", "c2"],
        "event_kind": [0, 1, 0, 2, 0],
        "regime_id": [1, 2, 3, 1, 3],
        "free_energy_nats": [0.2, 0.77, 0.3, 0.1, 0.88],
        "jepa_cosine_dist": [0.1, 0.22, 0.3, 0.4, 0.55],
        "u_alea_nats": [0.5, 0.5, 0.5, 0.5, 0.5],
        "u_epist_nats": [0.2, 0.2, 0.2, 0.2, 0.2],
        "u_contra_nats": [0.1, 0.1, 0.1, 0.1, 0.1],
    })
    me_df = pl.DataFrame({
        "pid": [1, 1, 1, 1],
        "seq_id": [100, 101, 102, 103],
        "cid": ["c1", "c1", "c1", "other_me"],
        "level": ["warning", "info", "warning", "error"],
        "tag": ["COG:WARN", "CALIB:disabled", "COG:WARN", "ERR"],
        "detail": ["blocked", "disabled", "blocked2", "boom"],
    })
    empty = pl.DataFrame()
    bundle = TelemetryBundle(
        source_dir=Path("."),
        snapshot_dir=Path("."),
        snapshot_sha256="ab" * 32,
        state_ticks=st_df,
        ops_recall=rec_df,
        ops_write=empty,
        ops_sleep=empty,
        ops_system2=empty,
        ops_rpc=rpc_df,
        module_events=me_df,
        pids=[1],
        qualifying_pids=[1],
        table_counts={"ops_recall": 3},
        total_rows=15,
    )

    trace, coverage = build_cid_recall_trace(bundle)
    # Strict anti-fanout invariant
    assert trace.height == rec_df.height == 3

    rows = {r["cid"]: r for r in trace.to_dicts()}
    # c1 picks event_kind==1 row (regime_id=2, free_energy=0.77) and aggregated module_events
    assert rows["c1"]["rpc_method"] == "prefetch"
    assert rows["c1"]["rpc_error"] is False
    assert rows["c1"]["st_regime_id"] == 2
    assert rows["c1"]["st_free_energy_nats"] == pytest.approx(0.77)
    assert rows["c1"]["me_event_count"] == 3
    assert rows["c1"]["me_warn_count"] == 2
    assert rows["c1"]["me_calib_disabled"] is True

    # c2 has rpc_error=True and picks nearest seq_id=19 (regime_id=3, free_energy=0.88)
    assert rows["c2"]["rpc_method"] == "atlas_recall"
    assert rows["c2"]["rpc_error"] is True
    assert rows["c2"]["st_regime_id"] == 3
    assert rows["c2"]["st_free_energy_nats"] == pytest.approx(0.88)

    # c3 unmatched cleanly
    assert rows["c3"]["st_matched"] is False
    assert rows["c3"]["me_event_count"] == 0

    assert coverage["total_recalls"] == 3
    assert coverage["rpc_pct"] == pytest.approx(200.0 / 3.0, rel=1e-4)
    assert coverage["state_ticks_pct"] == pytest.approx(200.0 / 3.0, rel=1e-4)
    assert coverage["module_events_pct"] == pytest.approx(100.0 / 3.0, rel=1e-4)


def test_wa_rpc_taxonomy_sla_and_error_separation() -> None:
    """RPC SLA isolates hot_rpc vs batch_sync_rpc vs unclassified, surfaces RPC errors, and prevents Axis 6 double-alarm."""
    from atlas_ds.census import run_vectorized_census
    from atlas_ds.loader import TelemetryBundle
    from atlas_ds.report import build_executive_scorecard_dict
    from atlas_ds.ring_diagnostics import summarize_ops_rpc

    rpc_df = pl.DataFrame({
        "pid": [1] * 7,
        "seq_id": [1, 2, 3, 4, 5, 6, 7],
        "cid": ["c1", "c2", "c3", "c4", "c5", "c6", "c7"],
        "method": [
            "prefetch",
            "get",
            "remember",
            "sync_mnemosyne",
            "session/end",
            "trigger_sleep_consolidation",
            "custom_bg_job",
        ],
        "status": ["ok", "ok", "error", "ok", "ok", "ok", "ok"],
        "outcome": [1, 1, 8, 1, 1, 1, 1],
        "latency_ms": [20.0, 1.0, 15.0, 120000.0, 4000.0, 3500.0, 9000.0],
    })
    empty = pl.DataFrame()
    bundle = TelemetryBundle(
        source_dir=Path("."),
        snapshot_dir=Path("."),
        snapshot_sha256="ab" * 32,
        state_ticks=empty,
        ops_recall=empty,
        ops_write=empty,
        ops_sleep=empty,
        ops_system2=empty,
        ops_rpc=rpc_df,
        module_events=empty,
        pids=[1],
        qualifying_pids=[1],
        table_counts={"ops_rpc": 7},
        total_rows=7,
    )

    census = run_vectorized_census(bundle)
    sla = census["sla_checks"]
    assert sla["ops_rpc.hot_latency_ms"]["n"] == 3
    assert sla["ops_rpc.hot_latency_ms"]["p95"] <= 20.0
    assert sla["ops_rpc.hot_latency_ms"]["exceeded"] is False
    assert sla["ops_rpc.batch_sync_latency_ms"]["n"] == 3
    assert sla["ops_rpc.batch_sync_latency_ms"]["p95"] >= 3500.0

    summary = summarize_ops_rpc(rpc_df)
    assert summary["rpc_errors"]["total_errors"] == 1
    assert summary["rpc_errors"]["by_method"][0]["method"] == "remember"
    assert any(u["method"] == "custom_bg_job" for u in summary["unclassified_rpc"])
    assert len(summary["by_method_status"]) == 7

    # Axis 6 should NOT breach on raw ops_rpc.latency_ms when hot_latency_ms passes
    scorecard = build_executive_scorecard_dict({
        "census": census,
        "world_model_jepa": {},
        "calibration_gate": {},
        "system2_z3_oed": {"cache_hit_p50_ms": 5.0, "cache_miss_p50_ms": 20.0},
        "dependence_drift": {},
        "sleep_l3": {},
        "substrate_purity": {},
        "eda": {},
        "control_loops": {},
    })
    ax6 = next(a for a in scorecard["axes"] if "Latency" in a["axis"])
    assert "ops_rpc.latency_ms" not in ax6["evidence"]
    assert "ops_rpc.hot_latency_ms" not in ax6["evidence"]


def test_wa_external_feedback_rpc_error_not_mapped_to_zero() -> None:
    """RPC errors (status=='error' or outcome==8) on task_feedback are NOT mapped to external_feedback_ok=0.0."""
    from atlas_ds.agi_eval import evaluate_calibration_and_gate
    from atlas_ds.cross_telemetry import compute_cross_attribution
    from atlas_ds.loader import build_event_frame

    rec_df = pl.DataFrame({
        "pid": [1, 1, 1],
        "seq_id": [1, 2, 3],
        "cid": ["c_ok", "c_fail", "c_err"],
        "epoch_s": [10.0, 20.0, 30.0],
        "gate_top_score": [0.9, 0.2, 0.85],
        "gate_threshold": [0.4, 0.4, 0.4],
        "outcome": [2, 3, 2],
        "decision": [1, 2, 1],
        "latency_ms": [10.0, 12.0, 11.0],
        "span_gather_ms": [2.0, 3.0, 4.0],
        "span_bm25_ms": [0.5, 0.6, 0.7],
    })
    rpc_df = pl.DataFrame({
        "pid": [1, 1, 1],
        "seq_id": [10, 20, 30],
        "epoch_s": [11.0, 21.0, 31.0],
        "cid": ["c_ok", "c_fail", "c_err"],
        "method": ["task_feedback", "record_action_outcome", "task_feedback"],
        "status": ["ok", "failed", "error"],
        "outcome": [1, 9, 8],
        "latency_ms": [2.0, 3.0, 1.0],
    })
    frame = build_event_frame({"ops_recall": rec_df, "ops_rpc": rpc_df})
    rpc_rows = {r["cid"]: r["external_feedback_ok"] for r in frame.filter(pl.col("event") == "rpc").to_dicts()}
    assert rpc_rows["c_ok"] == 1.0
    assert rpc_rows["c_fail"] == 0.0
    assert rpc_rows["c_err"] is None

    cal = evaluate_calibration_and_gate(rec_df, pl.DataFrame(), ops_rpc=rpc_df)
    ext = cal["external_truth"]
    assert ext["available"] is True
    assert ext["n"] == 2
    assert ext["rpc_error_skipped"] == 1

    attr = compute_cross_attribution({"ops_recall": rec_df, "ops_rpc": rpc_df, "module_events": pl.DataFrame()})
    # c_ok=1.0, c_fail=0.0; c_err (RPC error=8) is NOT mapped to 0.0 in feedback_by_cid -> falls back to rec outcome=2 (1.0) => 2/3
    assert attr["atlas_native"]["count"] == 3
    assert attr["atlas_native"]["success_rate"] == pytest.approx(2.0 / 3.0, rel=1e-4)


def test_wa_semantic_vs_raw_vector_parity_and_prefixes(tmp_path: Path) -> None:
    """audit_atlas_state_ro splits semantic_parity_ratio vs raw_parity_ratio and breaks down missing_in_vector_by_prefix."""
    from atlas_ds.cross_telemetry import audit_atlas_state_ro

    atlas_db = tmp_path / "atlas.db"
    vec_db = tmp_path / "metadata.sqlite"

    all_kv = [
        "mnemosyne:1",
        "sop:1",
        "hermes:memory_md:1",
        "hermes:user_md:1",
        "hermes:custom:1",
        "lesson:1",
        "repo:1",
        "branch:1",
        "fact:1",
        "module:1",
        "sense:temp:1",
        "sense:hazard:1",
        "atlas:notears:summary",
        "custom_other_key",
    ]
    with sqlite3.connect(atlas_db) as conn:
        conn.execute("CREATE TABLE state_variables (key TEXT PRIMARY KEY, epistemic_status TEXT, metadata TEXT)")
        for k in all_kv:
            conn.execute("INSERT INTO state_variables VALUES (?, 'active', '{}')", (k,))
        conn.commit()

    vec_keys = [
        "kv:mnemosyne:1",
        "kv:sop:1",
        "kv:hermes:memory_md:1",
        "kv:hermes:user_md:1",
        "kv:hermes:custom:1",
        "kv:lesson:1",
        "kv:repo:1",
        "kv:fact:1",
        "kv:custom_other_key",
    ]
    with sqlite3.connect(vec_db) as conn:
        conn.execute("CREATE TABLE vector_payloads (key TEXT PRIMARY KEY, payload TEXT)")
        for k in vec_keys:
            conn.execute("INSERT INTO vector_payloads VALUES (?, '{}')", (k,))
        conn.commit()

    res = audit_atlas_state_ro(atlas_db, vec_db)
    pref = res["prefix_distribution"]
    for req in ("hermes:memory_md:", "hermes:user_md:", "hermes:", "mnemosyne:", "sop:", "sense:", "atlas:", "lesson:", "repo:", "branch:", "fact:", "module:", "other"):
        assert req in pref
        assert pref[req] >= 1

    parity = res["kv_vector_parity"]
    assert parity["semantic_kv_active"] == 10
    assert parity["semantic_missing_in_vector"] == 1
    assert parity["system_non_vector_kv"] == 4
    assert parity["semantic_parity_ratio"] == pytest.approx(0.9)
    assert parity["raw_parity_ratio"] == pytest.approx(9.0 / 14.0, rel=1e-4)
    assert parity["semantic_parity_ratio"] > parity["raw_parity_ratio"]
    assert parity["parity_ratio"] == parity["semantic_parity_ratio"]
    assert parity["missing_in_vector_by_prefix"] == {"sense:": 2, "atlas:": 1, "branch:": 1, "module:": 1}
