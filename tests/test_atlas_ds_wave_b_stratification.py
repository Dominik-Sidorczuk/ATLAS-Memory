"""Wave B (Stratified Ring Diagnostics): TDD tests for window metadata, ring stratifications, module_events templates, H3 breakdown, and u8 lifecycle filter."""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.append(str(SCRIPTS_DIR))


def test_wb_window_metadata_and_rates() -> None:
    """Window metadata computes UTC bounds, duration_hours, and events/min for each of the 7 rings."""
    from atlas_ds.loader import TelemetryBundle
    from atlas_ds.ring_diagnostics import compute_window_metadata

    t0 = 1700000000.0
    t1 = t0 + 7200.0  # exact 2.0h = 120.0 min
    st_df = pl.DataFrame({"epoch_s": np.linspace(t0, t1, 120)})
    rec_df = pl.DataFrame({"epoch_s": np.linspace(t0, t1, 60)})
    wr_df = pl.DataFrame({"epoch_s": np.linspace(t0, t1, 240)})
    slp_df = pl.DataFrame({"epoch_s": np.linspace(t0, t1, 12)})
    sys2_df = pl.DataFrame({"epoch_s": pl.Series([], dtype=pl.Float64)})
    rpc_df = pl.DataFrame({"epoch_s": np.linspace(t0, t1, 120)})
    me_df = pl.DataFrame({"epoch_s": np.linspace(t0, t1, 60)})

    bundle = TelemetryBundle(
        source_dir=Path("."),
        snapshot_dir=Path("."),
        snapshot_sha256="ab" * 32,
        state_ticks=st_df,
        ops_recall=rec_df,
        ops_write=wr_df,
        ops_sleep=slp_df,
        ops_system2=sys2_df,
        ops_rpc=rpc_df,
        module_events=me_df,
        pids=[1],
        qualifying_pids=[1],
        table_counts={"state_ticks": 120},
        total_rows=612,
    )
    meta = compute_window_metadata(bundle)
    assert meta["window_start_utc"] is not None
    assert meta["window_end_utc"] is not None
    assert meta["window_start_utc"].endswith("+00:00") or meta["window_start_utc"].endswith("Z")
    assert meta["duration_hours"] == pytest.approx(2.0, abs=1e-4)
    rates = meta["events_per_min_by_ring"]
    assert rates["state_ticks"] == pytest.approx(1.0, rel=1e-4)
    assert rates["ops_recall"] == pytest.approx(0.5, rel=1e-4)
    assert rates["ops_write"] == pytest.approx(2.0, rel=1e-4)
    assert rates["ops_sleep"] == pytest.approx(0.1, rel=1e-4)
    assert rates["ops_system2"] == 0.0
    assert rates["ops_rpc"] == pytest.approx(1.0, rel=1e-4)
    assert rates["module_events"] == pytest.approx(0.5, rel=1e-4)

    empty = pl.DataFrame()
    empty_bundle = TelemetryBundle(
        source_dir=Path("."),
        snapshot_dir=Path("."),
        snapshot_sha256="ab" * 32,
        state_ticks=empty,
        ops_recall=empty,
        ops_write=empty,
        ops_sleep=empty,
        ops_system2=empty,
        ops_rpc=empty,
        module_events=empty,
        pids=[],
        qualifying_pids=[],
        table_counts={},
        total_rows=0,
    )
    em = compute_window_metadata(empty_bundle)
    assert em["window_start_utc"] is None
    assert em["duration_hours"] == 0.0


def test_wb_stratified_ring_breakdowns() -> None:
    """All rings produce conditional breakdowns and normalized root-cause templates."""
    from atlas_ds.causal_sleep import evaluate_sleep_its
    from atlas_ds.ring_diagnostics import (
        stratify_ops_recall,
        stratify_ops_sleep,
        stratify_ops_write,
        stratify_state_ticks,
        summarize_module_events,
    )

    st_df = pl.DataFrame({
        "regime_id": [0, 1, 2, 3, 2, 3],
        "lifecycle_phase": [0, 1, 1, 1, 2, 1],
        "free_energy_nats": [0.1, 0.5, 1.0, 2.0, 0.3, 2.5],
        "jepa_cosine_dist": [0.2, 0.3, 0.4, 0.5, 0.2, 0.6],
        "jepa_divergence": [0.05, 0.1, 0.2, 0.3, 0.1, 0.35],
        "effective_rank": [4.0, 6.0, 8.0, 10.0, 5.0, 11.0],
        "coh_l0_l1": [0.9, 0.8, 0.7, 0.6, 0.85, 0.55],
        "ttt_step_energy": [0.1, 0.2, 0.3, 0.4, 0.15, 0.45],
    })
    st_strat = stratify_state_ticks(st_df)
    assert st_strat["total_rows"] == 6
    reg_names = {r["regime_name"] for r in st_strat["by_regime"]}
    assert reg_names == {"COLD_IDLE", "CRYSTALLIZED", "EXPLORING", "CRITICAL_PLASTICITY"}
    lp_names = {r["phase_name"] for r in st_strat["by_lifecycle_phase"]}
    assert lp_names == {"BOOT", "RUNTIME", "SLEEP"}
    rt_row = next(r for r in st_strat["by_lifecycle_phase"] if r["phase_name"] == "RUNTIME")
    assert rt_row["n"] == 4
    assert "free_energy_nats" in rt_row["metrics"]
    assert rt_row["metrics"]["free_energy_nats"]["p50"] is not None

    rec_df = pl.DataFrame({
        "gate_reason": ["accepted", "accepted", "high_epistemic_ood_uncertainty", "system_notification"],
        "query_type": [1, 2, 1, 1],
        "voc_regime": [1, 2, 3, 0],
        "onnx_q_cache_hit": [True, True, False, False],
        "latency_ms": [20.0, 30.0, 200.0, 180.0],
        "span_gather_ms": [10.0, 15.0, 120.0, 100.0],
        "span_onnx_q_ms": [0.05, 0.04, 60.0, 55.0],
        "gate_top_score": [0.8, 0.9, 0.3, 0.5],
        "outcome": [2, 2, 3, 3],
    })
    rec_strat = stratify_ops_recall(rec_df)
    assert {r["query_type"] for r in rec_strat["by_query_type"]} == {"prose", "symbolic"}
    assert len(rec_strat["by_gate_reason"]) == 3
    assert len(rec_strat["by_voc_regime"]) == 4
    cache_rows = {r["cache_hit"]: r for r in rec_strat["by_cache_hit"]}
    assert cache_rows[True]["n"] == 2
    assert cache_rows[False]["n"] == 2
    assert rec_strat["cache_summary"]["onnx_q_speedup_ms"] > 50.0
    assert rec_strat["cache_summary"]["latency_delta_ms"] > 100.0

    me_df = pl.DataFrame({
        "subsystem": [
            "cognitive",
            "cognitive",
            "cognitive",
            "cognitive.retrieval.prefetch",
            "server.atlas_daemon",
            "server.controllers.sleep",
            "cognitive",
        ],
        "tag": [
            "COG:WARN",
            "COG:WARN",
            "COG:WARN",
            "CALIB:disabled",
            "COG:WARN",
            "SLEEP:REM-2",
            "COG:WARN",
        ],
        "level": ["warning", "warning", "warning", "info", "warning", "warning", "warning"],
        "event_kind": ["warn", "warn", "warn", "info", "warn", "warn", "warn"],
        "detail": [
            "[WritePath Epistemic Guard] BLOCKED conflicting write for key='lesson:alpha_123'",
            "[WritePath Epistemic Guard] BLOCKED conflicting write for key='lesson:beta_999'",
            "WritePath Epistemic Guard conflict: key=mnemosyne:ep:tool_output_warning_42 conf=0.8",
            "calibration disabled for query",
            "Error closing client connection writer: [Errno 32] Broken pipe",
            "sleep rem2 warning divergence",
            "audit_confidence_clamped: out-of-range value 1.05 clamped",
        ],
    })
    wr_df = pl.DataFrame({
        "source": [1, 2, 2, 3],
        "outcome": [4, 5, 4, 4],
        "smt_unsat_triggered": [0, 1, 0, 0],
        "latency_ms": [10.0, 25.0, 12.0, 8.0],
    })
    wr_strat = stratify_ops_write(wr_df, module_events=me_df)
    assert {r["source"] for r in wr_strat["by_source"]} == {"user_explicit", "agent_inference", "shadow_inference"}
    assert {r["outcome"] for r in wr_strat["by_outcome"]} == {"persisted", "blocked"}
    smt_map = {r["smt_unsat_triggered"]: r for r in wr_strat["by_smt_unsat"]}
    assert smt_map[1]["n"] == 1
    assert smt_map[0]["n"] == 3
    block_patterns = {p["pattern"]: p["count"] for p in wr_strat["top_block_patterns"]}
    assert block_patterns["lesson:*"] == 2
    assert block_patterns["mnemosyne:ep:tool_output_warning*"] == 1

    slp_df = pl.DataFrame({
        "trigger_source": ["rpc_session_end", "rpc_session_end", "autonomous_write_quota", "autonomous_idle"],
        "notears_status": ["subspace_discovered", "noop_unchanged_window", "discovered", "noop_unchanged_window"],
        "notears_edges": [10, 0, 6, 0],
        "notears_confounders": [1, 0, 0, 0],
        "notears_h": [0.0, 0.0, 0.0, 0.0],
        "records_consolidated": [4, 0, 2, 0],
        "sops_newly_baked": [2, 0, 1, 0],
        "latency_ms": [3000.0, 500.0, 2500.0, 400.0],
        "coh_l0_l1_before": [0.4, 0.5, 0.45, 0.5],
        "coh_l0_l1_after": [0.6, 0.5, 0.65, 0.5],
        "coh_l1_l2_before": [0.5, 0.5, 0.5, 0.5],
        "coh_l1_l2_after": [0.55, 0.5, 0.55, 0.5],
        "mala_acceptance_rate": [0.4, 0.4, 0.45, 0.4],
    })
    slp_strat = stratify_ops_sleep(slp_df)
    assert len(slp_strat["by_trigger_source"]) == 3
    assert len(slp_strat["by_notears_status"]) == 3
    assert slp_strat["all_cycles"]["n"] == 4
    assert slp_strat["active_cycles_only"]["n"] == 2
    assert slp_strat["active_cycles_only"]["notears_edges_mean"] == pytest.approx(8.0)
    assert slp_strat["all_cycles"]["notears_edges_mean"] == pytest.approx(4.0)
    assert slp_strat["active_cycles_only"]["notears_edges_mean"] > slp_strat["all_cycles"]["notears_edges_mean"]

    eval_slp = evaluate_sleep_its(st_df, slp_df)
    assert eval_slp["stratification"]["active_cycles_only"]["n"] == 2

    me_sum = summarize_module_events(me_df)
    assert me_sum["total_rows"] == 7
    assert len(me_sum["top_events"]) >= 4
    assert len(me_sum["top_warnings_errors"]) >= 4
    sigs = me_sum["operational_signatures"]
    assert sigs["SMT_BLOCK"] == 3
    assert sigs["CALIB:disabled"] == 1
    assert sigs["Broken pipe"] == 1
    assert sigs["SLEEP:REM-2"] == 1
    assert sigs["audit_confidence_clamped"] == 1


def test_wb_h3_raw_chat_breakdown_and_pii_redaction(tmp_path: Path) -> None:
    """_audit_sqlite_ro breaks down H3 raw_chat_share by prefix and source_type/origin without leaking PII or raw chat body."""
    from atlas_ds.causal_sleep import _audit_sqlite_ro

    atlas_db = tmp_path / "atlas.db"
    long_chat = (
        "Human: Please reply to secret_person@example.test about C:/users/secret_person/docs/report.txt\n"
        "Assistant: Sure, here is the response transcript.\n"
        + ("padding words " * 110)
    )
    short_chat = "Human: hello there\nAssistant: hi back " + ("chatturn words " * 80)
    clean_fact = "Rustworkx computes Personalized PageRank without global GIL contention."

    with sqlite3.connect(atlas_db) as conn:
        conn.execute("CREATE TABLE state_variables (key TEXT PRIMARY KEY, value TEXT, epistemic_status TEXT, metadata TEXT)")
        conn.execute(
            "INSERT INTO state_variables VALUES (?, ?, 'active', ?)",
            ("mnemosyne:ep:chat_secret_person@example.test_123456", json.dumps({"content": long_chat}), json.dumps({"source_type": "mnemosyne_ingest"})),
        )
        conn.execute(
            "INSERT INTO state_variables VALUES (?, ?, 'active', ?)",
            ("chat_turn_unprefixed", json.dumps({"text": short_chat}), json.dumps({"origin": "hermes_turn"})),
        )
        conn.execute(
            "INSERT INTO state_variables VALUES (?, ?, 'active', ?)",
            ("fact:clean_1", json.dumps({"content": clean_fact}), json.dumps({"source_type": "user_explicit"})),
        )
        conn.commit()

    res = _audit_sqlite_ro(atlas_db)
    assert res["available"] is True
    assert res["raw_records"] == 2
    by_pref = res["h3_by_prefix"]
    assert "mnemosyne:" in by_pref
    assert "other" in by_pref
    assert by_pref["mnemosyne:"]["raw_records"] == 1
    assert by_pref["other"]["raw_records"] == 1
    assert by_pref["mnemosyne:"]["share_of_raw_bytes"] > by_pref["other"]["share_of_raw_bytes"]

    by_src = res["h3_by_source"]
    assert by_src["mnemosyne_ingest"]["raw_records"] == 1
    assert by_src["hermes_turn"]["raw_records"] == 1

    examples = res["top5_raw_chat_examples"]
    assert 1 <= len(examples) <= 5
    serialized = json.dumps(examples)
    assert "secret_person@example.test" not in serialized
    assert "padding words" not in serialized
    assert "transcript" not in serialized
    assert examples[0]["bytes"] >= examples[1]["bytes"]
    assert set(examples[0].keys()) >= {"key_redacted", "prefix", "source", "bytes"}


def test_wb_eda_u8_lifecycle_phase_filter_and_report_column_meaning(tmp_path: Path) -> None:
    """run_eda excludes u8 BOOT(0) and SLEEP(2) rows when RUNTIME(1) exists, and report._column_meaning delegates to census.explain_column."""
    from atlas_ds.census import explain_column
    from atlas_ds.eda_engine import run_eda
    from atlas_ds.report import _column_meaning

    rng = np.random.default_rng(11)
    n_boot, n_rt, n_slp = 10, 60, 10
    lp_u8 = np.array([0] * n_boot + [1] * n_rt + [2] * n_slp, dtype=np.uint8)
    fe = np.concatenate([
        np.full(n_boot, 100.0),
        1.0 + 0.1 * rng.normal(size=n_rt),
        np.full(n_slp, 100.0),
    ])
    df_u8 = pl.DataFrame({
        "pid": [1] * (n_boot + n_rt + n_slp),
        "seq_id": np.arange(n_boot + n_rt + n_slp, dtype=np.int64),
        "epoch_s": 1700000000.0 + np.arange(n_boot + n_rt + n_slp, dtype=np.float64),
        "lifecycle_phase": pl.Series(lp_u8, dtype=pl.UInt8),
        "free_energy_nats": fe,
        "jepa_cosine_dist": 0.2 + 0.05 * rng.normal(size=n_boot + n_rt + n_slp),
        "effective_rank": 5.0 + 0.3 * rng.normal(size=n_boot + n_rt + n_slp),
    })

    rep_u8 = run_eda(
        df_u8,
        tmp_path / "eda_u8",
        make_plots=False,
        standalone_dashboard=False,
        min_pid_events=10,
    )
    assert rep_u8["summary"]["runtime_rows"] == n_rt

    # String variant also filters to 60 RUNTIME rows
    df_str = df_u8.with_columns(
        pl.when(pl.col("lifecycle_phase") == 0)
        .then(pl.lit("BOOT"))
        .when(pl.col("lifecycle_phase") == 1)
        .then(pl.lit("RUNTIME"))
        .otherwise(pl.lit("SLEEP"))
        .alias("lifecycle_phase")
    )
    rep_str = run_eda(
        df_str,
        tmp_path / "eda_str",
        make_plots=False,
        standalone_dashboard=False,
        min_pid_events=10,
    )
    assert rep_str["summary"]["runtime_rows"] == n_rt

    assert _column_meaning("span_gather_ms") == explain_column("span_gather_ms")
    assert _column_meaning("free_energy_nats") == explain_column("free_energy_nats")
    assert _column_meaning("state_ticks.coh_l0_l1") == explain_column("state_ticks.coh_l0_l1")
