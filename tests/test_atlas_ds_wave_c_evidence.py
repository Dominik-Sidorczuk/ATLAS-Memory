"""Wave C (Evidence-First Overhaul): TDD tests for regime-stratified MCD & incidents, H1/H2+N_eff, tail attribution, Evidence Cards, and diff KPIs."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.append(str(SCRIPTS_DIR))


def test_wc_regime_stratified_mcd_no_50pct_artifact_and_top10_incidents(tmp_path: Path) -> None:
    """Regime switches do NOT trigger 50% MCD anomalies; consecutive spike ticks cluster into Top-10 correlated incidents."""
    from atlas_ds.eda_engine import run_eda

    rng = np.random.default_rng(123)
    n_per = 120
    n = 2 * n_per
    t0 = 1700000000.0
    epochs = t0 + np.arange(n, dtype=np.float64) * 2.0
    regimes = np.array([2] * n_per + [3] * n_per, dtype=np.int64)

    fe = np.concatenate([
        rng.normal(0.5, 0.25, size=n_per),
        rng.normal(12.0, 0.30, size=n_per),
    ])
    jepa = np.concatenate([
        rng.normal(0.2, 0.05, size=n_per),
        rng.normal(-8.0, 0.10, size=n_per),
    ])
    erank = np.concatenate([
        rng.normal(6.0, 0.40, size=n_per),
        rng.normal(20.0, 0.50, size=n_per),
    ])

    # Episode 1 around index 50..52 (t0 + 100s .. 104s): huge free_energy_nats spike
    fe[50:53] += 25.0
    # Episode 2 around index 150..151 (t0 + 300s .. 302s): huge jepa_cosine_dist spike
    jepa[150:152] += 18.0

    st_df = pl.DataFrame({
        "pid": [1] * n,
        "seq_id": np.arange(n, dtype=np.int64),
        "epoch_s": epochs,
        "lifecycle_phase": pl.Series([1] * n, dtype=pl.UInt8),
        "regime_id": regimes,
        "free_energy_nats": fe,
        "jepa_cosine_dist": jepa,
        "effective_rank": erank,
    })
    rpc_df = pl.DataFrame({
        "pid": [1, 1],
        "epoch_s": [t0 + 101.0, t0 + 301.0],
        "method": ["prefetch", "atlas_recall"],
        "status": ["ok", "ok"],
        "latency_ms": [20.0, 25.0],
    })
    slp_df = pl.DataFrame({
        "pid": [1],
        "epoch_s": [t0 + 302.0],
        "trigger_source": ["autonomous_idle"],
        "latency_ms": [500.0],
    })
    me_df = pl.DataFrame({
        "pid": [1, 1],
        "epoch_s": [t0 + 102.0, t0 + 103.0],
        "level": ["warning", "error"],
        "tag": ["COG:WARN", "COG:ERR"],
        "detail": ["warn1", "err1"],
    })

    rep = run_eda(
        st_df,
        tmp_path / "eda_out",
        make_plots=False,
        standalone_dashboard=False,
        min_pid_events=10,
        ops_rpc=rpc_df,
        ops_sleep=slp_df,
        module_events=me_df,
    )
    anom_sum = rep["summary"]["anomalies"]
    assert anom_sum["ratio"] < 0.20

    incidents = rep["layer4"]["incidents"]
    assert 2 <= len(incidents) <= 10
    required_keys = {
        "incident_id",
        "t_start_utc",
        "t_end_utc",
        "duration_s",
        "n_ticks",
        "regime_id",
        "peak_d2",
        "trigger_metric",
        "correlated_rpc_methods",
        "correlated_sleep_cycles",
        "correlated_warns",
    }
    assert required_keys.issubset(set(incidents[0].keys()))
    assert any("prefetch" in inc["correlated_rpc_methods"] and inc["correlated_warns"] >= 1 for inc in incidents)
    assert any(inc["correlated_sleep_cycles"] >= 1 for inc in incidents)


def test_wc_halves_drift_h1_h2_neff_and_confounder_metric_names() -> None:
    """halves_drift emits H1/H2 medians, N_eff, autocorr_warning; markdown confounders always display column names."""
    from atlas_ds.cross_telemetry import render_ds_report_markdown
    from atlas_ds.eda_engine import halves_drift

    rng = np.random.default_rng(7)
    n = 120
    ar = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        ar[i] = 0.98 * ar[i - 1] + 0.1 * rng.normal()
    ar[60:] += 3.0  # clear H1 -> H2 shift on top of strong autocorrelation

    rt = pl.DataFrame({
        "pid": [1] * n,
        "seq_id": np.arange(n, dtype=np.int64),
        "free_energy_nats": ar,
    })
    ts = 1700000000.0 + np.arange(n, dtype=np.float64)
    hd = halves_drift(rt, ["free_energy_nats"], ts)
    assert hd["rows"] == 1
    row = hd["drift"][0]
    for k in ("p50_h1", "p50_h2", "delta_p50", "cliffs_delta", "psi", "n_eff_h1", "n_eff_h2", "autocorr_warning"):
        assert k in row
    assert row["p50_h2"] > row["p50_h1"]
    assert row["delta_p50"] == pytest.approx(row["p50_h2"] - row["p50_h1"], abs=1e-4)
    assert row["autocorr_warning"] is True
    assert row["n_eff_h1"] < 20.0

    md = render_ds_report_markdown(
        {
            "status": "ok",
            "data_status": "populated",
            "total_telemetry_rows": n,
            "telemetry_tables": {"state_ticks": n},
        },
        contract={
            "eda": {
                "status": "ok",
                "schema_version": "v368-polars-eda-v1",
                "summary": {"runtime_rows": n, "drift": {"shift": 1, "moderate": 0, "max_psi": row["psi"], "shifted_metrics": ["free_energy_nats"]}},
                "confounders": {"notes": [{"metric": "free_energy_nats", "risk": "autocorrelation", "detail": "lag-1 ACF 0.98"}]},
                "full": {"layer5": hd},
            },
            "scorecard": {"overall_verdict": "WARN", "axes": []},
            "control_loops": {},
        },
    )
    assert "**free_energy_nats** (`autocorrelation`): lag-1 ACF 0.98" in md


def test_wc_tail_attribution_recall_and_rpc() -> None:
    """Tail attribution profiles >p95 recalls (cache misses, gather share, channel medians, sleep/sync concurrency) and hot vs batch RPC."""
    from atlas_ds.ring_diagnostics import compute_tail_attribution

    t0 = 1700000000.0
    n_body = 36
    n_tail = 4
    epochs = t0 + np.arange(n_body + n_tail, dtype=np.float64) * 10.0

    rec_df = pl.DataFrame({
        "epoch_s": epochs,
        "onnx_q_cache_hit": [True] * n_body + [False] * n_tail,
        "latency_ms": [20.0] * n_body + [500.0] * n_tail,
        "span_gather_ms": [5.0] * n_body + [400.0] * n_tail,
        "ch_kv": [5] * n_body + [30] * n_tail,
        "ch_vec": [5] * n_body + [25] * n_tail,
        "ch_graph": [1] * n_body + [8] * n_tail,
    })
    rpc_df = pl.DataFrame({
        "epoch_s": [epochs[36] + 0.5, epochs[37] - 0.5, epochs[38] + 1.0, epochs[0] + 5.0, epochs[1] + 5.0],
        "method": ["sync_mnemosyne", "sync_mnemosyne", "session/end", "prefetch", "get"],
        "status": ["ok"] * 5,
        "latency_ms": [120000.0, 90000.0, 4000.0, 250.0, 1.0],
    })
    slp_df = pl.DataFrame({
        "epoch_s": [epochs[39] + 1.0],
        "latency_ms": [2500.0],
    })

    ta = compute_tail_attribution(ops_recall=rec_df, ops_rpc=rpc_df, ops_sleep=slp_df)
    rtail = ta["recall_tail"]
    assert rtail["n_tail"] >= 2
    assert rtail["cache_miss_pct"] == pytest.approx(100.0)
    assert rtail["gather_share_pct"] > 70.0
    assert rtail["medians_tail"]["ch_kv"] > rtail["medians_body"]["ch_kv"]
    assert rtail["medians_tail"]["ch_graph"] > rtail["medians_body"]["ch_graph"]
    assert rtail["concurrent_sleep_or_sync_pct"] > 50.0

    assert ta["hot_rpc_tail"]["n_tail"] >= 1
    assert ta["batch_rpc_tail"]["n_tail"] >= 1


def test_wc_evidence_first_dashboard_html_md_and_diff_contracts(tmp_path: Path) -> None:
    """Evidence-First HTML/MD dashboards render metadata bar, Evidence Cards, Status column in SLA, and diff tracks semantic/rpc/swallow."""
    from atlas_ds.cross_telemetry import render_ds_report_markdown
    from atlas_ds.diff_engine import diff_contracts
    from atlas_ds.report import _render_dashboard_html

    contract_a = {
        "meta": {
            "total_rows": 500,
            "tables": {"state_ticks": 300, "ops_recall": 50, "ops_rpc": 50, "ops_write": 100},
            "generated_at": "2026-12-09T10:00:00+00:00",
            "window": {
                "window_start_utc": "2026-12-09T08:00:00+00:00",
                "window_end_utc": "2026-12-09T10:00:00+00:00",
                "duration_hours": 2.0,
                "events_per_min_by_ring": {"state_ticks": 2.5, "ops_recall": 0.42},
            },
        },
        "census": {
            "sla_checks": {
                "ops_rpc.hot_latency_ms": {"n": 40, "p50": 15.0, "p95": 35.0, "threshold_ms": 50.0, "exceeded": False},
                "ops_rpc.batch_sync_latency_ms": {"n": 10, "p50": 1500.0, "p95": 6500.0, "threshold_ms": 5000.0, "exceeded": True},
                "span_gather_ms": {"n": 50, "p50": 80.0, "p95": 250.0, "threshold_ms": 15.0, "exceeded": True},
            }
        },
        "world_model_jepa": {"mean_cos": 0.45, "dist_lag1_mae": 0.02, "status": "WARN"},
        "calibration_gate": {"ece": 0.08, "brier_score": 0.09, "conformal_coverage": 0.88, "status": "PASS"},
        "system2_z3_oed": {"smt_unsat_rate": 0.16, "mcts_mean_sims": 64.0, "status": "FAIL"},
        "sleep_l3": {"delta_coh_l0_l1": 0.12, "mala": {"acceptance_mean": 0.45}, "status": "PASS"},
        "substrate_purity": {
            "status": "FAIL",
            "h3_raw_chat_share": 0.22,
            "sqlite": {
                "n_active": 100,
                "h3_raw_chat_share": 0.22,
                "h3_by_prefix": {"mnemosyne:": {"raw_records": 5, "raw_bytes": 12000, "share_of_raw_bytes": 0.85}},
                "h3_by_source": {"mnemosyne_ingest": {"raw_records": 5, "raw_bytes": 12000, "share_of_raw_bytes": 0.85}},
                "top5_raw_chat_examples": [{"key_redacted": "mnemosyne:ep:1", "prefix": "mnemosyne:", "source": "mnemosyne_ingest", "bytes": 4000}],
            },
        },
        "cross_telemetry": {
            "atlas_state": {
                "kv_vector_parity": {
                    "parity_ratio": 0.99,
                    "semantic_parity_ratio": 0.99,
                    "raw_parity_ratio": 0.90,
                    "missing_in_vector_by_prefix": {"sense:": 10},
                }
            }
        },
        "ring_diagnostics": {
            "window": {
                "window_start_utc": "2026-12-09T08:00:00+00:00",
                "window_end_utc": "2026-12-09T10:00:00+00:00",
                "duration_hours": 2.0,
                "events_per_min_by_ring": {"state_ticks": 2.5},
            },
            "swallow_ledger": {"available": True, "total_swallowed": 4, "groups": [{"module": "telemetry.pipeline", "exc_type": "RuntimeError", "normalized_exc_msg": "sensor exploded", "count": 4}]},
            "model_states": {
                "stiefel_projector": {"status": "ok", "raw_p_512_64_stats": {"ortho_err": 1e-14}},
            },
            "rpc_summary": {"rpc_errors": {"total_errors": 3, "by_method": [{"method": "task_feedback", "count": 3}]}},
            "ops_write_stratified": {"top_block_patterns": [{"pattern": "lesson:*", "count": 1759}]},
            "tail_attribution": {
                "recall_tail": {"n_tail": 3, "cache_miss_pct": 100.0, "gather_share_pct": 82.0, "concurrent_sleep_or_sync_pct": 66.7}
            },
        },
        "eda": {
            "status": "ok",
            "summary": {"runtime_rows": 300, "metric_cols_used": 6, "metric_cols_total": 8, "drift": {"shift": 1, "moderate": 0, "max_psi": 0.4}, "anomalies": {"count": 4, "ratio": 0.013}},
            "confounders": {"notes": [{"metric": "free_energy_nats", "risk": "autocorrelation", "detail": "lag-1 ACF 0.95"}]},
            "full": {
                "layer4": {"incidents": [{"incident_id": 1, "regime_id": 2, "peak_d2": 42.0, "trigger_metric": "free_energy_nats", "correlated_rpc_methods": ["prefetch"]}]},
                "layer5": {"drift": [{"metric": "free_energy_nats", "p50_h1": 1.0, "p50_h2": 2.5, "delta_p50": 1.5, "cliffs_delta": 0.7, "psi": 0.4, "n_eff_h1": 8.0, "n_eff_h2": 9.0, "autocorr_warning": True, "status": "SHIFT"}]},
            },
        },
        "control_loops": {"counts": {"PASS": 5, "WARN": 1, "BROKEN": 0}, "verdicts": []},
        "scorecard": {
            "overall_verdict": "FAIL",
            "axes": [
                {"axis": "4. System-2 / Z3 SMT / OED", "status": "FAIL", "evidence": "SMT_unsat=0.160", "action": "Audit Z3 blocks."},
                {"axis": "6. System-1 Latency & Cache-Hit", "status": "FAIL", "evidence": "span_gather_ms p95=250.0ms", "action": "Profile gather."},
                {"axis": "8. Substrate Integrity (H3 & Ontology)", "status": "FAIL", "evidence": "H3=0.22", "action": "Purge raw chat."},
                {"axis": "3. Uncertainty Simplex", "status": "PASS", "evidence": "balanced", "action": "None"},
            ],
        },
    }

    html_doc = _render_dashboard_html(contract_a, figures=["v364_figs/1_distributions_kde_gmm.png"], export_dir=tmp_path)
    assert "duration_h" in html_doc or "2.00 h" in html_doc or "2.0h" in html_doc
    assert "swallow" in html_doc.lower()
    assert "rpc_errors" in html_doc.lower()
    assert "stiefel_ortho" in html_doc.lower()
    assert "Evidence Cards" in html_doc
    assert "lesson:*" in html_doc
    assert "semantic_parity" in html_doc.lower()
    assert "<th>Status</th>" in html_doc
    assert html_doc.count("<h2>Deep EDA (L1-L5)</h2>") == 1

    md_doc = render_ds_report_markdown(
        {"status": "ok", "data_status": "populated", "total_telemetry_rows": 500, "telemetry_tables": {"state_ticks": 300}, "ring_diagnostics": contract_a["ring_diagnostics"], "window": contract_a["meta"]["window"]},
        contract=contract_a,
    )
    assert "Evidence Cards" in md_doc
    assert "lesson:*" in md_doc
    assert "n_eff" in md_doc.lower()

    contract_b = json_clone(contract_a)
    contract_b["cross_telemetry"]["atlas_state"]["kv_vector_parity"]["semantic_parity_ratio"] = 0.92
    contract_b["ring_diagnostics"]["rpc_summary"]["rpc_errors"]["total_errors"] = 0
    contract_b["ring_diagnostics"]["swallow_ledger"]["total_swallowed"] = 1

    diff_res = diff_contracts(contract_a, contract_b)
    sub_metrics = diff_res["subsystems"]["substrate_purity"]["kpis"]
    assert "semantic_parity_ratio" in sub_metrics
    assert sub_metrics["semantic_parity_ratio"]["verdict"] == "REGRESSION"
    op_metrics = diff_res["subsystems"]["operational_health"]["kpis"]
    assert op_metrics["rpc_error_count"]["verdict"] == "IMPROVED"
    assert op_metrics["swallow_ledger_count"]["verdict"] == "IMPROVED"


def json_clone(obj: dict) -> dict:
    import json

    return json.loads(json.dumps(obj))
