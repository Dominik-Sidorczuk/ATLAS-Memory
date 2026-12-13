"""TDD RED -> GREEN suite for ATLAS_DS Repair Wave 2/3 (KSG ties, Deep EDA, control loops, AGI eval, census)."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def test_w2_stats_core_ksg_tie_inflation_simpsons_export_and_te_sort() -> None:
    """KSG MI/CMI/O-info must not inflate on piecewise-constant plateaus; simpsons_paradox_check exported; TE sorts deterministically."""
    from atlas_ds import stats_core
    from atlas_ds.stats_core import (
        compute_o_information,
        ksg_conditional_mi,
        ksg_mutual_information,
        transfer_entropy_ksg,
    )

    assert "simpsons_paradox_check" in stats_core.__all__

    # Independent piecewise-constant step functions (n=1000, heavy exact ties)
    rng = np.random.default_rng(123)
    x_step = np.repeat(np.array([1.0, 2.0, 3.0, 4.0, 5.0]), 200)
    # Orthogonal / scrambled plateau blocks for Y so X and Y are independent
    y_blocks = rng.permutation(np.repeat(np.array([10.0, 20.0, 30.0, 40.0, 50.0]), 200))
    z_blocks = rng.permutation(np.repeat(np.array([-1.0, 0.0, 1.0, 2.0]), 250))

    mi_indep = ksg_mutual_information(x_step, y_blocks, k=5)
    assert mi_indep < 0.15, f"KSG plateau tie explosion! Got {mi_indep} nats for independent steps"

    cmi_indep = ksg_conditional_mi(x_step, y_blocks, z_blocks, k=5)
    assert cmi_indep < 0.20, f"KSG CMI plateau explosion! Got {cmi_indep} nats"

    o_indep = compute_o_information(np.column_stack([x_step, y_blocks, z_blocks]), k=5)
    assert abs(o_indep) < 0.5, f"O-information plateau explosion! Got {o_indep} nats"

    # Strong nonlinear dependence still > 0.5 nats
    x_nl = rng.normal(0.0, 1.0, 600)
    y_nl = x_nl**2
    assert ksg_mutual_information(x_nl, y_nl, k=5) > 0.5

    # Vectorized transfer_entropy_ksg invariant to input row shuffling when (pid, epoch_s, seq_id) exist
    m = 160
    src = rng.normal(0.0, 1.0, m)
    dst = np.zeros(m, dtype=np.float64)
    for t in range(1, m):
        dst[t] = 0.85 * src[t - 1] + 0.1 * rng.normal()
    ordered = pl.DataFrame({
        "pid": [7] * m,
        "epoch_s": 1796120000.0 + np.arange(m, dtype=np.float64),
        "seq_id": np.arange(1, m + 1, dtype=np.int64),
        "src": src,
        "dst": dst,
    })
    perm = rng.permutation(m)
    shuffled = ordered[perm.tolist()]
    te_ord = transfer_entropy_ksg(ordered, "src", "dst", k=5)
    te_shuf = transfer_entropy_ksg(shuffled, "src", "dst", k=5)
    te_rev = transfer_entropy_ksg(shuffled, "dst", "src", k=5)
    assert te_shuf == pytest.approx(te_ord, abs=1e-9)
    assert te_shuf > te_rev and te_shuf > 0.1


def test_w2_eda_engine_real_time_exclusions_markov_spectral_anomalies_dag_and_drift(tmp_path: Path) -> None:
    """Deep EDA preserves real epoch_s, excludes cumulative/zero-var cols, uses FE for Markov, computes real anomaly ratio & single-PID drift."""
    from atlas_ds.eda_engine import run_eda, spectral_tau
    from atlas_ds.stats_core import ledoit_wolf_partial_corr

    rng = np.random.default_rng(2026)
    n = 180
    epochs = 1796120000.0 + np.arange(n, dtype=np.float64) * 2.0  # dt = 2.0s real!
    fe = 1.5 + 0.8 * np.sin(2.0 * np.pi * (epochs - epochs[0]) / 20.0) + rng.normal(0.0, 0.05, n)
    sig_a = np.zeros(n, dtype=np.float64)
    eps_a = rng.normal(0.0, 1.0, n)
    sig_a[0] = eps_a[0]
    for idx in range(1, n):
        sig_a[idx] = 0.72 * sig_a[idx - 1] + eps_a[idx]
    sig_b = np.roll(sig_a, 1) * 0.9 + rng.normal(0.0, 0.1, n)
    sig_b[0] = rng.normal()
    sig_c = rng.normal(0.0, 1.0, n)
    # Inject 3 clear multivariate outliers (independent of sig_a -> sig_b lag pair)
    for idx in (12, 65, 130):
        fe[idx] += 14.0
        sig_c[idx] += 14.0

    df = pl.DataFrame({
        "pid": [101] * n,
        "seq_id": np.arange(1, n + 1, dtype=np.int64),
        "epoch_s": epochs,
        "ttt_step": np.arange(n, dtype=np.int64),
        "ttt_lifetime_energy": np.cumsum(np.ones(n, dtype=np.float64)),
        "stiefel_ortho_err": np.zeros(n, dtype=np.float64),
        "free_energy_nats": fe,
        "sig_a": sig_a,
        "sig_b": sig_b,
        "sig_c": sig_c,
    })

    report = run_eda(df, tmp_path / "eda_out", min_pid_events=20, make_plots=False)

    # 1. Real epoch_s preserved in dt_p50 and Lomb-Scargle period (~20s)
    dt_p50 = report["pid_deltas"]["per_pid"][0]["dt_p50"]
    assert dt_p50 == pytest.approx(2.0, abs=0.05)
    peak_p = report["layer2"]["free_energy_nats"]["lomb_scargle"]["peak_period_s"]
    assert peak_p is not None and 16.0 <= peak_p <= 25.0, f"Expected ~20s real period, got {peak_p}"

    # 2. Cumulative & constant columns excluded from multivariate L3/DAG
    l3_cols = set(report["layer3"]["columns"])
    assert "ttt_step" not in l3_cols
    assert "ttt_lifetime_energy" not in l3_cols
    assert "stiefel_ortho_err" not in l3_cols

    # 3. Markov uses free_energy_nats (or regime_id), NOT ttt_step
    assert report["layer4"]["markov"]["source_column"] == "free_energy_nats"

    # 4. spectral_tau uses active_columns even when a constant column was present in input
    x_mat = np.column_stack([sig_a, sig_b, sig_c, np.zeros(n)])
    partial_const = ledoit_wolf_partial_corr(x_mat, ["sig_a", "sig_b", "sig_c", "const_col"])
    spec = spectral_tau(partial_const)
    assert spec["lambda2"] is not None and spec["lambda2"] > 0.0
    assert spec["tau_ticks"] is not None and spec["tau_ticks"] > 0.0

    # 5. Summary anomaly ratio is n_outliers_chi2 / n_valid_rows (not len(top12) / len(names))
    anom_ratio = report["summary"]["anomalies"]["ratio"]
    assert anom_ratio is not None and 0.0 < anom_ratio < 0.25, f"Bogus anomaly ratio={anom_ratio}"

    # 6. DAG orients lagged pair sig_a -> sig_b via time_precedence
    dag_edges = report["causal_dag"]["edges"]
    assert any(
        {e["source"], e["target"]} == {"sig_a", "sig_b"} and e["rule"] == "time_precedence"
        for e in dag_edges
    ), f"Expected time_precedence edge for (sig_a, sig_b), got {dag_edges}"

    # 7. Single-PID halves_drift populates rows > 0
    assert report["layer5"]["rows"] > 0


def test_w2_control_loops_vectorized_native_u8_codes_and_cli_event_frame() -> None:
    """L1-L6 must handle native V368 u8 decision/outcome codes and span_onnx_q_ms / coh_l0_l1_before|after."""
    from atlas_ds.control_loops import audit_control_loops

    n = 30
    rng = np.random.default_rng(7)
    u_epist = np.linspace(0.05, 1.5, n)
    cpof = np.linspace(0.0, 0.8, n)
    events = ["recall"] * 24 + ["sleep"] * 6
    df = pl.DataFrame({
        "pid": [1] * n,
        "seq_id": np.arange(1, n + 1, dtype=np.int64),
        "epoch_s": 1796120000.0 + np.arange(n, dtype=np.float64),
        "event": events,
        "prev_event": ["remember" if i % 5 == 0 else "recall" for i in range(n)],
        "decision": [1 if i < 20 else 2 for i in range(n)],  # raw u8 ADMIT=1
        "outcome": [2 if i < 20 else 3 for i in range(n)],   # raw u8 admitted=2
        "query_novelty_dist": np.linspace(0.1, 0.9, n),
        "free_energy_nats": rng.normal(1.5, 0.3, n),
        "jepa_divergence": rng.normal(0.2, 0.05, n),
        "u_epist_nats": u_epist,
        "u_contra_nats": np.zeros(n),
        "mcts_simulations": (10 + u_epist * 20).astype(np.int32),
        "cpof_severity_prob": cpof,
        "attrib_cpof_penalty": cpof * 0.5,
        "span_onnx_q_ms": [0.2 if i % 3 == 0 else 4.5 for i in range(n)],
        "span_mcts_ms": np.full(n, 6.0),
        "mcts_latency_us": np.full(n, 3000.0),
        "latency_ms": [25.0 if i % 5 == 0 else 10.0 for i in range(n)],
        "coh_l0_l1_before": [0.80 if e == "sleep" else None for e in events],
        "coh_l0_l1_after": [0.85 if e == "sleep" else None for e in events],
    })

    verdicts = {v["loop_id"]: v for v in audit_control_loops(df)}
    for lid in ("L1", "L2", "L3", "L4", "L5", "L6"):
        assert verdicts[lid]["status"] != "INSUFFICIENT_DATA", (lid, verdicts[lid])

    # Confirm CLI feeds build_event_frame into audit_control_loops
    cli_src = (SCRIPTS_DIR / "atlas_ds_cli.py").read_text(encoding="utf-8")
    assert "build_event_frame(" in cli_src
    assert "audit_control_loops(ops_union)" in cli_src or "audit_control_loops(event_frame)" in cli_src


def test_w2_agi_eval_hexad_v364_names_smt_verdict_and_ops_rpc_external_truth() -> None:
    """HEXAD reads canonical V364+ column names; system2 flags SMT UNSAT spikes; ops_rpc fills external_truth."""
    from atlas_ds.agi_eval import (
        evaluate_calibration_and_gate,
        evaluate_system2_z3_oed,
        hexad_pillars_telemetry,
    )

    class _BundleV364:
        def tables(self) -> dict[str, pl.DataFrame]:
            return {
                "state_ticks": pl.DataFrame({
                    "stiefel_evr_gain": [0.4],
                    "stiefel_ortho_err": [1e-7],
                    "coh_l0_l1": [0.88],
                    "coh_l1_l2": [0.91],
                }),
                "ops_sleep": pl.DataFrame({"notears_edges": [3, 5], "notears_h": [0.002, 0.004]}),
                "ops_system2": pl.DataFrame({"expected_free_energy_G": [12.0, 18.0]}),
            }

    hx = hexad_pillars_telemetry(_BundleV364())
    assert hx["coh_l0_l1_mean"] == pytest.approx(0.88)
    assert hx["coh_l1_l2_mean"] == pytest.approx(0.91)
    assert hx["notears_edges_total"] == 8
    assert hx["notears_max_h"] == pytest.approx(0.004)

    n = 20
    wr_fail = pl.DataFrame({
        "smt_unsat_triggered": [1] * 3 + [0] * (n - 3),
        "smt_unsat_core_len": [2] * 3 + [0] * (n - 3),
        "oed_entropy_reduction": [0.1] * n,
        "oed_frontier_closed": [1] * n,
    })
    s2_fail = evaluate_system2_z3_oed(pl.DataFrame(), wr_fail, pl.DataFrame(), pl.DataFrame())
    assert s2_fail["smt_unsat_rate"] == pytest.approx(0.15)
    assert s2_fail["status"] == "FAIL"

    wr_warn = pl.DataFrame({
        "smt_unsat_triggered": [1] + [0] * 19,
        "smt_unsat_core_len": [1] + [0] * 19,
        "oed_entropy_reduction": [0.1] * 20,
        "oed_frontier_closed": [1] * 20,
    })
    s2_warn = evaluate_system2_z3_oed(pl.DataFrame(), wr_warn, pl.DataFrame(), pl.DataFrame())
    assert s2_warn["smt_unsat_rate"] == pytest.approx(0.05)
    assert s2_warn["status"] == "WARN"

    # Calibration with external task_feedback in ops_rpc
    rec_df = pl.DataFrame({
        "cid": ["c1", "c2", "c3", "c4"],
        "outcome": [2, 2, 3, 2],
        "gate_top_score": [0.9, 0.8, 0.2, 0.7],
        "gate_threshold": [0.5, 0.5, 0.5, 0.5],
    })
    st_df = pl.DataFrame({
        "u_alea_nats": [0.2, 0.2],
        "u_epist_nats": [0.3, 0.3],
        "u_contra_nats": [0.1, 0.1],
    })
    rpc_df = pl.DataFrame({
        "cid": ["c1", "c2", "c4"],
        "method": ["task_feedback", "record_action_outcome", "task_feedback"],
        "status": ["ok", "failed", "ok"],
        "outcome": [1, 9, 1],
    })
    cal = evaluate_calibration_and_gate(rec_df, st_df, ops_rpc=rpc_df)
    ext = cal["external_truth"]
    assert ext["available"] is True
    assert ext["n"] == 3
    assert math.isfinite(ext["brier_score"]) and math.isfinite(ext["ece"])


def test_w2_census_rpc_hot_sla_id_alarm_exclusion_per_pid_medians_and_explain_column() -> None:
    """Census splits ops_rpc.hot_latency_ms vs sleep, skips IDs in constant/saturated alarms, computes per-table PID medians, resolves V364 aliases."""
    from atlas_ds.census import explain_column, per_pid_medians, run_vectorized_census
    from atlas_ds.loader import TelemetryBundle

    st_df = pl.DataFrame({
        "pid": [10, 10, 10, 20, 20, 20],
        "seq_id": [1, 2, 3, 1, 2, 3],
        "free_energy_nats": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "jepa_cosine_dist": [0.1] * 6,
    })
    rpc_df = pl.DataFrame({
        "pid": [10, 10, 10, 10, 20, 20],
        "seq_id": [1, 2, 3, 4, 1, 2],
        "cid": ["c1", "c1", "c1", "c1", "c2", "c2"],
        "method": ["recall", "remember", "recall", "sleep", "recall", "session/end"],
        "latency_ms": [8.0, 12.0, 10.0, 500.0, 15.0, 450.0],
    })
    empty = pl.DataFrame()
    bundle = TelemetryBundle(
        source_dir=Path("."),
        snapshot_dir=Path("."),
        snapshot_sha256="ab" * 32,
        state_ticks=st_df,
        ops_recall=empty,
        ops_write=empty,
        ops_sleep=empty,
        ops_system2=empty,
        ops_rpc=rpc_df,
        module_events=empty,
        pids=[10, 20],
        qualifying_pids=[10, 20],
        table_counts={"state_ticks": 6, "ops_rpc": 6},
        total_rows=12,
    )

    census = run_vectorized_census(bundle)
    sla = census["sla_checks"]
    assert "ops_rpc.hot_latency_ms" in sla
    assert "ops_rpc.all_latency_ms" in sla
    assert sla["ops_rpc.hot_latency_ms"]["n"] == 4
    assert sla["ops_rpc.hot_latency_ms"]["exceeded"] is False
    assert sla["ops_rpc.all_latency_ms"]["p95"] >= 400.0

    # Constant ID columns (e.g. pid=10 in single-pid or seq_id) never flagged as alarms
    for col_id in ("pid", "seq_id", "cid"):
        assert col_id not in (census["constant_columns"].get("state_ticks") or [])
        assert col_id not in (census["saturated_columns"].get("state_ticks") or [])
        assert col_id not in (census["constant_columns"].get("ops_rpc") or [])

    meds = per_pid_medians(bundle.tables(), min_rows=3)
    assert meds["state_ticks.free_energy_nats"][10] == pytest.approx(2.0)
    assert meds["state_ticks.free_energy_nats"][20] == pytest.approx(5.0)
    assert meds["ops_rpc.latency_ms"][10] == pytest.approx(11.0)

    for cname in (
        "span_gather_ms",
        "free_energy_nats",
        "coh_l0_l1",
        "jepa_cosine_dist",
        "smt_unsat_triggered",
        "u_alea_nats",
        "u_epist_nats",
        "u_contra_nats",
        "gate_top_score",
        "expected_free_energy_G",
    ):
        expl: Any = explain_column(cname)
        assert isinstance(expl, str) and len(expl.strip()) > 3, f"Missing explanation for {cname}"
