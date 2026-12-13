"""V369: EDA/control laws live INSIDE the data-science body, not beside it.

Directive (user): "EDA powinna istnieć w obrębie data science a nie oddzielny byt."
Consequences gated here:

D4  One canonical event frame built from the bundle tables (`build_event_frame`).
    The control laws L1-L6 must be decided on rows where cross-table variables
    co-occur (join_asof by pid/epoch_s), never on a vertical `pl.concat` stack
    where `mcts_simulations` (ops_recall) and `u_epist_nats` (state_ticks) never
    share a row. The same test falsifies the old stack: L1/L2/L3 come out
    INSUFFICIENT_DATA there, and the aliases (`query_novelty_dist`,
    `span_mcts_ms`, `coh_l0_l1_before/after`) are invisible to the auditor.

D5  The EDA stage consumes the bundle frame (one data body, no second rglob).
D6  One artifact: the EDA content is rendered inside the main DS dashboard.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))


def _synthetic_tables() -> dict[str, pl.DataFrame]:
    """Ticks carry novelty/free-energy/u; recalls carry sims/decision/penalty; sleeps carry MALA+coherence."""
    rng = np.random.default_rng(20261208)
    n = 200
    epoch = 1000.0 + np.arange(n, dtype=np.float64) * 0.5
    u_epist = rng.uniform(0.10, 0.90, n)
    cpof = rng.uniform(0.0, 0.40, n)
    ticks = pl.DataFrame(
        {
            "pid": [7] * n,
            "seq_id": np.arange(n, dtype=np.int64),
            "epoch_s": epoch,
            "event_kind": np.zeros(n, dtype=np.int64),
            "query_novelty_dist": rng.uniform(0.05, 0.95, n),
            "free_energy_nats": rng.normal(4.0, 0.4, n),
            "jepa_divergence": rng.normal(0.30, 0.05, n),
            "u_epist_nats": u_epist,
            "u_contra_nats": np.zeros(n),
            "cpof_severity_prob": cpof,
            "coh_l0_l1": rng.uniform(0.50, 0.90, n),
        }
    )
    # 24 recall events at every 8th tick epoch: sims monotone in the tick's u_epist,
    # penalty proportional to the tick's cpof -> both laws decidable ONLY after the join.
    idx = np.arange(8, n, 8)[:24]
    sims = np.round(4.0 + 44.0 * (u_epist[idx] - u_epist.min()) / (u_epist.max() - u_epist.min())).astype(np.int64)
    recall = pl.DataFrame(
        {
            "pid": [7] * idx.size,
            "seq_id": idx.astype(np.int64),
            "epoch_s": epoch[idx],
            "outcome": np.full(idx.size, 2, dtype=np.int64),   # 2 -> admitted
            "decision": np.full(idx.size, 1, dtype=np.int64),  # 1 -> ADMIT
            "latency_ms": rng.lognormal(2.0, 0.3, idx.size),
            "span_mcts_ms": np.full(idx.size, 5.0),
            "mcts_latency_us": np.full(idx.size, 3800.0),
            "span_onnx_q_ms": np.full(idx.size, 2.0),
            "onnx_q_cache_hit": np.zeros(idx.size, dtype=bool),
            "mcts_simulations": sims,
            "attrib_cpof_penalty": cpof[idx] * 0.5,
        }
    )
    sleep = pl.DataFrame(
        {
            "pid": [7] * 8,
            "seq_id": np.arange(20_000, 20_008, dtype=np.int64),
            "epoch_s": epoch[20::24][:8],
            "mala_acceptance_rate": np.full(8, 0.55),
            "coh_l0_l1_before": np.full(8, 0.50),
            "coh_l0_l1_after": np.full(8, 0.52),
        }
    )
    return {
        "state_ticks": ticks,
        "ops_recall": recall,
        "ops_write": pl.DataFrame({"pid": [], "seq_id": [], "epoch_s": []}),
        "ops_sleep": sleep,
        "ops_system2": pl.DataFrame({"pid": [], "seq_id": [], "epoch_s": []}),
    }


def test_d4_vertical_stack_cannot_pair_cross_table_laws() -> None:
    """Falsification gate: the OLD wiring (vertical concat) must fail L1/L2/L3."""
    from atlas_ds.control_loops import audit_control_loops

    tables = _synthetic_tables()
    stacked = pl.concat(list(tables.values()), how="diagonal_relaxed")
    by = {v["loop_id"]: v for v in audit_control_loops(stacked)}
    # Cross-table laws cannot be paired by a vertical stack: sims (recall) never
    # shares a row with u_epist (tick), cpof (tick) never with penalty (recall).
    assert by["L2"]["status"] == "INSUFFICIENT_DATA"
    assert by["L3"]["status"] == "INSUFFICIENT_DATA"


def test_d4_event_frame_decides_all_six_laws() -> None:
    from atlas_ds.control_loops import audit_control_loops
    from atlas_ds.loader import build_event_frame

    frame = build_event_frame(_synthetic_tables())
    assert {"event", "prev_event", "epistemic_decision", "outcome"} <= set(frame.columns)
    assert frame.filter(pl.col("event") == "recall").height == 24
    assert frame.filter(pl.col("event") == "sleep").height == 8

    by = {v["loop_id"]: v for v in audit_control_loops(frame)}
    for loop in ("L1", "L2", "L3", "L4", "L5", "L6"):
        assert by[loop]["status"] != "INSUFFICIENT_DATA", (loop, by[loop])
    assert by["L1"]["n"] >= 10
    assert by["L2"]["status"] == "PASS" and by["L2"]["n"] == 24
    assert by["L3"]["status"] == "PASS" and by["L3"]["n"] == 24
    assert by["L4"]["status"] == "PASS" and by["L4"]["n"] == 24 and by["L4"]["metric"] == 0.0
    assert by["L5"]["status"] == "PASS" and by["L5"]["n"] >= 8
    assert by["L6"]["n"] > 0
    # Sleep coherence delta comes from the record itself, not from positional neighbours.
    assert frame.filter(pl.col("event") == "sleep")["sleep_dcoh_l0_l1"].to_list() == pytest.approx([0.02] * 8)


def test_d5_eda_consumes_bundle_frame_not_a_second_snapshot_read() -> None:
    """EDA is part of the DS body: the CLI must not re-glob the snapshot for it."""
    src = (SCRIPTS_DIR / "atlas_ds_cli.py").read_text()
    assert "load_runtime_frame" not in src
    assert "frame=" in src


def test_d6_eda_content_is_rendered_in_the_main_dashboard() -> None:
    """One artifact: EDA tables/figures render in ds_dashboard.html, not a parallel dashboard."""
    from atlas_ds.report import _render_dashboard_html

    report = {
        "meta": {"generated_at": "2026-12-08T00:00:00Z", "snapshot_sha256": "ab" * 32},
        "census": {"total_rows": 10, "events": {"recall": 5}, "pids": [7]},
        "verdict": "PASS",
        "eda": {
            "status": "ok",
            "rows_loaded": 10,
            "summary": {
                "rows": 10,
                "cols_used": 4,
                "cols_total": 6,
                "dcor_max": 0.42,
                "mi_top": {"src": "a", "dst": "b", "value": 0.31},
                "drift_status": {"SHIFT": 1, "STABLE": 3},
                "dag_edges": 3,
                "anomalies": 2,
            },
            "plots": ["fig_l1_novelty.png", "fig_l2_mi.png"],
            "plots_dir": "v364_figs",
        },
        "control_loops": {"status": "ok", "counts": {"PASS": 5, "WARN": 1}, "verdicts": []},
    }
    html = _render_dashboard_html(report)
    assert 'src="v364_figs/fig_l1_novelty.png"' in html
    assert 'src="v364_figs/fig_l2_mi.png"' in html
    assert "0.420" in html or "0.42" in html
    assert "sota_eda_dashboard.html" not in html
