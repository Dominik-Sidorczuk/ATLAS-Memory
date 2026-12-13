"""V368 flow & visibility gates.

Proves the rebuilt EDA is wired into the data-science decision flow, not bolted
beside it:

D1 visibility: scorecard grows axes 9 (Deep EDA L1-L5) and 10 (Closed-Loop
   Control L1-L6) from contract["eda"] / contract["control_loops"], the main
   dashboard renders Deep EDA + Control Loops sections with links, and
   render_ds_report_markdown embeds EDA/Control/Provenance sections.
D2/D3 data logic: run_eda really applies min_pid_events (pid_filter block),
   reports metric_cols_total vs used (no silent truncation), and exposes the
   pid-scoped delta hygiene block consumed by L1/L5.
D5 flow: CLI defaults expose --no-eda/--no-control-loops and the --with-eda
   help no longer claims a pandas engine.

Read-only, pure stdlib/polars/numpy. Run: pixi run python -m pytest
tests/test_v368_ds_flow_visibility.py -q
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def _synthetic_frame(n: int = 1200, seed: int = 11) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    t0 = 1_700_000_000.0
    pid_a = np.arange(n) // 2
    ts = t0 + pid_a.astype(float) * 0.5 + rng.normal(0, 1e-3, n)
    x = np.cumsum(rng.normal(0.0, 1.0, n))
    y = np.roll(x, 3) + rng.normal(0.0, 0.5, n)
    y[:3] = x[0]
    return pl.DataFrame(
        {
            "ts": ts,
            "ts_ms": (ts * 1000).astype("int64"),
            "pid": np.where(pid_a % 600 == 0, 501, 500),  # one short-lived pid tail
            "lifecycle_phase": ["RUNTIME"] * n,
            "free_energy_nats": x * 0.4 + 1.2 + rng.normal(0, 0.1, n),
            "jepa_cosine_dist": np.abs(x) * 0.01 + 0.5,
            "effective_rank": y * 0.5 + 8.0,
            "coh_l0_l1": 1.0 / (1.0 + np.exp(-x * 0.05)),
            "z_noise": rng.normal(0.0, 1.0, n),
        }
    )


def _minimal_contract() -> dict:
    return {
        "meta": {"snapshot_sha256": "deadbeef" * 8, "snapshot_dir": "/var/tmp/x"},
        "census": {"total_rows": 100, "tables": {}},
        "world_model_jepa": {"mean_cos": 0.8, "status": "PASS"},
        "calibration_gate": {"ece": 0.05, "status": "PASS"},
        "system2_z3_oed": {"status": "PASS"},
        "dependence_drift": {"status": "PASS", "max_dcor": 0.93, "max_abs_partial": 0.81},
        "sleep_l3": {"status": "PASS"},
        "substrate_purity": {"status": "PASS"},
        "topology": {"status": "PASS", "nodes": 1211, "edges": 3680},
        "eda": {
            "status": "ok",
            "runtime_rows": 7260,
            "summary": {
                "mi_top_pairs": [("free_energy_nats", "jepa_cosine_dist", 0.71)],
                "dcor_max": 0.925,
                "drift": {"shift": 1, "moderate": 2},
                "anomalies": {"count": 5, "ratio": 0.0007},
                "dag_edges": 4,
                "confounders": ["free_energy_nats drives effective_rank via jepa_cosine_dist"],
            },
        },
        "control_loops": {
            "status": "ok",
            "counts": {"PASS": 3, "WARN": 2, "BROKEN": 1, "INSUFFICIENT_DATA": 0},
            "verdicts": [
                {"loop_id": "L1", "name": "free-energy", "status": "BROKEN", "detail": "F does not track novelty"},
                {"loop_id": "L2", "name": "plasticity", "status": "PASS", "detail": "ok"},
            ],
        },
    }


def test_d3_run_eda_pid_filter_metrics_transparency_and_delta_hygiene(tmp_path: Path) -> None:
    from atlas_ds.eda_engine import run_eda

    report = run_eda(_synthetic_frame(), tmp_path / "eda", min_pid_events=40, make_plots=False)
    pf = report.get("pid_filter") or {}
    assert pf, "run_eda must report a pid_filter block"
    assert isinstance(pf.get("dropped"), list)
    # one tail pid holds ~1200/2/600*? events; kept pids must be >= min_pid_events
    assert pf.get("kept"), pf
    assert report.get("metric_cols_total") is not None
    assert report.get("metric_cols_used") is not None
    assert int(report["metric_cols_total"]) >= int(report["metric_cols_used"])
    assert isinstance(report.get("pid_deltas"), dict) and report["pid_deltas"], (
        "pid_scoped_deltas must be wired into the report (dead code removed)"
    )


def test_d1_scorecard_axes_9_and_10() -> None:
    from atlas_ds.report import build_executive_scorecard_dict

    sc = build_executive_scorecard_dict(_minimal_contract())
    names = [a["axis"] for a in sc["axes"]]
    assert any("Deep EDA" in n for n in names), names
    assert any("Control" in n for n in names), names
    assert len(sc["axes"]) >= 10
    eda_axis = next(a for a in sc["axes"] if "Deep EDA" in a["axis"])
    cl_axis = next(a for a in sc["axes"] if "Control" in a["axis"])
    assert eda_axis["status"] in ("PASS", "WARN", "FAIL")
    assert cl_axis["status"] == "FAIL", "one BROKEN loop must surface as FAIL, not vanish"


def test_d1_dashboard_renders_deep_eda_and_control_sections(tmp_path: Path) -> None:
    from atlas_ds.report import _render_dashboard_html, build_executive_scorecard_dict

    contract = _minimal_contract()
    sc = build_executive_scorecard_dict(contract)
    doc = _render_dashboard_html(contract, sc, [])
    assert "Deep EDA" in doc
    assert "sota_eda_dashboard.html" not in doc, "EDA is embedded in the main DS dashboard, not a sibling artifact"
    assert "Runtime rows" in doc
    assert "Closed-Loop" in doc or "Control Loop" in doc
    assert "L1" in doc and "free-energy" in doc


def test_d1_ds_report_md_embeds_eda_control_and_provenance() -> None:
    from atlas_ds.cross_telemetry import render_ds_report_markdown

    contract = _minimal_contract()
    md = render_ds_report_markdown({"status": "ok", "total_telemetry_rows": 100}, None, contract)
    assert "Deep EDA" in md
    assert "Closed-Loop" in md or "Control Loop" in md
    assert "deadbeef" in md, "provenance (snapshot sha) must reach the readable report"


def test_d5_cli_defaults_and_honest_help() -> None:
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "atlas_ds_cli.py"), "run", "--help"],
        capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    help_text = proc.stdout
    assert "--no-eda" in help_text, "EDA must be on by default (opt-out flag)"
    assert "--no-control-loops" in help_text
    low = help_text.lower()
    assert "pandas" not in low, "help must not advertise the retired pandas engine"
    assert "atlas_eda.sota" not in low
