"""TDD RED -> GREEN suite for ATLAS_DS Repair Wave 3/3 (visuals, 10-axis diff, HTML safety & clean reporting)."""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def test_w3_report_axis4_smt_verdicts_appendix_numbering_dashboard_dedup_and_img_paths(tmp_path: Path) -> None:
    """Axis 4 enforces SMT UNSAT thresholds; appendix numbering is sequential; dashboard HTML has unique headings & valid img src paths; MD has no raw dict repr."""
    from atlas_ds.cross_telemetry import render_ds_report_markdown
    from atlas_ds.report import (
        _render_census_appendix_md,
        build_executive_scorecard_dict,
        write_artifacts,
    )

    # 1. Axis 4 SMT UNSAT rate overrides optimistic status="PASS"
    c_fail = {
        "system2_z3_oed": {"status": "PASS", "mcts_mean_sims": 10.0, "smt_unsat_rate": 0.12, "oed_closure_ratio": 0.8},
    }
    ax4_fail = next(a for a in build_executive_scorecard_dict(c_fail)["axes"] if a["axis"].startswith("4."))
    assert ax4_fail["status"] == "FAIL"

    c_warn = {
        "system2_z3_oed": {"status": "PASS", "mcts_mean_sims": 10.0, "smt_unsat_rate": 0.04, "oed_closure_ratio": 0.8},
    }
    ax4_warn = next(a for a in build_executive_scorecard_dict(c_warn)["axes"] if a["axis"].startswith("4."))
    assert ax4_warn["status"] == "WARN"

    # 2. Census appendix numbering: ## 4. Census Diagnostics followed by ## 5. Full Census Column Profiles
    contract: dict[str, Any] = {
        "meta": {"tables": {"state_ticks": 10}, "total_rows": 10, "snapshot_sha256": "aa" * 32},
        "census": {
            "tables": {"state_ticks": {"rows": 10, "columns": {"free_energy_nats": {"n": 10, "null_pct": 0.0}}}},
            "sla_checks": {},
            "constant_columns": {},
            "saturated_columns": {},
            "empty_subspans": {},
            "missingness_by_event": {},
        },
        "eda": {
            "status": "ok",
            "rows_loaded": 10,
            "full": {"schema_version": "v368-polars-eda-v1"},
            "plots": ["1_distributions_kde_gmm.png"],
            "plots_dir": f"{tmp_path.name}/v364_figs",  # intentionally includes parent dir name to test normalization
            "pid_filter": {"min_events": 10, "kept": ["101"], "dropped": [], "applied": False},
            "pid_deltas": {"available": True, "per_pid": [{"pid": "101", "n": 10, "dt_p50": 1.0, "dt_p95": 2.0}]},
            "confounders": {"notes": [{"risk": "pid_mix", "detail": "sample note"}]},
            "summary": {
                "runtime_rows": 10,
                "metric_cols_used": 2,
                "metric_cols_total": 4,
                "dcor_max": 0.5,
                "partial_max_abs": 0.4,
                "dag_edges": 1,
                "drift": {"shift": 1, "moderate": 0, "shifted_metrics": ["free_energy_nats"], "max_psi": 0.31},
                "spectral": {"lambda2": 0.25, "tau_ticks": 4.0},
                "anomalies": {"count": 1, "ratio": 0.05},
            },
        },
        "control_loops": {
            "status": "ok",
            "counts": {"PASS": 5, "WARN": 1, "BROKEN": 0, "INSUFFICIENT_DATA": 0},
            "verdicts": [{"loop_id": "L1", "name": "Novelty", "status": "PASS", "detail": "dCor=0.1"}],
        },
    }
    appendix = _render_census_appendix_md(contract, None)
    assert "## 4. Census Diagnostics" in appendix
    assert "## 5. Full Census Column Profiles" in appendix
    assert "## 4. Full Census Column Profiles" not in appendix

    # 3. Dashboard HTML single headings & valid relative <img src> paths
    export_dir = tmp_path / "dash_out"
    (export_dir / "v364_figs").mkdir(parents=True)
    for rel in ("fig_eda.png", "v364_figs/fig1_jepa_simplex.png", "v364_figs/1_distributions_kde_gmm.png"):
        (export_dir / rel).write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 64)
    contract["eda"]["plots_dir"] = "v364_figs"

    arts = write_artifacts(contract, None, export_dir, ["fig_eda.png", "v364_figs/fig1_jepa_simplex.png"])
    html_doc = arts["ds_dashboard"].read_text(encoding="utf-8")
    assert html_doc.count("<h2>Deep EDA (L1-L5)</h2>") == 1
    assert html_doc.count("<h2>Closed-Loop Control (L1-L6)</h2>") == 1
    img_srcs = re.findall(r'<img[^>]+src=["\']([^"\']+)["\']', html_doc)
    assert len(img_srcs) >= 2
    for src in img_srcs:
        assert (export_dir / src).is_file(), f"Broken dashboard img src={src!r} (expected under {export_dir})"

    # Also test stripping redundant {out_dir.name}/ prefix in plots_dir
    contract_prefixed = {**contract, "eda": {**contract["eda"], "plots_dir": "dash_out/v364_figs"}}
    arts2 = write_artifacts(contract_prefixed, None, export_dir, ["v364_figs/fig1_jepa_simplex.png"])
    html_doc2 = arts2["ds_dashboard"].read_text(encoding="utf-8")
    for src in re.findall(r'<img[^>]+src=["\']([^"\']+)["\']', html_doc2):
        assert (export_dir / src).is_file(), f"Broken prefixed img src={src!r}"

    # 4. ds_report.md resolves nested eda schema_version and renders clean Markdown (no raw Python repr dicts)
    md = render_ds_report_markdown({"status": "ok", "total_telemetry_rows": 10}, contract=contract)
    assert "v368-polars-eda-v1" in md
    assert "{'notes':" not in md
    assert "{'min_events':" not in md
    assert "{'available':" not in md
    assert "{'shift':" not in md


def test_w3_visuals_eda_plots_and_eda_engine_dark_theme_scales_and_boot_filter(tmp_path: Path) -> None:
    """eda_plots dual Y-axis; visuals log waterfall & JEPA zero-boot filter; eda_engine dark theme + active_columns."""
    from atlas_ds.eda_engine import _render_plots
    from atlas_ds.eda_plots import _plot_fig2_attribution
    from atlas_ds.visuals import _plot_fig1, _plot_fig4

    # 1. eda_plots fig2 dual Y-axis (top_score ~0.8 vs latency ~40 ms)
    rep = {
        "cross_attribution": {
            "channel_candidate_totals": {"kv": 10, "vec": 8, "graph": 4, "hot": 2, "mnemosyne": 3},
            "mnemosyne_assisted": {"count": 5, "mean_top_score": 0.85, "mean_latency_ms": 42.0, "mean_span_gather_ms": 12.0},
            "atlas_native": {"count": 15, "mean_top_score": 0.78, "mean_latency_ms": 28.0, "mean_span_gather_ms": 9.0},
        }
    }
    p2 = tmp_path / "eda_fig2.png"
    _plot_fig2_attribution(rep, p2)
    assert p2.is_file() and p2.stat().st_size > 5_000

    # 2. visuals fig4 log-scale spans (hot ms + 4000ms sleep rem2)
    rec = pl.DataFrame({
        "span_fuse_ms": [0.4, 0.6, 0.8],
        "span_gather_ms": [4.0, 5.0, 6.0],
        "onnx_q_cache_hit": [True, False, False],
        "latency_ms": [1.5, 18.0, 22.0],
    })
    wr = pl.DataFrame({"span_usearch_ms": [1.2, 1.8, 2.1]})
    slp = pl.DataFrame({"span_rem2_ms": [3500.0, 4200.0]})
    p4 = tmp_path / "vis_fig4.png"
    _plot_fig4({"census": {}}, rec, wr, p4, slp=slp)
    assert p4.is_file() and p4.stat().st_size > 5_000

    # 3. visuals fig1 filters JEPA zero-boot rows matching agi_eval
    st_boot = pl.DataFrame({
        "jepa_cosine_dist": [0.0, 0.0, 0.0, 0.25, 0.28, 0.22, 0.24],
        "jepa_divergence": [0.0, 0.0, 0.0, 0.12, 0.14, 0.11, 0.13],
        "regime_id": [0, 0, 0, 1, 2, 1, 2],
        "u_alea_nats": [0.2] * 7,
        "u_epist_nats": [0.3] * 7,
        "u_contra_nats": [0.1] * 7,
    })
    p1 = tmp_path / "vis_fig1.png"
    _plot_fig1({"world_model_jepa": {"dist_lag1_mae": 0.03}}, st_boot, p1)
    assert p1.is_file() and p1.stat().st_size > 5_000

    # 4. eda_engine._render_plots handles Partial (LW) active_columns shorter than L3 columns in dark style
    n = 40
    rng = np.random.default_rng(42)
    rt = pl.DataFrame({
        "a": rng.normal(0, 1, n),
        "b": rng.normal(0, 1, n),
        "c_const": np.zeros(n),
    })
    l1 = {
        "a": {"gmm": {"mu1": -0.5, "mu2": 0.5, "bimodal": False}},
        "b": {"gmm": {"mu1": -0.5, "mu2": 0.5, "bimodal": False}},
        "c_const": {"gmm": {"mu1": 0.0, "mu2": 0.0, "bimodal": False}},
    }
    l2 = {"a": {"changepoints": [15]}, "b": {"changepoints": [20]}, "c_const": {"changepoints": []}}
    l3 = {
        "columns": ["a", "b", "c_const"],
        "pearson": [[1.0, 0.2, 0.0], [0.2, 1.0, 0.0], [0.0, 0.0, 1.0]],
        "partial": {"columns": ["a", "b", "c_const"], "active_columns": ["a", "b"], "partial_corr": [[1.0, 0.3], [0.3, 1.0]]},
        "mi_matrix": [[1.0, 0.1, 0.0], [0.1, 1.0, 0.0], [0.0, 0.0, 1.0]],
    }
    l4 = {"_geom": {"pca": rng.normal(0, 1, (n, 2)), "d2": rng.uniform(0.1, 5.0, n)}}
    l5 = {"drift": [{"metric": "a", "psi": 0.12, "status": "STABLE"}]}
    plot_dir = tmp_path / "eda_dark"
    files = _render_plots(rt, l1, l2, l3, l4, l5, plot_dir, plots_subdir="")
    import matplotlib.image as mpimg

    assert len(files) == 4
    for fn in files:
        fp = plot_dir / fn
        assert fp.is_file() and fp.stat().st_size > 5_000
        corner = mpimg.imread(fp)[0, 0, :3]
        assert float(corner.mean()) < 0.2, f"Expected dark background (#0d1117), got {corner} on {fn}"


def test_w3_topology_html_escapes_xss_and_special_tokens(tmp_path: Path) -> None:
    """Topology HTML JS escapes key, domain, source, text via escHtml before inspector.innerHTML assignment."""
    from atlas_ds.topology import _render_topology_html

    out_html = tmp_path / "topo.html"
    rows = [
        {
            "key": "<|user|><img src=x onerror=alert(1)>",
            "full_key": "<|user|>k1",
            "domain": "<script>x</script>",
            "source": "src&quote\"'",
            "conf": 0.9,
            "age_hours": 1.2,
            "text": "<b>hello</b> <|assistant|>",
        },
        {
            "key": "fact:clean",
            "full_key": "fact:clean",
            "domain": "fact",
            "source": "user",
            "conf": 0.95,
            "age_hours": 0.5,
            "text": "clean node",
        },
    ]
    _render_topology_html(out_html, rows, np.array([[0.0, 0.0], [1.0, 1.0]]), np.array([0, 0]), [], {"n_nodes": 2})
    doc = out_html.read_text(encoding="utf-8")
    assert "function escHtml(" in doc
    assert "escHtml(hit.k)" in doc
    assert "escHtml(hit.domain)" in doc
    assert "escHtml(hit.source)" in doc
    assert "escHtml(hit.text)" in doc


def test_w3_diff_engine_10_axes_and_hypothesis_tests() -> None:
    """diff_contracts covers 10 axes (preserving original 6 keys + adding 4 + smt_unsat_rate/audit_kv/parity) and renders hypothesis tests."""
    from atlas_ds.diff_engine import diff_contracts, render_diff_markdown

    ca = {
        "meta": {"snapshot_sha256": "aaaa1111"},
        "world_model_jepa": {"mean_cos": 0.80},
        "calibration_gate": {"ece": 0.04, "brier_score": 0.08, "simplex_shares": {"contradiction": 0.05}},
        "system2_z3_oed": {"cache_hit_p50_ms": 2.0, "oed_closure_ratio": 0.70, "smt_unsat_rate": 0.01},
        "sleep_l3": {"delta_coh_l0_l1": 0.03, "mdl_bits_saved_total": 100.0},
        "substrate_purity": {"h3_raw_chat_share": 0.01, "tech_node_ratio": 0.01},
        "dependence_drift": {"max_psi": 0.08},
        "eda": {"summary": {"drift": {"shift": 0}, "anomalies": {"ratio": 0.02}}},
        "control_loops": {"counts": {"BROKEN": 0, "PASS": 6}},
        "cross_telemetry": {
            "audit_db": {"audit_kv_ratio": 1.1},
            "atlas_state": {"kv_vector_parity": {"parity_ratio": 0.99}},
            "raw_samples": {
                "recall_latency_ms": [20.0, 21.0, 22.0, 23.0, 24.0, 25.0],
                "top_score": [0.7, 0.72, 0.74, 0.75, 0.71, 0.73],
            },
        },
    }
    cb = {
        "meta": {"snapshot_sha256": "bbbb2222"},
        "world_model_jepa": {"mean_cos": 0.84},
        "calibration_gate": {"ece": 0.03, "brier_score": 0.06, "simplex_shares": {"contradiction": 0.04}},
        "system2_z3_oed": {"cache_hit_p50_ms": 1.8, "oed_closure_ratio": 0.75, "smt_unsat_rate": 0.06},
        "sleep_l3": {"delta_coh_l0_l1": 0.05, "mdl_bits_saved_total": 120.0},
        "substrate_purity": {"h3_raw_chat_share": 0.01, "tech_node_ratio": 0.01},
        "dependence_drift": {"max_psi": 0.07},
        "eda": {"summary": {"drift": {"shift": 2}, "anomalies": {"ratio": 0.09}}},
        "control_loops": {"counts": {"BROKEN": 1, "PASS": 4}},
        "cross_telemetry": {
            "audit_db": {"audit_kv_ratio": 1.2},
            "atlas_state": {"kv_vector_parity": {"parity_ratio": 0.94}},
            "raw_samples": {
                "recall_latency_ms": [8.0, 9.0, 10.0, 11.0, 12.0, 13.0],
                "top_score": [0.85, 0.86, 0.88, 0.89, 0.87, 0.90],
            },
        },
    }

    diff = diff_contracts(ca, cb)
    subs = diff["subsystems"]
    expected_subs = {
        "world_model_jepa",
        "calibration_gate",
        "system2_z3_oed",
        "sleep_l3",
        "latency_sla",
        "substrate_purity",
        "uncertainty_simplex",
        "dependence_drift",
        "deep_eda",
        "control_loops",
    }
    assert expected_subs <= set(subs.keys())
    assert subs["system2_z3_oed"]["kpis"]["smt_unsat_rate"]["verdict"] == "REGRESSION"
    assert "audit_kv_ratio" in subs["substrate_purity"]["kpis"]
    assert subs["substrate_purity"]["kpis"]["kv_vector_parity"]["verdict"] == "REGRESSION"
    assert subs["deep_eda"]["kpis"]["drift_shift_count"]["verdict"] == "REGRESSION"
    assert subs["control_loops"]["kpis"]["broken_count"]["verdict"] == "REGRESSION"
    assert subs["control_loops"]["kpis"]["pass_count"]["verdict"] == "REGRESSION"
    assert diff.get("hypothesis_tests", {}).get("tested_metrics", 0) >= 2

    md = render_diff_markdown(diff)
    assert "Hypothesis Tests" in md
    assert "recall_latency_ms" in md


def test_w3_package_version_368_1_0() -> None:
    """atlas_ds.__version__ matches v368 schema generation."""
    import atlas_ds

    assert atlas_ds.__version__ == "368.1.0"
