"""V367: silnik EDA w Polars (zero pandas) + pelny appendix + dashboard 5-warstwowy.

Kontrakty mierzone w tym pliku:
1. STRUKTURA: zero tekstowego `import pandas`/`from pandas` w CALYM scripts/;
   katalog scripts/atlas_eda/ i scripts/atlas_ingest.py NIE istnieja (retired).
2. SILNIK: atlas_ds.eda_engine.run_eda na ramce Polars liczy warstwy 1-5,
   macierz KSG-MI, transfer entropy, lead-lag, reżimy Markowa, widmo/tau,
   DAG empiryczny, anomalie MCD, dryf PSI/Cliff - na danych syntetycznych
   z ZNANYM efektem (x prowadzi y o 3 ticki, skok reżimu po restarcie PID).
3. ARTEFAKTY: dashboard HTML z zakladkami L1-L5, figury base64 inline,
   sota_eda.md z Confounder Synthesis, eda_contract.json z sha snapshotu.
4. CLI: `ds run --with-eda` liczy EDA IN-PROCESS (bez osobnego srodowiska),
   dashboard > 100 kB, sha zgodny z census.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pl = pytest.importorskip("polars")

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

METRIC_COLS = (
    "free_energy_nats",
    "jepa_cosine_dist",
    "effective_rank",
    "coh_l0_l1",
    "span_mcts_ms",
    "z_noise",
)


def _synthetic_runtime() -> "pl.DataFrame":
    """1200 tickow, 2 PID-y (restart), x prowadzi y o 3, skok reżimu po 600."""
    rng = np.random.default_rng(7)
    n = 1200
    dt = rng.uniform(0.05, 0.35, n)
    t0 = 1_700_000_000.0
    ts_ms = ((t0 + np.cumsum(dt)) * 1000.0).astype(np.int64)
    pid = np.where(np.arange(n) < 900, 11, 22).astype(np.int32)
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = 0.97 * x[i - 1] + rng.standard_normal()
    y = np.roll(x, 3) + 0.10 * rng.standard_normal(n)
    span = 0.30 + 0.02 * rng.standard_normal(n)
    span[600:] = 1.20 + 0.02 * rng.standard_normal(n - 600)
    return pl.DataFrame(
        {
            "ts_ms": ts_ms,
            "pid": pid,
            "event_kind": ["tick"] * n,
            "lifecycle_phase": ["RUNTIME"] * n,
            "free_energy_nats": x,
            "jepa_cosine_dist": y / 10.0,
            "effective_rank": 4.0 + 0.3 * rng.standard_normal(n),
            "coh_l0_l1": np.clip(0.5 + 0.1 * rng.standard_normal(n), 0.0, 1.0),
            "span_mcts_ms": span,
            "z_noise": rng.standard_normal(n),
        }
    )


def test_no_pandas_anywhere_in_scripts() -> None:
    """Zero pandas w calym scripts/ - silnik liczy w Polars/NumPy."""
    offenders = []
    for p in sorted(SCRIPTS.rglob("*.py")):
        text = p.read_text(encoding="utf-8", errors="replace")
        if "import pandas" in text or "from pandas" in text:
            offenders.append(str(p.relative_to(REPO)))
    assert offenders == [], f"pandas w scripts/: {offenders}"


def test_retired_legacy_eda_removed() -> None:
    """Retired: scripts/atlas_eda/ oraz scripts/atlas_ingest.py nie istnieja."""
    assert not (SCRIPTS / "atlas_eda").exists(), "scripts/atlas_eda/ nadal istnieje"
    assert not (SCRIPTS / "atlas_ingest.py").exists(), "scripts/atlas_ingest.py nadal istnieje"


def test_eda_engine_computes_all_layers(tmp_path: Path) -> None:
    """Kontrakt rdzenia: warstwy 1-5 + MI + TE + lead-lag + Markow + DAG."""
    from atlas_ds.eda_engine import run_eda

    df = _synthetic_runtime()
    report = run_eda(df, tmp_path, snapshot_sha256="a" * 64, min_pid_events=50)

    l1 = report["layer1"]
    for col in METRIC_COLS:
        assert col in l1, f"brak profilu L1 dla {col}"
        assert "gmm" in l1[col] and "p50" in l1[col]

    l2 = report["layer2"]
    for col in METRIC_COLS:
        assert col in l2, f"brak profilu L2 dla {col}"
    span = l2["span_mcts_ms"]
    assert span["changepoints"], "skok rezimu nie wykryty (changepoints puste)"
    assert abs(span["changepoints"][0] - 600) <= 80

    l3 = report["layer3"]
    assert l3["columns"] and len(l3["columns"]) == len(METRIC_COLS)
    mat = l3["mi_matrix"]
    assert len(mat) == len(METRIC_COLS) and all(len(r) == len(METRIC_COLS) for r in mat)
    i, j = l3["columns"].index("free_energy_nats"), l3["columns"].index("jepa_cosine_dist")
    assert mat[i][j] == pytest.approx(mat[j][i], abs=1e-9)
    assert mat[i][j] > 0.02, f"KSG-MI x-y zbyt niskie: {mat[i][j]}"
    ll = l3["lead_lag"]
    pair = next(
        row for row in ll
        if {row["source"], row["target"]} == {"free_energy_nats", "jepa_cosine_dist"}
    )
    assert pair["best_lag"] > 0, f"kierunek lead-lag zly: {pair}"
    te = l3["transfer_entropy"]
    te_pair = next(
        row for row in te
        if {row["source"], row["target"]} == {"free_energy_nats", "jepa_cosine_dist"}
    )
    assert te_pair["te_forward"] >= te_pair["te_reverse"], f"TE kierunek zly: {te_pair}"
    assert isinstance(l3["vif"], dict) and len(l3["vif"]) == len(METRIC_COLS)

    l4 = report["layer4"]
    assert l4["markov"]["n_states"] == 2
    assert len(l4["markov"]["transition"]) == 2
    assert 0.0 < l4["markov"]["dwell_ticks_p50"] <= 1200
    assert l4["spectral"]["tau_ticks"] > 0 or l4["spectral"]["tau_ticks"] is None
    assert len(l4["anomalies"]) >= 5
    assert all(a["mahalanobis_d2"] >= 0 for a in l4["anomalies"])

    l5 = report["layer5"]
    assert l5["rows"] > 0
    assert any(m["status"] in {"SHIFT", "MODERATE"} for m in l5["drift"]), (
        f"dryf reżimu nie wykryty: {[m['status'] for m in l5['drift']]}"
    )
    assert l5["restart"]["n_pids"] == 2

    dag = report["causal_dag"]
    assert dag["edges"], "DAG empiryczny pusty"
    for edge in dag["edges"]:
        assert {"source", "target", "strength", "rule"} <= set(edge)

    assert "confounders" in report
    assert report["runtime_rows"] == 1200


def test_eda_artifacts_dashboard_and_contract(tmp_path: Path) -> None:
    """Dashboard: zakladki L1-L5, figury base64, zoom; contract ma sha snapshotu."""
    from atlas_ds.eda_engine import run_eda

    report = run_eda(_synthetic_runtime(), tmp_path, snapshot_sha256="b" * 64, min_pid_events=50)
    dash = Path(report["dashboard_path"])
    html = dash.read_text(encoding="utf-8")
    assert dash.stat().st_size > 100_000, f"dashboard {dash.stat().st_size} B"
    assert html.count("data:image/png;base64,") >= 4
    for tab in ("L1", "L2", "L3", "L4", "L5"):
        assert f'id="tab-{tab}"' in html, f"brak zakladki {tab}"
    assert "openZoom" in html
    md = Path(report["report_md_path"]).read_text(encoding="utf-8")
    assert "Confounder Synthesis" in md
    contract = json.loads(Path(report["contract_path"]).read_text(encoding="utf-8"))
    assert contract["snapshot_sha256"] == "b" * 64
    assert contract["runtime_rows"] == 1200


def test_census_appendix_contains_full_metric_profile() -> None:
    """Appendix MUSI zawierac profil kazdej kolumny liczbowej census."""
    from atlas_ds.report import _render_census_appendix_md

    def col(n: float = 1.0) -> dict:
        return {"n": 100, "nulls": 0, "null_pct": 0.0, "mean": n, "std": 0.1,
                "min": 0.0, "p50": n, "p95": n + 1, "p99": n + 2, "max": n + 3}

    metrics = ("free_energy_nats", "jepa_cosine_dist", "effective_rank", "coh_l0_l1")
    state_cols = {"seq_id": col(), "mono_ns": col(), "epoch_s": col()}
    state_cols.update({m: col(0.5) for m in metrics})
    contract = {
        "census": {
            "snapshot_sha256": "0" * 64,
            "total_rows": 200,
            "tables": {
                "state_ticks": {"rows": 100, "cols": len(state_cols), "columns": state_cols},
                "ops_rpc": {"rows": 100, "cols": 2,
                            "columns": {"seq_id": col(), "rpc_ms": col(10.0)}},
            },
        }
    }
    md = _render_census_appendix_md(contract, None)
    for metric in metrics:
        assert f"`state_ticks.{metric}`" in md, f"brak profilu: {metric}"
    assert "`ops_rpc.rpc_ms`" in md
    assert "p50" in md and "p95" in md and "max" in md


def test_cli_run_with_eda_flag_writes_dashboard(tmp_path: Path) -> None:
    """CLI --with-eda liczy EDA tym samym interpreterem (bez env `eda`)."""
    from conftest import write_arrow_telemetry_fixture  # type: ignore[import-not-found]

    tel_dir = tmp_path / "telemetry"
    tel_dir.mkdir()
    rng = np.random.default_rng(11)
    n = 260
    rows = [
        {
            "seq_id": int(i), "cid": 1, "pid": 4242,
            "mono_ns": int(i * 1_000_000), "epoch_s": float(i),
            "lifecycle_phase": "RUNTIME",
            "event_kind": ["recall", "remember", "what_if"][i % 3],
            "ok_flag": 1, "regime_id": 0,
            "free_energy_nats": float(0.7 + 0.1 * rng.standard_normal()),
            "jepa_cosine_dist": float(abs(0.15 + 0.05 * rng.standard_normal())),
            "effective_rank": float(4.0 + rng.standard_normal()),
            "coh_l0_l1": float(0.5 + 0.1 * rng.standard_normal()),
            "hopfield_energy": float(1.2 + 0.2 * rng.standard_normal()),
            "ttt_step_energy": float(2.0 + 0.3 * rng.standard_normal()),
            "u_alea_nats": float(0.6 + 0.05 * rng.standard_normal()),
            "u_epist_nats": float(0.2 + 0.05 * rng.standard_normal()),
        }
        for i in range(n)
    ]
    write_arrow_telemetry_fixture(tel_dir, rows)

    out_dir = tmp_path / "out"
    proc = subprocess.run(
        [sys.executable, str(SCRIPTS / "atlas_ds_cli.py"), "run",
         "--metrics-path", str(tel_dir), "--out-dir", str(out_dir),
         "--with-eda", "--no-plots"],
        capture_output=True, text=True, timeout=600, cwd=str(REPO),
    )
    assert proc.returncode == 0, f"rc={proc.returncode}\nSTDOUT:{proc.stdout[-2500:]}\nSTDERR:{proc.stderr[-2500:]}"

    contract = json.loads((out_dir / "ds_contract.json").read_text(encoding="utf-8"))
    eda = contract.get("eda") or {}
    assert eda.get("status") == "ok", f"eda stage: {eda}"
    # One-body doctrine (v369): the EDA lives INSIDE the main DS dashboard —
    # figures in the shared DS gallery (v364_figs), no eda_engine/ sibling at all.
    assert eda.get("dashboard_path") is None
    assert not (out_dir / "eda_engine").exists()
    assert not list(out_dir.glob("sota_eda_report.md")) and not list(out_dir.glob("eda_contract.json"))
    main_dash = out_dir / "ds_dashboard.html"
    assert main_dash.stat().st_size > 5_000, f"dashboard {main_dash.stat().st_size} B"
    doc = main_dash.read_text(encoding="utf-8")
    assert "Deep EDA (L1-L5)" in doc
    assert "Runtime rows" in doc
    assert "v364_figs/1_distributions" in doc
    assert "sota_eda_dashboard.html" not in doc
    conf = eda.get("confounders") or {}
    assert conf.get("verdict"), f"confounders missing in contract: {list(conf)}"
    assert eda.get("snapshot_sha256") == contract["census"]["snapshot_sha256"]
    appendix = (out_dir / "census_appendix.md").read_text(encoding="utf-8")
    assert "Full Census Column Profiles" in appendix


def test_halves_drift_splits_single_pid_by_time() -> None:
    """One-PID runtime (the production daemon shape) must still measure temporal drift."""
    import polars as pl
    from atlas_ds.eda_engine import halves_drift

    n = 200
    rt = pl.DataFrame(
        {
            "pid": [7] * n,
            "epoch_s": np.arange(n, dtype=float),
            # hard mean+variance shift at the temporal midpoint
            "x": np.r_[np.zeros(n // 2), np.full(n // 2, 10.0)]
            + 0.01 * np.random.default_rng(3).standard_normal(n),
        }
    )
    res = halves_drift(rt, ["x"], rt.get_column("epoch_s").to_numpy())
    assert res["rows"] >= 1, f"single-PID drift produced {res}"
    row = res["drift"][0]
    assert row["psi"] > 0.25 and row["status"] == "SHIFT", row
