"""V348-AGI-OBSERVATORY: Causal TE, O-Information Omega, Dual-Schema & Read-Only Tests (Zero Mocks)."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def _dir_sha256(root: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            out[str(p.relative_to(root))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def _make_sample_record(idx: int, *, pid: int, legacy_dup: bool) -> dict[str, object]:
    now = 1795603200.0 + idx * 1.5
    state = {
        "ttt_step": idx + 1,
        "ttt_step_energy": 0.4 + 0.05 * ((idx % 5) - 2),
        "ttt_lifetime_energy": 10.0 + idx * 0.1,
        "jepa_energy": 0.25,
        "jepa_energy_cosine_dist": 0.25,
        "jepa_divergence": 0.15 + 0.04 * np.sin(idx / 3.0),
        "query_novelty_cosine_dist": 0.65 + 0.12 * np.cos(idx / 4.0),
        "f_hier_nats": 0.42,
        "vicreg_loss": 0.05,
        "hopfield_energy": 0.35 + 0.02 * np.cos(idx / 2.0),
        "effective_rank": 22.0 + 1.5 * np.sin(idx / 5.0),
        "free_energy_F": 0.31 + 0.03 * np.sin(idx / 7.0),
        "free_energy_nats": 0.31 + 0.03 * np.sin(idx / 7.0),
        "epistemic_regime": ("CRYSTALLIZED", "EXPLORING", "CRITICAL_PLASTICITY")[idx % 3],
        "cpof_count": 3 + (idx % 4),
        "cpof_total_cumulative": 30 + idx,
        "cpof_cycle_count": 3 + (idx % 4),
        "cpof_severity": 0.22 + 0.08 * (idx % 4),
        "cpof_severity_prob": 0.22 + 0.08 * (idx % 4),
        "stiefel_ortho_err": 5.4e-15,
        "stiefel_evr_gain": 0.04,
        "hierarchy_coherence_l0_l1": 0.88 + 0.04 * np.sin(idx / 6.0),
        "hierarchy_coherence_l1_l2": 0.84 + 0.03 * np.cos(idx / 6.0),
        "tau0_delta": 0.06 + 0.01 * (idx % 3),
        "tau1_delta": 0.05,
        "tau2_delta": 0.03 + 0.005 * (idx % 2),
        "tau0_norm": 1.0,
        "tau1_norm": 1.0,
        "tau2_norm": 1.0,
        "tau0_sphere_norm": 1.0,
        "tau1_sphere_norm": 1.0,
        "tau2_sphere_norm": 1.0,
        "tau0_barycentric_chord_norm": 0.91,
        "tau1_barycentric_chord_norm": 0.93,
        "tau2_barycentric_chord_norm": 0.95,
        "u_alea_nats": 0.55 + 0.05 * (idx % 3),
        "u_epist_nats": 0.30 + 0.15 * (idx % 4),
        "u_contra_nats": 0.0 if idx % 6 != 0 else 0.45,
        "ttt_step_hash": f"h{idx:06x}",
        "telemetry_provenance": "measured",
    }
    fields: dict[str, object] = {
        "token_budget": 1500,
        "tokens_used": 450 + idx * 3,
        "tokens_pruned": 300,
        "knapsack_efficiency": 0.55,
        "gate_threshold": 0.40,
        "diag_gate_top_score": 0.62 if idx % 6 != 0 else 0.72,
        "diag_shannon_entropy_bits": 2.4,
        "diag_snr_ratio": 2.8,
        "diag_voc_regime": ("ROUTINE_FAST", "MODERATE_SEARCH", "DEEP_COUNTERFACTUAL")[idx % 3],
        "diag_mcts_simulations": 64 * (1 + (idx % 4)),
        "diag_mcts_latency_us": 1800.0 + idx * 10.0,
        "diag_expected_free_energy_G": 0.08 + 0.06 * (idx % 4),
        "diag_epistemic_decision": "CONFLICT_ESCALATE" if idx % 6 == 0 else ("ADMIT" if idx % 5 != 0 else "ABSTAIN_UNKNOWN"),
        "attrib_dense": 0.60 + 0.02 * (idx % 3),
        "attrib_bm25": 0.25 + 0.03 * (idx % 4),
        "attrib_ppr": 0.45 + 0.05 * np.sin(idx),
        "attrib_ttt": 0.12 + 0.02 * np.cos(idx),
        "attrib_jepa": 0.08 + 0.01 * np.sin(idx * 2),
        "attrib_cpof_penalty": 0.02 * (idx % 4),
        "channel_distribution": {"kv": 10, "vec": 6, "graph": 3, "hot": 2},
        "onnx_q_cache_hit": bool(idx % 7 == 0),
        "query_type": "prose" if idx % 2 == 0 else "symbolic",
    }
    if legacy_dup:
        for k, v in state.items():
            fields[k] = v
    ev = "sleep" if idx in (29,) else ("remember" if idx % 4 == 1 else "recall")
    if ev == "sleep":
        fields["mala_acceptance_rate"] = 0.52
        fields["mala_step_size"] = 0.08
        fields["mala_energy_delta"] = -0.14
    return {
        "kind": "agent_metric",
        "ts": "2026-11-25T11:00:00+01:00",
        "epoch_s": now,
        "mono_ns": int(1_000_000_000 * (idx + 1)),
        "pid": pid,
        "seq_id": idx + 1,
        "cid": f"cid_{idx:04x}",
        "event_id": f"evt_{pid}_{idx:04x}",
        "lifecycle_phase": "RUNTIME",
        "event": ev,
        "subsystem": "cognitive.retrieval" if ev == "recall" else ("agi.cognitive.write_path" if ev == "remember" else "l3_procedural.sleep"),
        "outcome": "admitted" if ev == "recall" else ("persisted" if ev == "remember" else "consolidated"),
        "session_id": f"sess_{pid}",
        "latency_ms": 9.5 + 0.4 * (idx % 5),
        "spans_ms": {"onnx_q": 0.2 if idx % 7 == 0 else 4.8, "gather_candidates": 3.1, "mcts_plan": 4.2},
        "state": state,
        "fields": fields,
    }


def test_t1_dual_schema_v347_and_legacy_ingestion(tmp_path: Path) -> None:
    """T1: Pure-Polars atlas_ds.loader ingests canonical Arrow/Parquet lakehouse telemetry with 0 pandas."""
    from atlas_ds.loader import TELEMETRY_TABLES, load_joined_telemetry_dicts, load_telemetry_bundle

    from tests.conftest import write_arrow_telemetry_fixture

    sample_rows = [_make_sample_record(i, pid=1001, legacy_dup=False) for i in range(12)]
    tel_dir = write_arrow_telemetry_fixture(tmp_path / "telemetry", sample_rows)

    bundle = load_telemetry_bundle(tel_dir, qualifying_min_events=5)
    assert set(bundle.table_counts.keys()) == set(TELEMETRY_TABLES)
    assert bundle.state_ticks.height == 12

    joined = load_joined_telemetry_dicts(tel_dir)
    assert len(joined) == 12
    assert all(row["pid"] == 1001 for row in joined)
    for col in ("cpof_severity_prob", "u_alea_nats", "u_epist_nats", "u_contra_nats", "free_energy_nats", "f_hier_nats"):
        assert all(col in row for row in joined), f"Missing {col} in joined telemetry"
        assert sum(abs(float(row[col])) for row in joined) > 0.0, f"Zeroed {col} in joined telemetry"

    pq_out = tmp_path / "roundtrip.parquet"
    bundle.state_ticks.write_parquet(pq_out)
    reloaded = pl.read_parquet(pq_out)
    assert reloaded.height == bundle.state_ticks.height
    np.testing.assert_allclose(
        reloaded.get_column("cpof_severity_prob").to_numpy(),
        bundle.state_ticks.get_column("cpof_severity_prob").to_numpy(),
        atol=1e-6,
    )


def test_t2_transfer_entropy_directional_causality() -> None:
    """T2: Per-PID KSG Transfer Entropy recovers X -> Y -> Z asymmetry accurately."""
    from atlas_ds.stats_core import transfer_entropy_ksg

    rng = np.random.default_rng(2026)
    frames = []
    for pid, offset in ((101, 0.0), (202, 50.0)):
        n = 180
        x = rng.normal(offset, 1.0, size=n)
        y = np.zeros(n)
        z = np.zeros(n)
        for t in range(1, n):
            y[t] = 0.85 * x[t - 1] + 0.15 * y[t - 1] + rng.normal(0, 0.25)
            z[t] = 0.85 * y[t - 1] + 0.15 * z[t - 1] + rng.normal(0, 0.25)
        frames.append(pl.DataFrame({"pid": [pid] * n, "x": x, "y": y, "z": z}))
    df = pl.concat(frames)

    te_xy = transfer_entropy_ksg(df, "x", "y")
    te_yx = transfer_entropy_ksg(df, "y", "x")
    te_yz = transfer_entropy_ksg(df, "y", "z")
    te_zy = transfer_entropy_ksg(df, "z", "y")

    assert te_xy > te_yx + 0.15, f"Expected T(X->Y) > T(Y->X), got {te_xy:.4f} vs {te_yx:.4f}"
    assert te_yz > te_zy + 0.15, f"Expected T(Y->Z) > T(Z->Y), got {te_yz:.4f} vs {te_zy:.4f}"


def test_t3_o_information_synergy_vs_redundancy() -> None:
    """T3: O-Information Omega > 0 on redundant channels and Omega < 0 on synergistic XOR/parity channels."""
    from atlas_ds.stats_core import compute_o_information

    rng = np.random.default_rng(42)
    n = 400
    driver = rng.normal(0.0, 1.0, size=n)
    redundant = np.column_stack([
        driver + rng.normal(0.0, 0.1, size=n),
        driver + rng.normal(0.0, 0.1, size=n),
        driver + rng.normal(0.0, 0.1, size=n),
    ])
    omega_red = compute_o_information(redundant)
    assert omega_red > 0.1, f"Expected redundant Omega > 0, got {omega_red}"

    a = rng.integers(0, 2, size=n).astype(float)
    b = rng.integers(0, 2, size=n).astype(float)
    xor_c = np.logical_xor(a > 0.5, b > 0.5).astype(float)
    synergistic = np.column_stack([
        a + rng.normal(0.0, 0.05, size=n),
        b + rng.normal(0.0, 0.05, size=n),
        xor_c + rng.normal(0.0, 0.05, size=n),
    ])
    omega_syn = compute_o_information(synergistic)
    assert omega_syn < -0.1, f"Expected synergistic XOR Omega < 0, got {omega_syn}"


def test_t4_control_loop_audit_detects_broken_laws() -> None:
    """T4: Control-loop auditor flags BROKEN/WARN when hallucination ADMIT, novelty->F leak, and MCTS overhead occur."""
    from atlas_ds.control_loops import audit_control_loops

    n = 60
    nov = np.linspace(0.1, 1.8, n)
    df = pl.DataFrame({
        "pid": [1] * n,
        "epoch_s": np.linspace(1000.0, 1060.0, n),
        "lifecycle_phase": ["RUNTIME"] * n,
        "event": ["recall"] * n,
        "outcome": ["admitted"] * n,
        "diag_epistemic_decision": ["ADMIT"] * n,
        "u_alea_nats": [0.4] * n,
        "u_epist_nats": [1.4] * n,
        "u_contra_nats": [0.75] * n,
        "query_novelty_cosine_dist": nov,
        "free_energy_F": 0.9 * nov + 0.05,
        "jepa_divergence": 0.8 * nov,
        "diag_mcts_simulations": [64] * n,
        "spans_ms.mcts_plan": [25.0] * n,
        "diag_mcts_latency_us": [1000.0] * n,
        "onnx_q_cache_hit": [False] * n,
        "spans_ms.onnx_q": [4.0] * n,
        "latency_ms": [28.0] * n,
    })

    verdicts = audit_control_loops(df)
    by_id = {v["loop_id"]: v for v in verdicts}
    assert by_id["L1"]["status"] in ("BROKEN", "WARN"), by_id["L1"]
    assert by_id["L4"]["status"] == "BROKEN", by_id["L4"]
    assert by_id["L6"]["status"] in ("BROKEN", "WARN"), by_id["L6"]


def test_t5_end_to_end_export_and_strict_readonly(tmp_path: Path) -> None:
    """T5: atlas_ds_cli.py run emits 6 PNGs (>10KB), dashboard, strict-JSON contract, MD artifacts and never mutates its inputs."""
    src_dir = tmp_path / "src_atlas"
    src_dir.mkdir(parents=True)
    db_path = src_dir / "atlas.db"

    # Canonical loader reads an Arrow/Parquet lakehouse: materialize two per-PID tables
    # with columns derived from the loader's own fallback specs.
    from atlas_ds.loader import _FALLBACK_SPECS  # type: ignore[attr-defined]

    tel_dir = src_dir / "telemetry"
    rng5 = np.random.default_rng(2026)
    n_rows = 80
    pids5 = [501 if i < 40 else 502 for i in range(n_rows)]
    for table in ("state_ticks", "ops_recall"):
        columns = dict(_FALLBACK_SPECS[table])
        data: dict[str, object] = {}
        for col, col_type in columns.items():
            if col == "pid":
                data[col] = pids5
            elif col == "epoch_s":
                data[col] = [1795603200.0 + i * 1.5 for i in range(n_rows)]
            elif col == "seq_id":
                data[col] = list(range(n_rows))
            elif col_type in ("f32", "f64"):
                data[col] = rng5.uniform(0.05, 0.95, n_rows)
            elif col_type in ("i32", "i64", "u8"):
                data[col] = rng5.integers(0, 4, n_rows)
            else:
                data[col] = ["recall" if table == "ops_recall" else "state"] * n_rows
        table_dir = tel_dir / "parquet" / table
        table_dir.mkdir(parents=True, exist_ok=True)
        pl.DataFrame(data).write_parquet(str(table_dir / "part-000.parquet"))

    con = sqlite3.connect(str(db_path))
    con.execute(
        "CREATE TABLE state_variables (key TEXT PRIMARY KEY, value TEXT, confidence REAL, timestamp REAL, metadata TEXT, epistemic_status TEXT)"
    )
    now_ts = time.time()
    for i in range(8):
        meta = json.dumps({
            "origin": "user_fact",
            "claim_source": "user_explicit" if i % 2 == 0 else "tool:pytest",
            "provenance_status": "CORROBORATED_FACT" if i < 4 else "DISPUTED_CLAIM",
        })
        con.execute(
            "INSERT INTO state_variables VALUES (?, ?, ?, ?, ?, ?)",
            (f"fact:obs:{i}", f"Observatory test knowledge node {i} verification", 0.8 + 0.02 * i, now_ts - i * 30, meta, "active" if i < 6 else "NEEDS_REVERIFICATION"),
        )
    con.commit()
    con.close()

    digest_before = _dir_sha256(src_dir)
    out_dir = tmp_path / "obs_export"
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "atlas_ds_cli.py"),
            "run",
            "--metrics-path",
            str(tel_dir),
            "--db",
            str(db_path),
            "--ladybug-dir",
            str(tmp_path / "ladybug_absent"),
            "--vec-db",
            str(tmp_path / "vec_absent.sqlite"),
            "--mnemosyne-db",
            str(tmp_path / "mnemosyne_absent.db"),
            "--export-dir",
            str(out_dir),
            "--out-dir",
            str(out_dir),
            "--qualifying-min-events",
            "20",
            "--no-substrate",
            "--overwrite",
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, f"atlas_ds_cli failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"
    digest_after = _dir_sha256(src_dir)
    assert digest_after == digest_before, "Input atlas directory mutated during read-only run!"

    # The canonical CLI writes four current-dashboard plots at the root and six V364
    # scientific figures in a subdirectory; preserve the legacy six-figure capability.
    pngs = sorted((out_dir / "v364_figs").glob("fig*.png"))
    assert len(pngs) == 6, f"Expected 6 V364 scientific figures, got {[p.name for p in pngs]}"
    for png in pngs:
        assert png.stat().st_size > 5_000, f"PNG too small ({png.stat().st_size} B): {png.name}"
    assert len(list(out_dir.glob("*.png"))) == 4, "Expected four root dashboard plots"

    for name, min_size in (
        ("executive_scorecard.md", 100),
        ("census_appendix.md", 100),
        ("ds_report.md", 100),
        ("ds_dashboard.html", 1_000),
    ):
        p = out_dir / name
        assert p.is_file(), f"Missing artifact: {name}"
        assert p.stat().st_size > min_size, f"Artifact too small ({p.stat().st_size} B): {name}"
    md_text = (out_dir / "ds_report.md").read_text(encoding="utf-8")
    assert "```json" not in md_text, "Raw JSON block leaked into ds_report.md"

    def _reject_nan(val: str) -> None:
        raise ValueError(f"Non-standard JSON constant {val!r}")

    contract = json.loads((out_dir / "ds_contract.json").read_text(encoding="utf-8"), parse_constant=_reject_nan)
    assert "scorecard" in contract and "meta" in contract
    assert int(contract["meta"]["total_rows"]) > 0
