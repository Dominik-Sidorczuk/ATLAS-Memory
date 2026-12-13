"""Fala 2 konsolidacji scripts/ -> atlas_ds (2026-12-08): porty TE/O-info/controle loops/memory-map.

Kryterium dopuszczające `git rm` legacy: każda zdolność przeniesiona ma tu zielony test.
Czerwony test = usunięcie pliku legacy w tym samym commicie jest ZABRONIONE.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))


def test_stats_core_exports_ports() -> None:
    from atlas_ds import stats_core

    for name in ("transfer_entropy_ksg", "compute_o_information", "ksg_conditional_mi"):
        assert callable(getattr(stats_core, name)), name
        assert name in stats_core.__all__, name


def test_transfer_entropy_ksg_directional_asymmetry() -> None:
    from atlas_ds.stats_core import transfer_entropy_ksg

    rng = np.random.default_rng(2026)
    frames = []
    for pid, offset in ((101, 0.0), (202, 50.0)):
        n = 180
        x = rng.normal(offset, 1.0, size=n)
        y = np.zeros(n)
        z = np.zeros(n)
        for t in range(1, n):
            y[t] = 0.85 * x[t - 1] + 0.15 * y[t - 1] + rng.normal(0.0, 0.25)
            z[t] = 0.85 * y[t - 1] + 0.15 * z[t - 1] + rng.normal(0.0, 0.25)
        frames.append(pl.DataFrame({"pid": [pid] * n, "x": x, "y": y, "z": z}))
    df = pl.concat(frames)
    te_xy = transfer_entropy_ksg(df, "x", "y")
    te_yx = transfer_entropy_ksg(df, "y", "x")
    te_yz = transfer_entropy_ksg(df, "y", "z")
    te_zy = transfer_entropy_ksg(df, "z", "y")
    assert te_xy > te_yx + 0.15 and te_yz > te_zy + 0.15


def test_transfer_entropy_ksg_degrades_safely() -> None:
    from atlas_ds.stats_core import transfer_entropy_ksg

    assert transfer_entropy_ksg(pl.DataFrame({"pid": [1], "a": [1.0], "b": [2.0]}), "a", "missing") == 0.0
    assert transfer_entropy_ksg(pl.DataFrame({"a": [1.0], "b": [2.0]}), "a", "b") == 0.0


def test_o_information_redundancy_vs_synergy() -> None:
    from atlas_ds.stats_core import compute_o_information

    rng = np.random.default_rng(42)
    n = 400
    latent = rng.normal(0.0, 1.0, size=n)
    redundant = np.column_stack(
        [latent, latent + rng.normal(0.0, 0.05, n), latent + rng.normal(0.0, 0.05, n), rng.normal(0.0, 1.0, n)]
    )
    assert compute_o_information(redundant) > 0.1
    b1 = rng.integers(0, 2, size=n).astype(float)
    b2 = rng.integers(0, 2, size=n).astype(float)
    xor = np.column_stack([b1, b2, b1 + b2 - 2.0 * b1 * b2, rng.normal(0.0, 1.0, n)])
    assert compute_o_information(xor) < -0.1
    assert compute_o_information(np.zeros((50, 2))) == 0.0


def test_audit_control_loops_polars_parity() -> None:
    from atlas_ds.control_loops import audit_control_loops, is_cache_hit_mask

    rng = np.random.default_rng(7)
    n = 120
    ts = np.arange(n, dtype=np.float64)
    u_epist = rng.uniform(0.0, 2.0, n)
    u_contra = rng.uniform(0.0, 0.2, n)
    u_sum = u_epist + u_contra
    sims = np.round(4.0 + 44.0 * (u_sum - u_sum.min()) / float(u_sum.max() - u_sum.min())).astype(int)
    df = pl.DataFrame({
        "pid": [1] * n,
        "event": ["recall"] * n,
        "outcome": ["hit"] * n,
        "epoch_s": ts,
        "query_novelty_cosine_dist": rng.uniform(0.05, 0.95, n),
        "free_energy_nats": rng.normal(4.0, 0.4, n),
        "jepa_divergence": rng.normal(0.3, 0.05, n),
        "u_epist_nats": u_epist,
        "u_contra_nats": u_contra,
        "mcts_simulations": sims,
        "cpof_severity_prob": rng.uniform(0.0, 0.4, n),
        "attrib_cpof_penalty": rng.uniform(0.0, 0.3, n),
        "epistemic_decision": ["ADMIT" if i % 10 == 0 else "PURSUE" for i in range(n)],
        "mala_acceptance_rate": rng.uniform(0.40, 0.70, n),
        "hierarchy_coherence_l0_l1": rng.uniform(0.5, 0.9, n),
        "spans_ms.mcts_plan": rng.uniform(2.0, 8.0, n),
        "diag_mcts_latency_us": rng.uniform(500.0, 2000.0, n),
        "latency_ms": rng.lognormal(2.0, 0.4, n),
        "prev_event": ["remember" if i % 7 == 0 else "recall" for i in range(n)],
        "onnx_q_cache_hit": [i % 3 == 0 for i in range(n)],
    })
    verdicts = audit_control_loops(df)
    assert [v["loop_id"] for v in verdicts] == ["L1", "L2", "L3", "L4", "L5", "L6"]
    by = {v["loop_id"]: v for v in verdicts}
    assert by["L1"]["status"] in {"PASS", "WARN", "BROKEN", "INSUFFICIENT_DATA"}
    assert by["L2"]["status"] == "PASS" and by["L2"]["n"] == n
    assert by["L4"]["n"] == 12
    assert by["L6"]["n"] > 0 and by["L6"]["detail"].startswith("overhead_p50=")
    mask = is_cache_hit_mask(df)
    assert mask.dtype == np.dtype(bool) and mask.sum() == 40


def test_audit_control_loops_empty_is_insufficient() -> None:
    from atlas_ds.control_loops import audit_control_loops

    verdicts = audit_control_loops(pl.DataFrame({"pid": [], "event": []}))
    assert [v["status"] for v in verdicts] == ["INSUFFICIENT_DATA"] * 6


def test_memory_map_vectors_bitwise_deterministic() -> None:

    rows = [{"key": f"fact:wave2:{i}", "text": f"sygnał akwariowy numer {i}"} for i in range(24)]
    snippet = (
        "import json,sys;"
        "sys.path.insert(0, 'scripts');"
        "from atlas_ds.memory_map import load_us_vectors_or_fallback;"
        "rows=json.loads(sys.argv[1]);"
        "x,src=load_us_vectors_or_fallback(rows, None, allow_onnx=False);"
        "print(json.dumps({'mode': src, 'x': x.tolist()}))"
    )
    payloads = []
    for seed in ("1", "999"):
        env = {**os.environ, "PYTHONHASHSEED": seed}
        out = subprocess.run(
            [sys.executable, "-c", snippet, json.dumps(rows)],
            capture_output=True, text=True, check=True, cwd=str(SCRIPTS_DIR.parent), env=env,
        )
        parsed = json.loads(out.stdout)
        payloads.append((parsed["mode"], np.array(parsed["x"], dtype=np.float32)))
    assert payloads[0][0] == "hashed_trigram_fallback" == payloads[1][0]
    assert np.array_equal(payloads[0][1], payloads[1][1])


def test_memory_map_ladybug_edges_readonly(tmp_path: Path) -> None:
    pytest.importorskip("ladybug")
    from atlas_ds.memory_map import load_ladybug_edges_readonly

    from atlas_memory.spec.bus import CausalEdge
    from atlas_memory.substrate.graph_store import LadybugGraphStore

    db_dir = tmp_path / "ladybug_db"
    store = LadybugGraphStore(db_path=str(db_dir))
    store.commit_relations_batch_sync([CausalEdge(source="alpha_node_w2", predicate="depends_on", target="beta_node_w2", weight=0.91)])
    store.close()
    edges = load_ladybug_edges_readonly(db_dir, {"alpha_node_w2"})
    assert ("alpha_node_w2", "depends_on", "beta_node_w2") in edges
    assert load_ladybug_edges_readonly(None, {"alpha_node_w2"}) == []
    assert load_ladybug_edges_readonly(tmp_path / "missing", {"alpha_node_w2"}) == []
