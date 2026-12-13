"""V359 Behavioral Red->Green Tests: Action-Conditioned so(32) JEPA, Pearl L3 Abduction, Lagged Discovery & MCTS."""
from __future__ import annotations

import asyncio
import time
from pathlib import Path

import msgspec
import numpy as np
import pytest

from atlas_memory.math.causal_bn import compile_causal_bayes_net, interventional_query_do
from atlas_memory.math.causal_discovery import InterventionalCausalDiscoveryEngine
from atlas_memory.math.dynamics import JEPALatentBuffer
from atlas_memory.math.mcts import LatentMCTSPlanner
from atlas_memory.runtime.rpc_handlers import CausalController
from atlas_memory.spec.bus import CausalEdge
from atlas_memory.spec.protocols import get_checkpoint_store
from atlas_memory.substrate.graph_store import LadybugGraphStore
from atlas_memory.telemetry.arrow_ring import OPS_RECALL_SPEC


@pytest.mark.slow  # lie_step latency budget (<0.05ms) is hardware-specific; measured on reference workstations via `pixi run test:slow`.
def test_t1_action_conditioned_lie_jepa_isometry_and_checkpoint(tmp_path: Path) -> None:
    """T1: Bilinear Omega(a) in so(32), unit-sphere Cayley rollout (<0.05ms/step), Δcos>0.05 & zst round-trip."""
    buf = JEPALatentBuffer(state_dim=32, action_dim=16, seed=42)
    rng = np.random.default_rng(123)

    a_pos = np.zeros(16, dtype=np.float64)
    a_pos[0] = 1.0
    a_neg = np.zeros(16, dtype=np.float64)
    a_neg[0] = -1.0

    omega_a = buf.action_generator_matrix(a_pos)
    assert omega_a.shape == (32, 32)
    assert np.max(np.abs(omega_a + omega_a.T)) < 1e-12

    z0 = rng.standard_normal(32)
    z0 /= np.linalg.norm(z0)

    seq_a = [a_pos.copy() for _ in range(5)]
    seq_b = [a_neg.copy() for _ in range(5)]
    traj_a = buf.rollout_states(z0, seq_a)
    assert len(traj_a) == 5
    for zh in traj_a:
        assert abs(float(np.linalg.norm(zh)) - 1.0) < 1e-12

    r_dict = buf.rollout(z0, seq_a, steps=5)
    assert len(r_dict["lie_states"]) == 5
    for zh in r_dict["lie_states"]:
        assert abs(float(np.linalg.norm(zh)) - 1.0) < 1e-12

    # Warm single-step latency SLA (< 0.05 ms)
    for _ in range(50):
        buf.lie_step(z0, a_pos)
    lat_us: list[float] = []
    for _ in range(300):
        t0 = time.perf_counter_ns()
        buf.lie_step(z0, a_pos)
        lat_us.append((time.perf_counter_ns() - t0) / 1000.0)
    median_ms = float(np.median(lat_us)) / 1000.0
    assert median_ms < 0.05, f"lie_step median latency too high: {median_ms:.4f} ms"

    # Train on synthetic action-dependent SO(32) transitions across multiple planes
    g_true = np.zeros((32, 32), dtype=np.float64)
    for plane_i in range(0, 24, 2):
        angle = 0.95 if (plane_i % 4 == 0) else -0.85
        g_true[plane_i, plane_i + 1] = angle
        g_true[plane_i + 1, plane_i] = -angle

    n_pairs = 120
    z_t = np.zeros((n_pairs, 32), dtype=np.float64)
    a_t = np.zeros((n_pairs, 16), dtype=np.float64)
    z_next = np.zeros((n_pairs, 32), dtype=np.float64)
    for i in range(n_pairs):
        z = rng.standard_normal(32)
        z /= np.linalg.norm(z)
        sign = 1.0 if (i % 2 == 0) else -1.0
        a = np.zeros(16, dtype=np.float64)
        a[0] = sign
        omega = sign * g_true
        zn = np.linalg.solve(np.eye(32) - 0.5 * omega, (np.eye(32) + 0.5 * omega) @ z)
        zn /= np.linalg.norm(zn)
        z_t[i] = z
        a_t[i] = a
        z_next[i] = zn

    fit_stats = buf.fit_lie_generator_from_transitions(z_t, a_t, z_next, epochs=12, lr=0.25)
    assert fit_stats["delta_cos"] > 0.05, f"Expected delta_cos > 0.05, got {fit_stats}"

    traj_a_fit = buf.rollout_states(z0, seq_a)
    traj_b_fit = buf.rollout_states(z0, seq_b)
    assert float(np.linalg.norm(traj_a_fit[-1] - traj_b_fit[-1])) > 0.05

    # Exact checkpoint round-trip (< 1e-12)
    assert buf.persist_state(tmp_path)
    buf2 = JEPALatentBuffer(state_dim=32, action_dim=16, seed=999)
    assert buf2.hydrate_state(tmp_path)
    assert np.max(np.abs(buf.omega_0 - buf2.omega_0)) < 1e-12
    assert np.max(np.abs(buf.omega_basis - buf2.omega_basis)) < 1e-12
    traj_a_re = buf2.rollout_states(z0, seq_a)
    assert np.max(np.abs(traj_a_fit[-1] - traj_a_re[-1])) < 1e-12

    # Safe legacy checkpoint without omega_0/omega_basis
    raw = buf.serialize_checkpoint()
    decoded = msgspec.msgpack.decode(get_checkpoint_store().decompress_bytes(raw))
    for k in ("omega_0", "omega_0_s", "omega_0_d", "omega_b", "omega_b_s", "omega_b_d"):
        decoded.pop(k, None)
    legacy_bytes = get_checkpoint_store().compress_bytes(msgspec.msgpack.encode(decoded))
    legacy_cp = JEPALatentBuffer.deserialize_checkpoint(legacy_bytes)
    buf_legacy = JEPALatentBuffer(state_dim=32, action_dim=16, seed=7)
    buf_legacy.restore_checkpoint(legacy_cp)
    omega_leg = buf_legacy.action_generator_matrix(a_pos)
    assert np.max(np.abs(omega_leg + omega_leg.T)) < 1e-12


def test_t2_pearl_level3_counterfactual_abduction_and_what_if(tmp_path: Path) -> None:
    """T2: Pearl L3 twin-network abduction P(Y_{X=0}|X=1,Y=1) != P(Y|do(X=0)) in <20ms + Arrow col."""
    from atlas_memory.math.causal_bn import counterfactual_query_s3

    bn = compile_causal_bayes_net(
        [
            CausalEdge(source="Conf", target="X", weight=0.95),
            CausalEdge(source="Conf", target="Y", weight=0.95),
            CausalEdge(source="X", target="Y", weight=0.85),
        ],
        root_prior=0.5,
    )
    cf = counterfactual_query_s3(
        bn,
        evidence={"X": 1, "Y": 1},
        intervention={"X": 0},
        target="Y",
    )
    do_res = interventional_query_do(bn, {"X": 0}, "Y")
    p_cf = float(cf["p_counterfactual_1"])
    assert do_res.status == "ok", do_res
    p_do = float(do_res.p_do)


    assert cf["abduction_performed"] is True
    assert 0.0 <= p_cf <= 1.0
    assert abs(p_cf - p_do) > 0.05, f"L3 P(Y_x'|X=1,Y=1)={p_cf:.4f} too close to L2 do={p_do:.4f}"

    # Verify Arrow schema column and _handle_what_if integration
    assert any(col[0] == "counterfactual_s3_shift" for col in OPS_RECALL_SPEC)

    gs = LadybugGraphStore(db_path=str(tmp_path / "lbug_cf"))
    committed = gs.commit_relations_batch_sync([
        CausalEdge(source="ConfigLeak", predicate="CAUSES", target="WorkerRetry", weight=0.95),
        CausalEdge(source="ConfigLeak", predicate="CAUSES", target="LatencySpike", weight=0.95),
        CausalEdge(source="WorkerRetry", predicate="CAUSES", target="LatencySpike", weight=0.85),
        CausalEdge(source="QueueOverflow", predicate="CAUSES", target="LatencySpike", weight=0.80),
        CausalEdge(source="DiskStall", predicate="CAUSES", target="LatencySpike", weight=0.78),
        CausalEdge(source="DnsTimeout", predicate="CAUSES", target="LatencySpike", weight=0.76),
    ])
    assert committed == 6
    ctrl = CausalController(graph_client=gs)
    res = asyncio.run(
        ctrl._handle_what_if({
            "entity": "WorkerRetry",
            "action": "disable",
            "target": "LatencySpike",
            "observed_evidence": {"WorkerRetry": 1, "LatencySpike": 1},
            "intervention": {"WorkerRetry": 0},
        })
    )
    assert "counterfactual_s3" in res, f"Missing counterfactual_s3 in {res}"
    s3 = res["counterfactual_s3"]
    assert s3["abduction_performed"] is True
    assert float(s3["counterfactual_s3_shift"]) > 0.05


@pytest.mark.slow  # wall-clock <20ms SLO is runner-dependent; functional L3 checks stay in the hermetic suite.
def test_t2_latency_pearl_counterfactual_abduction_and_what_if(tmp_path: Path) -> None:
    """T2 (slow): Pearl L3 counterfactual + what-if round trip under the <20 ms budget."""
    from atlas_memory.math.causal_bn import counterfactual_query_s3

    bn = compile_causal_bayes_net(
        [
            CausalEdge(source="Conf", target="X", weight=0.95),
            CausalEdge(source="Conf", target="Y", weight=0.95),
            CausalEdge(source="X", target="Y", weight=0.85),
        ],
        root_prior=0.5,
    )
    cf = counterfactual_query_s3(
        bn,
        evidence={"X": 1, "Y": 1},
        intervention={"X": 0},
        target="Y",
    )
    latency = cf.get("latency_ms")
    assert latency is not None, "counterfactual_query_s3 must report latency_ms"
    assert float(latency) < 20.0

    gs = LadybugGraphStore(db_path=str(tmp_path / "lbug_cf_latency"))
    gs.commit_relations_batch_sync([
        CausalEdge(source="ConfigLeak", predicate="CAUSES", target="WorkerRetry", weight=0.95),
        CausalEdge(source="ConfigLeak", predicate="CAUSES", target="LatencySpike", weight=0.95),
        CausalEdge(source="WorkerRetry", predicate="CAUSES", target="LatencySpike", weight=0.85),
    ])
    ctrl = CausalController(graph_client=gs)
    res = asyncio.run(
        ctrl._handle_what_if({
            "entity": "WorkerRetry",
            "action": "disable",
            "target": "LatencySpike",
            "observed_evidence": {"WorkerRetry": 1, "LatencySpike": 1},
            "intervention": {"WorkerRetry": 0},
        })
    )
    s3 = res["counterfactual_s3"]
    whatif_latency = s3.get("latency_ms")
    assert whatif_latency is not None, "counterfactual_s3 must report latency_ms"
    assert float(whatif_latency) < 20.0


def test_t3_lagged_causal_discovery_and_ladybug_lag_annotation(tmp_path: Path) -> None:
    """T3: Lagged partial corr + BH-FDR detects X_{t-2} -> Y_t, rejects noise, and saves lag in Ladybug."""
    from atlas_memory.math.causal_discovery import discover_lagged_causal_edges

    rng = np.random.default_rng(7)
    n = 180
    a = rng.standard_normal(n)
    b = rng.standard_normal(n) * 0.25
    for t in range(2, n):
        b[t] += 0.82 * a[t - 2]
    n1 = rng.standard_normal(n)
    n2 = rng.standard_normal(n)
    mat = np.column_stack([a, b, n1, n2]).astype(np.float64)
    names = ["ServiceA", "ServiceB", "NoiseAlpha", "NoiseBeta"]

    edges, diag = discover_lagged_causal_edges(mat, entity_names=names, lags=(1, 2), alpha=0.05)
    assert diag["tested"] > 0
    ab_edges = [e for e in edges if e["source"] == "ServiceA" and e["target"] == "ServiceB" and int(e.get("lag", 0)) == 2]
    assert ab_edges, f"Expected ServiceA -> ServiceB (lag=2), got edges={edges}"
    assert float(ab_edges[0]["q_value_bh"]) < 0.05
    noise_edges = [e for e in edges if "Noise" in e["source"] or "Noise" in e["target"]]
    assert not noise_edges, f"False positive noise edges detected: {noise_edges}"

    gs = LadybugGraphStore(db_path=str(tmp_path / "lbug_lag"))
    disc = InterventionalCausalDiscoveryEngine(graph_store=gs)
    from atlas_memory.spec.bus import CausalEdge

    injected = disc.inject_edges_to_graph(
        [
            CausalEdge(
                source=str(e["source"]),
                target=str(e["target"]),
                weight=float(e["confidence"]),
                predicate=str(e["predicate"]),
                lag=int(e.get("lag", 0) or 0),
            )
            for e in ab_edges
        ],
        gs,
    )
    assert injected >= 1

    rows = gs.conn.execute(
        "MATCH (u:Entity {name: 'ServiceA'})-[r:RELATION]->(v:Entity {name: 'ServiceB'}) RETURN r.lag, r.predicate"
    ).get_as_df()
    assert len(rows) >= 1
    assert int(rows["r.lag"].iloc[0]) == 2
    edata = gs.nx_graph.get_edge_data("ServiceA", "ServiceB")
    assert edata and any(int(d.get("lag", 0)) == 2 for d in edata.values() if isinstance(d, dict))


@pytest.mark.requires_encoder
def test_t4_mcts_multi_step_lie_rollout_integration() -> None:
    """T4: LatentMCTSPlanner exercises multi-step Lie-algebra JEPA rollouts."""
    buf = JEPALatentBuffer(state_dim=32, action_dim=16, seed=99)
    planner = LatentMCTSPlanner(latent_buffer=buf)
    plan = planner.plan(
        entity="ServiceA",
        action="inspect_logs",
        depth=3,
        n_sims=16,
        preselected_candidates=["rollback_deploy", "inspect_logs", "restart_worker"],
        emit_pulse=False,
    )
    assert plan.optimal_policy_actions
    assert plan.optimal_policy_actions[0] in {"rollback_deploy", "inspect_logs", "restart_worker"}
    assert plan.lie_rollout_used is True
    assert np.isfinite(float(plan.expected_free_energy_G))
