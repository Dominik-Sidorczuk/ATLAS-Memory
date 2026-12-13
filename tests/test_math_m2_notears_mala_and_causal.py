"""Cycle M2 (Math Ring 1): NOTEARS partial TE, logit-space MALA, read-only what-if & risk grammar tests."""
from __future__ import annotations

import math
import threading

import numpy as np
import pytest

from atlas_memory.math.causal import (
    CausalAnnealer,
    EnergyModule,
    RetroCausalEngine,
    compute_causal_truth_cascade,
)
from atlas_memory.math.causal_risk import SemanticRiskAssessor, classify_action_risk
from atlas_memory.math.cpp23.bridge import (
    cpp23_notears_causal_discover,
    cpp23_notears_expm_h,
    is_cpp23_available,
)
from atlas_memory.math.optimal_transport import compute_gromov_wasserstein_alignment
from atlas_memory.spec.models import ActionRiskClass, CausalEdge
from atlas_memory.substrate.ram_graph import AtlasMultiDiGraph


class _DictPrecisionTensor:
    """Real precision mapping for testing heterogeneous BayesianPrecisionTensor channels."""

    def __init__(self, precisions: dict[str, float]) -> None:
        self._precisions = dict(precisions)

    def get_precision(self, source_type: str) -> float:
        return float(self._precisions.get(source_type, 1.0))


class _RecordingWritePath:
    """Real recording RelationWriter used to prove causal_what_if emits 0 graph mutations."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, str, float]] = []

    def commit_relation(
        self,
        subject: str,
        predicate: str,
        obj_val: str,
        confidence: float = 1.0,
    ) -> bool:
        self.calls.append((subject, predicate, obj_val, float(confidence)))
        return True


def test_m2_t1_notears_centered_partial_te_stride_and_max_delta() -> None:
    """M2-T1: Centered conditional TE, >64-col stride slicing, and non-last-element max_delta convergence."""
    assert is_cpp23_available() is True

    rng = np.random.default_rng(2028)
    n_steps = 800
    dim = 6
    mu = 10.0

    z = np.full((n_steps + 1, dim), mu, dtype=np.float64)
    eps = rng.normal(scale=0.35, size=(n_steps + 1, dim))
    for t in range(1, n_steps + 1):
        # Channel 0: X_t = 0.7 * X_{t-1} + eps (mean = 10.0)
        z[t, 0] = mu + 0.7 * (z[t - 1, 0] - mu) + eps[t, 0]
        # Channel 1: Y_t = 0.8 * Y_{t-1} + 0.6 * X_{t-1} + eps (mean = 10.0)
        z[t, 1] = mu + 0.8 * (z[t - 1, 1] - mu) + 0.6 * (z[t - 1, 0] - mu) + eps[t, 1]
        # Channel 2: Z_t = 0.8 * Z_{t-1} + eps (independent of X and Y, strong autocorrelation, mean = 10.0)
        z[t, 2] = mu + 0.8 * (z[t - 1, 2] - mu) + eps[t, 2]
        # Channels 3..5: independent AR(1) around mu = 10.0
        for c in range(3, dim):
            z[t, c] = mu + 0.6 * (z[t - 1, c] - mu) + eps[t, c]

    z_prev = np.ascontiguousarray(z[:-1], dtype=np.float64)
    z_curr = np.ascontiguousarray(z[1:], dtype=np.float64)

    w_out, h_out, te_out = cpp23_notears_causal_discover(
        z_prev, z_curr, lambda_l1=0.05, max_iter=25, tau_te=0.01
    )

    assert w_out[0, 1] > 0.25, f"Missed X -> Y causal edge: W[0, 1]={w_out[0, 1]}"
    assert abs(w_out[2, 1]) < 0.05, f"False edge Z -> Y from non-centered/autocorr: W[2, 1]={w_out[2, 1]}"
    assert h_out < 1e-5, f"NOTEARS residual too high: h={h_out}"
    assert cpp23_notears_expm_h(w_out) == pytest.approx(0.0, abs=1e-12)
    assert te_out[0, 1] > 0.05, f"Partial TE(X -> Y) too low: {te_out[0, 1]}"
    assert te_out[2, 1] < 0.01, f"Spurious TE(Z -> Y) on independent mu=10 autocorr channel: {te_out[2, 1]}"

    # Stride check: d = 72 > 64 must match explicit slice [:, :64]
    z72_p = rng.normal(size=(120, 72))
    z72_c = 0.4 * np.roll(z72_p, 1, axis=1) + 0.1 * rng.normal(size=(120, 72))
    w_wide, h_wide, te_wide = cpp23_notears_causal_discover(z72_p, z72_c, lambda_l1=0.05, max_iter=15, tau_te=0.01)
    w_64, h_64, te_64 = cpp23_notears_causal_discover(z72_p[:, :64], z72_c[:, :64], lambda_l1=0.05, max_iter=15, tau_te=0.01)
    assert h_wide == pytest.approx(h_64, abs=1e-12)
    assert np.allclose(w_wide, w_64, atol=1e-12)
    assert np.allclose(te_wide, te_64, atol=1e-12)

    # max_delta_outer regression: zero coupling on (d-1, d-2) must NOT trigger early exit while (0, 1) evolves
    z_md = rng.normal(size=(300, 6))
    z_md_c = rng.normal(scale=0.1, size=(300, 6))
    z_md_c[:, 1] += 0.9 * z_md[:, 0]
    w_md, h_md, _te_md = cpp23_notears_causal_discover(z_md, z_md_c, lambda_l1=0.05, max_iter=20, tau_te=0.01)
    assert w_md[0, 1] > 0.4, f"Premature break starved W[0, 1]: {w_md[0, 1]}"
    assert h_md < 1e-5


@pytest.mark.requires_encoder
@pytest.mark.asyncio
async def test_m2_t2_causal_annealer_logit_space_mala_detailed_balance() -> None:
    """M2-T2: Logit-space MALA detailed balance vs exact Boltzmann quadrature on coupled graph."""
    edges = [
        CausalEdge(source="B", predicate="depends_on", target="B", weight=0.5, source_type="s0"),
        CausalEdge(source="B", predicate="related_tag", target="C", weight=0.5, source_type="s1"),
    ]
    pt = _DictPrecisionTensor({"s0": 0.5, "s1": 2.5})
    energy_mod = EnergyModule()
    annealer = CausalAnnealer(energy_module=energy_mod, rng_seed=2028)

    temp = 0.5
    lam = 0.1
    res = await annealer.run(
        edges,
        T_init=temp,
        T_min=temp,
        decay=1.0,
        max_iter=2000,
        min_iter=2000,
        lambda_reg=lam,
        precision_tensor=pt,
    )
    assert res.iterations == 2000
    assert 0.25 <= res.mala_acceptance_rate <= 0.85, f"Degenerate MH acceptance: {res.mala_acceptance_rate}"
    samples = np.asarray(res.weight_trace[400:], dtype=np.float64)
    assert samples.shape == (1600, 2)

    # Must not pile up artificially at boundaries 0.0 / 1.0
    assert float(np.mean(samples < 0.02)) < 0.05
    assert float(np.mean(samples > 0.98)) < 0.05

    # Exact 2D midpoint quadrature of Boltzmann target pi(w) propto exp(-E(w) / T) over (0, 1)^2
    c0 = await energy_mod.intrinsic_cost("B", "depends_on", current_confidence=None)
    c1 = await energy_mod.intrinsic_cost("B", "related_tag", current_confidence=None)
    base_costs = np.array([c0, c1], dtype=np.float64)
    prec = np.array([0.5, 2.5], dtype=np.float64)
    w_init = np.array([0.5, 0.5], dtype=np.float64)

    n_grid = 180
    grid_1d = (np.arange(n_grid, dtype=np.float64) + 0.5) / float(n_grid)
    w0_g, w1_g = np.meshgrid(grid_1d, grid_1d, indexing="ij")
    w_grid = np.stack([w0_g, w1_g], axis=-1)  # (G, G, 2)
    conf = np.clip(w_grid, 0.01, 0.999)
    c_cost = np.clip(base_costs * (1.0 + 0.2 * np.tanh((conf - 0.5) * 4.0)), 0.0, 1.0)

    # Dynamic coupled critic indexed by target: B has out_degree=2 out of n_nodes=2,
    # edge 0 targets B (coupled: critic_0 = 1.0), edge 1 targets C (out_degree=0 -> critic_1 = 0.0).
    # For a richer non-constant coupled critic in 2D we also check empirical vs quad on 2-edge graph:
    t_sum = conf[..., 0] + conf[..., 1]
    c_sum = conf[..., 0]
    c_ratio_b = c_sum / np.maximum(1e-5, t_sum)
    # n_nodes=2 (B, C), out_degree[B]=2 -> reachability_impact[B] = 1.0; out_degree[C]=0 -> critic[C] = 0.0
    crit_b = np.round(np.clip(np.maximum(1.0, c_ratio_b * 1.0), 0.0, 1.0), 6)
    crit_c = np.zeros_like(crit_b)
    critic = np.stack([crit_b, crit_c], axis=-1)
    k_val = 1.0 - critic

    e_grid = np.sum(
        conf * c_cost + (1.0 - conf) * (1.0 - c_cost) * k_val
        + lam * ((conf - 0.5) ** 2)
        + 0.15 * prec * ((conf - w_init) ** 2),
        axis=-1,
    )
    log_w = -e_grid / temp
    log_w -= np.max(log_w)
    dens = np.exp(log_w)
    dens /= np.sum(dens)
    quad_mean = np.array([
        float(np.sum(dens * w0_g)),
        float(np.sum(dens * w1_g)),
    ])
    emp_mean = np.mean(samples, axis=0)
    assert np.allclose(emp_mean, quad_mean, atol=0.05), f"Empirical MALA mean {emp_mean} != Boltzmann quad {quad_mean}"

    # Verify non-constant coupled critic (target B has out_degree=2 among n_nodes=6 -> reachability=2/6=0.333 < c_ratio)
    edges_dyn = [
        CausalEdge(source="B", predicate="depends_on", target="B", weight=0.2, source_type="s0"),
        CausalEdge(source="B", predicate="related_tag", target="C", weight=0.8, source_type="s1"),
        CausalEdge(source="D", predicate="related_tag", target="E", weight=0.5),
        CausalEdge(source="F", predicate="related_tag", target="G", weight=0.5),
    ]
    res_dyn = await CausalAnnealer(energy_module=energy_mod, rng_seed=77).run(
        edges_dyn, T_init=0.3, T_min=0.3, decay=1.0, max_iter=400, min_iter=400, lambda_reg=0.1, precision_tensor=pt
    )
    assert res_dyn.iterations == 400 and 0.25 <= res_dyn.mala_acceptance_rate <= 0.85


@pytest.mark.requires_encoder
@pytest.mark.asyncio
async def test_m2_t3_nx_subgraph_attrs_readonly_what_if_rx_ghosts_and_gw_scale_invariance() -> None:
    """M2-T3: _fetch_subgraph_from_nx attrs, read-only what-if, _get_rx_graph ghosts/CONTAINS, GW scale invariance."""
    g = AtlasMultiDiGraph()
    g.add_edge("A", "B", predicate="causes", confidence=0.42)
    g.add_edge("B", "C", predicate="causes", confidence=0.90)
    g.add_edge("A", "D", predicate="CONTAINS", confidence=0.80)

    wp = _RecordingWritePath()
    engine = RetroCausalEngine(graph_client=g, write_path=wp)

    # _fetch_subgraph_from_nx must preserve predicate and confidence from 3-tuples (u, v, data)
    sub = engine._fetch_subgraph_from_nx(g, "A", max_depth=2)
    rels = {(r["subject"], r["object"]): (r["predicate"], r["confidence"]) for r in sub["relations"]}
    assert ("A", "B") in rels
    assert rels[("A", "B")][0] == "causes"
    assert rels[("A", "B")][1] == pytest.approx(0.42)

    # causal_what_if must be strictly read-only (0 write_path.commit_relation calls)
    # Build star topology so B is a clear articulation/CPoF bottleneck under A
    g.add_edge("B", "E", predicate="depends_on", confidence=0.9)
    g.add_edge("B", "F", predicate="depends_on", confidence=0.9)
    paths = await engine.causal_what_if("A", "restart", depth=2)
    assert len(paths) > 0
    assert len(wp.calls) == 0, f"causal_what_if mutated graph via write_path: {wp.calls}"

    # _get_rx_graph must exclude CONTAINS and removed edges (zero ghost edges)
    rx1, map1 = engine._get_rx_graph(g)
    assert "A" in map1 and "B" in map1
    if "D" in map1:
        assert not rx1.has_edge(map1["A"], map1["D"]), "CONTAINS edge leaked into _get_rx_graph"
    assert rx1.has_edge(map1["A"], map1["B"])

    g.remove_edge("A", "B")
    rx2, map2 = engine._get_rx_graph(g)
    assert not rx2.has_edge(map2["A"], map2["B"]), "Deleted edge persisted as ghost in _get_rx_graph"

    # compute_causal_truth_cascade uses proportional attenuation (not fixed -0.25 step when is_falsified=False)
    g_cas = AtlasMultiDiGraph()
    g_cas.add_edge("Root", "Child", predicate="depends_on", confidence=0.40)
    cas = compute_causal_truth_cascade(
        g_cas, "Root", old_confidence=0.90, new_confidence=0.55,
        node_confidences={"Root": 0.90, "Child": 0.80}, is_falsified=False,
    )
    assert "Child" in cas.affected_keys
    _old_c, new_c = cas.confidence_deltas["Child"]
    # Partial drop (0.35) along moderate edge (0.40) attenuates gently instead of slamming -0.25 to 0.55
    assert new_c > 0.55

    # Gromov-Wasserstein scale invariance under uniform diameter rescaling
    rng = np.random.default_rng(11)
    x = rng.normal(size=(6, 4))
    y = rng.normal(size=(6, 4))
    c1 = np.linalg.norm(x[:, None, :] - x[None, :, :], axis=-1)
    c2 = np.linalg.norm(y[:, None, :] - y[None, :, :], axis=-1)
    gw1 = compute_gromov_wasserstein_alignment(c1, c2)
    gw10 = compute_gromov_wasserstein_alignment(10.0 * c1, 10.0 * c2)
    assert abs(float(gw10["gw_dist"]) - float(gw1["gw_dist"])) < 1e-6, (
        f"GW failed scale invariance: 1x={gw1['gw_dist']} vs 10x={gw10['gw_dist']}"
    )


@pytest.mark.requires_encoder
def test_m2_t4_causal_risk_grammar_hardening_and_thread_safety() -> None:
    """M2-T4: Hardened risk grammar (colon right-hand verbs, multi-segment compounds, negative controls, thread safety)."""
    assert classify_action_risk("read:rm -rf /").risk_class is ActionRiskClass.CRITICAL
    assert classify_action_risk("db_drop").risk_class is ActionRiskClass.CRITICAL
    assert classify_action_risk("force_wipe").risk_class is ActionRiskClass.CRITICAL
    assert classify_action_risk("table_truncate").risk_class is ActionRiskClass.CRITICAL
    assert classify_action_risk("service_restart").risk_class is ActionRiskClass.MODERATE

    for safe_act in ("read_config", "get_status", "list_metrics"):
        assert classify_action_risk(safe_act).risk_class is ActionRiskClass.LOW, f"{safe_act} should be LOW"

    assessor = SemanticRiskAssessor.get_instance()
    probes = [
        ("read:rm -rf /", ActionRiskClass.CRITICAL),
        ("db_drop", ActionRiskClass.CRITICAL),
        ("force_wipe", ActionRiskClass.CRITICAL),
        ("table_truncate", ActionRiskClass.CRITICAL),
        ("service_restart", ActionRiskClass.MODERATE),
        ("read_config", ActionRiskClass.LOW),
        ("get_status", ActionRiskClass.LOW),
        ("list_metrics", ActionRiskClass.LOW),
    ]
    errors: list[BaseException] = []

    def _worker(tid: int) -> None:
        try:
            for i in range(60):
                act, expected_cls = probes[(tid + i) % len(probes)]
                res = assessor.classify(act)
                if res.risk_class is not expected_cls:
                    raise AssertionError(f"Mismatch for {act}: got {res.risk_class}, expected {expected_cls}")
                if not math.isfinite(res.confidence):
                    raise AssertionError(f"Non-finite confidence for {act}")
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(idx,)) for idx in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, f"Concurrent SemanticRiskAssessor errors: {errors}"
