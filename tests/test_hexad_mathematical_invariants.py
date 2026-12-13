"""V279 First-Principles Audit: Mathematical Invariants of the 6 AGI Hexad Pillars (C++23)."""
from __future__ import annotations

import pathlib
import time

import numpy as np

from atlas_memory.math.cpp23.bridge import (
    cpp23_hierarchical_jepa_step,
    cpp23_hopfield_retrieve,
    cpp23_latent_mcts_search,
    cpp23_notears_causal_discover,
    cpp23_ttt_spectral_metrics,
    is_cpp23_available,
)
from atlas_memory.math.manifolds import StiefelManifoldProjector
from atlas_memory.spec.models import ProcedureStep, StandardProcedure
from atlas_memory.substrate.write_tx import DoyleJTMSCascade


def test_pillar1_and_5_active_inference_mcts_and_cpof_avoidance() -> None:
    """Pillar 1 & 5: G(pi) balances exploration vs exploitation, avoids CPoF hazards, < 1.0 ms."""
    assert is_cpp23_available()
    rng = np.random.default_rng(7)
    d_state, d_action, n_actions = 32, 32, 4

    s0 = rng.standard_normal(d_state).astype(np.float32)
    s0 /= np.linalg.norm(s0)
    c_star = np.zeros(d_state, dtype=np.float32)
    c_star[0] = 1.0

    # Action 0: high hazard (CPoF); Action 1: low hazard pragmatic; Action 2: high epistemic prior
    actions = np.zeros((n_actions, d_action), dtype=np.float32)
    actions[0, 0] = 1.0
    actions[1, 0] = 0.8
    actions[2, 5] = 1.0
    actions[3, 10] = 1.0
    for i in range(n_actions):
        actions[i] /= np.linalg.norm(actions[i]) + 1e-9

    hazards = np.array([0.95, 0.05, 0.05, 0.20], dtype=np.float32)
    epistemic_priors = np.array([0.05, 0.10, 0.95, 0.20], dtype=np.float32)

    w_s = np.eye(d_state, dtype=np.float32) * 0.5
    w_a = np.eye(d_state, dtype=np.float32) * 0.5
    bias = np.zeros(d_state, dtype=np.float32)

    # High-epistemic regime (high F_t) -> prefers exploration (action 2) over hazard (action 0)
    t0 = time.perf_counter()
    policy_exp, probs_exp, g_exp, _prag, _haz, _epi = cpp23_latent_mcts_search(
        s0=s0, c_star=c_star, actions=actions,
        action_hazards=hazards, action_epistemic_priors=epistemic_priors,
        w_s=w_s, w_a=w_a, bias=bias,
        n_sims=64, max_depth=3, c_puct=1.4, gamma=0.95,
        w_prag=0.3, w_haz=2.5, w_epist=2.0,
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert dt_ms < 1.0, f"MCTS took {dt_ms:.3f} ms (>= 1.0 ms)"
    assert policy_exp[0] != 0, "MCTS must avoid high-hazard CPoF action 0"
    assert probs_exp[2] > probs_exp[0]

    # Low-F_t exploitation regime -> prefers pragmatic safe action 1
    policy_prag, probs_prag, _g, _p, _h, _e = cpp23_latent_mcts_search(
        s0=s0, c_star=c_star, actions=actions,
        action_hazards=hazards, action_epistemic_priors=epistemic_priors,
        w_s=w_s, w_a=w_a, bias=bias,
        n_sims=64, max_depth=3, c_puct=1.4, gamma=0.95,
        w_prag=3.0, w_haz=2.5, w_epist=0.1,
    )
    assert policy_prag[0] != 0
    assert probs_prag[1] > probs_prag[0]


def test_pillar2_stiefel_manifold_orthonormality_evr_and_zst_roundtrip(tmp_path: pathlib.Path) -> None:
    """Pillar 2: St(512,64)xSt(64,32) strict orthonormality < 1e-5, positive EVR gain, lossless .zst persistence."""
    proj = StiefelManifoldProjector(seed=279)
    assert proj.compute_orthogonality_error() < 1e-5

    # Generate structured low-rank 512-D manifold samples aligned along a 24-D subspace
    rng = np.random.default_rng(279)
    basis = rng.standard_normal((512, 24))
    q_basis, _ = np.linalg.qr(basis)
    coeffs = rng.standard_normal((40, 24)) * 3.0
    x_512 = coeffs @ q_basis.T + 0.02 * rng.standard_normal((40, 512))

    stats = proj.adapt_manifold(x_512, lr=0.05, steps=25)
    assert stats["evr_gain"] > 0.0, f"Expected positive EVR gain, got {stats}"
    assert stats["orthogonality_error"] < 1e-5

    zst_path = tmp_path / "stiefel_projector.zst"
    assert proj.save(zst_path)
    loaded = StiefelManifoldProjector.load(zst_path)
    assert loaded.compute_orthogonality_error() < 1e-5
    assert np.allclose(proj.p_512_64, loaded.p_512_64, atol=1e-12)
    assert np.allclose(proj.p_64_32, loaded.p_64_32, atol=1e-12)


def test_pillar3_notears_blind_hostage_causal_recovery() -> None:
    """Pillar 3: NOTEARS blind test — zero matrix, Gaussian noise, and 2-hop chain A ->(+) B ->(-) C with confounder."""
    # (a) Zero matrix -> 0 edges
    zeros = np.zeros((100, 8), dtype=np.float32)
    w_z, h_z, _ = cpp23_notears_causal_discover(zeros[:-1], zeros[1:], lambda_l1=0.05)
    assert h_z < 1e-5
    assert int(np.sum(np.abs(w_z) > 0.05)) == 0

    # (b) Independent Gaussian noise -> 0 edges
    rng = np.random.default_rng(123)
    noise = rng.standard_normal((250, 8)).astype(np.float32) * 0.2
    w_n, h_n, _ = cpp23_notears_causal_discover(noise[:-1], noise[1:], lambda_l1=0.15, tau_te=0.25)
    assert h_n < 1e-5
    assert int(np.sum(np.abs(w_n) > 0.1)) == 0

    # (c) Synthetic 2-hop causal chain A(0) ->(+) B(1) ->(-) C(2) with confounder U(3)
    n_t = 300
    u = rng.standard_normal(n_t) * 0.3
    a = rng.standard_normal(n_t) + 0.2 * u
    b = np.zeros(n_t)
    c = np.zeros(n_t)
    for t in range(1, n_t):
        b[t] = 0.85 * a[t - 1] + 0.1 * u[t - 1] + 0.05 * rng.standard_normal()
        c[t] = -0.80 * b[t - 1] + 0.1 * u[t - 1] + 0.05 * rng.standard_normal()
    z = np.stack([a, b, c, u], axis=1).astype(np.float32)
    w_c, h_c, _ = cpp23_notears_causal_discover(z[:-1], z[1:], lambda_l1=0.02, max_iter=40, tau_te=0.05)
    assert h_c < 1e-5
    assert w_c[0, 1] > 0.1, f"Failed to recover A ->(+) B: W[0,1]={w_c[0, 1]}"
    assert w_c[1, 2] < -0.1, f"Failed to recover B ->(-) C: W[1,2]={w_c[1, 2]}"


def test_pillar4_hierarchical_jepa_hopfield_and_spectral_rank() -> None:
    """Pillar 4: JEPA timescale separation ds0 > ds1 > ds2, unit sphere norm, Hopfield energy descent, dynamic rank."""
    rng = np.random.default_rng(42)
    d = 32
    s0 = rng.standard_normal(d).astype(np.float32)
    s0 /= np.linalg.norm(s0)
    s1 = s0.copy()
    s2 = s0.copy()
    a_t = rng.standard_normal(d).astype(np.float32)
    a_t /= np.linalg.norm(a_t)

    w_s = np.eye(d, dtype=np.float32) * 0.8
    w_a = rng.standard_normal((d, d)).astype(np.float32) * 0.35
    bias = np.zeros(d, dtype=np.float32)
    w_val = rng.standard_normal(d).astype(np.float32) * 0.1

    ns0, ns1, ns2, _f_hier, _rew, _unc = cpp23_hierarchical_jepa_step(
        s0, s1, s2, a_t, w_s, w_a, bias, w_val,
        alpha_res=0.5, kappa1=0.125, kappa2=0.015625,
    )
    for vec in (ns0, ns1, ns2):
        assert np.isclose(np.linalg.norm(vec), 1.0, atol=1e-4)

    ds0 = float(np.linalg.norm(ns0 - s0))
    ds1 = float(np.linalg.norm(ns1 - s1))
    ds2 = float(np.linalg.norm(ns2 - s2))
    assert ds0 > ds1 > ds2, f"Expected timescale separation ds0({ds0}) > ds1({ds1}) > ds2({ds2})"

    # Hopfield energy descent on S^31
    mem = rng.standard_normal((6, d)).astype(np.float32)
    mem /= np.linalg.norm(mem, axis=1, keepdims=True)
    q = mem[0] + 0.4 * rng.standard_normal(d).astype(np.float32)
    q /= np.linalg.norm(q)
    z_star, e_before = cpp23_hopfield_retrieve(mem, q, beta=6.0)
    assert np.isclose(np.linalg.norm(z_star), 1.0, atol=1e-4)
    _z_star2, e_after = cpp23_hopfield_retrieve(mem, z_star, beta=6.0)
    assert e_after <= e_before + 1e-4

    # Dynamic Roy-Vetterli effective rank > 1.0 on non-degenerate weights
    w_mat = np.eye(d, dtype=np.float32) + 0.25 * rng.standard_normal((d, d)).astype(np.float32)
    eff_rank, sigma_max = cpp23_ttt_spectral_metrics(w_mat)
    assert eff_rank > 5.0 and sigma_max > 0.5


def test_pillar6_l3_sop_compilation_and_popperian_jtms_falsification() -> None:
    """Pillar 6: StandardProcedure with negative delta_F -> latent vector in MCTS -> JTMS falsification."""
    vec = np.zeros(32, dtype=np.float32)
    vec[2] = 1.0
    sop = StandardProcedure(
        procedure_id="sop:v279:failover",
        name="Cluster Failover",
        trigger_pattern="db_timeout",
        steps=[ProcedureStep(tool_name="switch_primary", parameters={"target": "standby"})],
        precondition_predicates=["fact:cluster:primary_healthy"],
        mean_free_energy_delta=-0.42,
        latent_action_vector=vec.tolist(),
        epistemic_status="CORROBORATED",
    )
    assert sop.mean_free_energy_delta < 0.0
    assert len(sop.latent_action_vector) == 32

    class _MockProcStore:
        def __init__(self, proc: StandardProcedure) -> None:
            self.procedures = {proc.procedure_id: proc}

        def falsify_procedure(self, pid: str) -> None:
            p = self.procedures[pid]
            p.popper_falsification_count += 1
            p.epistemic_status = "FALSIFIED"

    store = _MockProcStore(sop)
    falsified = DoyleJTMSCascade().invalidate_fact("fact:cluster:primary_healthy", notify_procedural_store=store)
    assert falsified == ["sop:v279:failover"]
    assert sop.epistemic_status == "FALSIFIED"
    assert sop.popper_falsification_count == 1


def test_stiefel_orthonormal_projection_contract() -> None:
    """Port v265 (Stiefel Manifold): orthonormalna projekcja i wyrocznia St(512->32)."""
    import numpy as np

    from atlas_memory.math.manifolds import (
        get_orthonormal_projection_matrix,
        get_stiefel_projector,
        project_vector_orthonormal,
    )

    mat = get_orthonormal_projection_matrix(512, 32)
    assert mat.shape == (512, 32)
    gram = mat.T @ mat
    assert np.linalg.norm(gram - np.eye(32)) < 1e-12, "P nie jest orthonormalna"
    assert np.allclose(mat, get_stiefel_projector().p_512_32, atol=1e-12), "wyrocznia niekonsistentna"
    vec = np.linspace(-3.0, 3.0, 512)
    out = project_vector_orthonormal(vec, 32)
    assert out.shape == (32,)
    assert np.linalg.norm(out) > 1e-8, "projekcja zera woding"


def test_notears_subspace_lag1_synthetic_contract() -> None:
    """Port v328/v352 (NOTEARS subspace): lag-1 causal edge + acyclicity + REM2 budget."""
    import time

    import numpy as np

    from atlas_memory.math.causal_discovery import discover_causal_dag_subspace
    from atlas_memory.runtime.rpc_sleep import REM2_NOTEARS_BUDGET_MS

    assert REM2_NOTEARS_BUDGET_MS == 400, "budżet rem2 zmieniony"
    rng = np.random.default_rng(1803)
    x_a = rng.normal(size=256)
    x_b = 0.8 * x_a + 0.05 * rng.normal(size=256)  # czynnik Beta zależny od Alfa
    noise = 0.01 * rng.normal(size=(256, 8))
    X = np.column_stack([x_a, x_b, noise])
    t0 = time.perf_counter()
    res = discover_causal_dag_subspace(X, lag=1)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    edges = res.get("edges") or res.get("raw_edges") or []
    assert len(edges) >= 1, f"NOTEARS podprzestrzenny dalej ślepy: {res}"
    assert dt_ms < float(REM2_NOTEARS_BUDGET_MS), f"NOTEARS ponad budżet: {dt_ms:.1f} ms"
    assert res.get("acyclicity_h", res.get("h", 0.0)) == 0.0, "cykl w wyznaczonym DAG"


def test_ppr_budget_scaling_contract() -> None:
    """Port v311 (HippoRAG PPR): skalowanie budżetu/tolerancji na syntetycznych rozmiarach grafu."""
    from atlas_memory.math.ppr import adaptive_ppr_budget, compute_graph_scaled_ppr_budget

    b_small = compute_graph_scaled_ppr_budget(1500)
    b_big = compute_graph_scaled_ppr_budget(5500)
    assert b_small == 12.0, f"podłoga N<2000 = 12.0 ms złamana: {b_small}"
    assert b_big > b_small, "budżet nie skaluje się z rozmiarem grafu"
    assert b_big >= 2.5 * 12.0 - 1e-9, f"skala 2.5*log2(N) złamana: {b_big}"
    a1 = adaptive_ppr_budget(100, 200, tau_base=0.9, gamma=0.5, floor_ms=0.5)
    a2 = adaptive_ppr_budget(1200, 3000, tau_base=0.9, gamma=0.5, floor_ms=0.5)
    assert a2 >= a1 > 0.5, f"adaptive_ppr_budget niemonotoniczny: {a1} -> {a2}"
    assert a2 <= 12.0 + 1e-9, "adaptacyjny budżet ponad sufit 12 ms"
