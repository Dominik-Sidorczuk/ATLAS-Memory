"""V325 First-Principles Mathematical Optimization Verification Suite (Pillars 1-5).

Verifies mathematical first-principles guarantees & Python <-> C++23 isomorphism across:
1. Active Inference (F_hier & MCTS G(pi)) unified in nats + Shannon entropy & log-barrier hazard.
2. Riemannian geometry on S^31 (exponential map, zero radial drift, geodesic distance, adaptive JVP).
3. NOTEARS Pade(6,6) accuracy & gradient recovery > 1.0 without hard clip(W, -1, 1) truncation.
4. L0-TTT C^2-smooth spectral contraction (< 0.95, erank preservation, eigenvalue clusters)
   & Modern Hopfield dimension/capacity-scaled temperature beta_eff(d, M).
5. Adaptive entropy-precision 3-channel fusion (scale invariance & sharp-channel preference)
   & exact 0/1 Knapsack DP + Ibarra-Kim FPTAS beating greedy density counterexamples.
"""
from __future__ import annotations

import math
import pathlib

import numpy as np
import pytest
from scipy.linalg import expm

from atlas_memory.cognition.render import pack_knapsack_01
from atlas_memory.math.cpp23 import bridge as ck
from atlas_memory.math.dynamics import JEPALatentBuffer, numba_jepa_adapt_step, numba_jepa_step
from atlas_memory.math.manifolds import (
    geodesic_angles,
    geodesic_distance,
    geodesic_leaky_step,
    hopfield_effective_beta,
    riemannian_exp_map,
    riemannian_geodesic_interpolate,
)
from atlas_memory.math.mcts import LatentMCTSPlanner, hazard_barrier_nats
from atlas_memory.math.optimization import CandidateSoABatch, TensorRetrievalFuser
from atlas_memory.math.ttt import _smooth_spectral_contract_matrix, numba_ttt_fast_weight_adapt_step
from atlas_memory.spec.models import ActionPlan

SRC_ROOT = pathlib.Path(__file__).resolve().parents[1] / "src" / "atlas_memory"


@pytest.mark.requires_encoder
def test_pillar1a_shannon_entropy_replaces_polynomial_proxy_and_unifies_nats() -> None:
    """Filar 1A: Zero 4*(h^2-0.5)^2 proxy in src/, Shannon entropy in [0,1], Python==C++23 f_hier in nats."""
    for p in SRC_ROOT.rglob("*.py"):
        txt = p.read_text(encoding="utf-8")
        assert "h**2 - 0.5" not in txt, f"Found legacy uncertainty proxy in {p}"
        assert "4.0 * (h" not in txt, f"Found legacy 4*(h^2-0.5)^2 proxy in {p}"

    for p_hdr in (SRC_ROOT / "core" / "kernels").glob("*.hpp"):
        txt_h = p_hdr.read_text(encoding="utf-8")
        assert "4.0f * dev * dev" not in txt_h, f"Found legacy C++ proxy in {p_hdr}"

    rng = np.random.default_rng(32501)
    s0 = rng.normal(size=(1, 32)).astype(np.float32)
    s0 /= np.linalg.norm(s0)
    s1 = s0.copy()
    s2 = s0.copy()
    w_s = np.zeros((32, 32), dtype=np.float32)
    w_a = np.eye(32, dtype=np.float32)[:16, :]
    w_val = np.ones(32, dtype=np.float32) * 0.1

    # Flat activation (h=0) -> uniform attention -> normalized entropy == 1.0
    ns0_u, ns1_u, ns2_u, f_u, _, unc_u = ck.cpp23_hierarchical_jepa_step(
        s0, s1, s2, np.zeros((1, 16), dtype=np.float32),
        w_s, w_a, np.zeros(32, dtype=np.float32), w_val,
    )
    assert unc_u == pytest.approx(1.0, abs=1e-5)
    assert f_u == pytest.approx(math.log(32.0), abs=1e-3)

    # Selective spike on single dimension -> entropy drops sharply < 1.0
    a_spike = np.zeros((1, 16), dtype=np.float32)
    a_spike[0, 0] = 3.0
    ns0_s, ns1_s, ns2_s, f_s, _, unc_s = ck.cpp23_hierarchical_jepa_step(
        s0, s1, s2, a_spike, w_s, w_a, np.zeros(32, dtype=np.float32), w_val,
    )
    assert 0.0 < unc_s < unc_u
    d01 = float(geodesic_distance(ns0_s.ravel(), ns1_s.ravel()))
    d12 = float(geodesic_distance(ns1_s.ravel(), ns2_s.ravel()))
    expected_f = unc_s * math.log(32.0) + 2.0 * (math.sin(0.5 * d01) ** 2) + (math.sin(0.5 * d12) ** 2)
    assert f_s == pytest.approx(expected_f, abs=1e-4)

    # JEPALatentBuffer with M >= 2 patterns computes real Hopfield attention Shannon entropy
    buf = JEPALatentBuffer(state_dim=32, action_dim=16, seed=325)
    for _k in range(4):
        v = rng.normal(size=32)
        v /= np.linalg.norm(v)
        buf.record_state(v)
    tr = buf.predict_transition(buf.current_state, ActionPlan(name="explore_entropy"))
    assert 0.0 <= tr.uncertainty <= 1.0
    assert buf._last_hopfield_entropy_nats >= 0.0
    assert tr.predicted_state.energy_score >= 0.0


def test_pillar1b_mcts_free_energy_nats_and_log_barrier_hazard() -> None:
    """Filar 1B: Log-barrier + Lagrange hazard penalty strictly convex in nats, B(0)=0, continuous monotonicity."""
    assert hazard_barrier_nats(0.0) == pytest.approx(0.0, abs=1e-12)
    hs = [0.0, 0.1, 0.3, 0.5, 0.7, 0.85, 0.95]
    bars = [hazard_barrier_nats(h) for h in hs]
    assert all(math.isfinite(b) for b in bars)
    assert all(bars[i] < bars[i + 1] for i in range(len(bars) - 1))
    # Super-linear growth beyond h_safe=0.50
    assert (bars[5] - bars[4]) > 3.0 * (bars[2] - bars[1])

    planner = LatentMCTSPlanner()
    rng = np.random.default_rng(32502)
    s = rng.normal(size=32)
    c_star = rng.normal(size=32)
    res0 = planner.compute_step_free_energy(s, c_star, action_hazard=0.0, action_epistemic=0.3)
    res_hi = planner.compute_step_free_energy(s, c_star, action_hazard=0.85, action_epistemic=0.3)
    d_sc = float(geodesic_distance(s / np.linalg.norm(s), c_star / np.linalg.norm(c_star)))
    assert res0["pragmatic_risk"] == pytest.approx(math.sin(0.5 * d_sc) ** 2, abs=1e-6)
    assert res0["hazard_cost"] == pytest.approx(0.0, abs=1e-12)
    assert res_hi["hazard_cost"] > 2.0
    assert res_hi["step_g"] - res0["step_g"] == pytest.approx(0.30 * res_hi["hazard_cost"], abs=1e-6)


def test_pillar2_riemannian_exp_map_geodesic_metric_and_jvp_adaptation() -> None:
    """Filar 2: Exact unit-norm preservation over 100 steps, geodesic_distance==geodesic_angles, & JVP convergence."""
    rng = np.random.default_rng(32503)
    s = rng.normal(size=32)
    s /= np.linalg.norm(s)

    # 100 consecutive geodesic exp-map steps stay strictly on S^31 with zero radial drift
    cur = s.copy()
    for _ in range(100):
        g = rng.normal(size=32)
        nxt = riemannian_exp_map(cur, g, step_scale=0.35)
        assert abs(float(np.linalg.norm(nxt)) - 1.0) < 1e-12
        cur = nxt

    # SLERP geodesic interpolation endpoint & midpoint properties
    a = np.zeros(32)
    a[0] = 1.0
    b = np.zeros(32)
    b[1] = 1.0
    mid = riemannian_geodesic_interpolate(a, b, 0.5)
    assert geodesic_distance(a, mid) == pytest.approx(math.pi / 4.0, abs=1e-12)
    assert geodesic_distance(b, mid) == pytest.approx(math.pi / 4.0, abs=1e-12)

    # Geodesic metric agrees with geodesic_angles across orthogonal, near-parallel, antipodal
    for ang in (0.0, 1e-5, math.pi / 6.0, math.pi / 2.0, math.pi - 1e-4, math.pi):
        u = np.zeros(32)
        v = np.zeros(32)
        u[0] = 1.0
        v[0] = math.cos(ang)
        v[1] = math.sin(ang)
        d1 = geodesic_distance(u, v)
        d2 = float(geodesic_angles(u, v))
        assert d1 == pytest.approx(ang, abs=1e-10)
        assert d1 == pytest.approx(d2, abs=1e-10)

    # Pure Python Riemannian _numba_jepa_step_impl and geodesic JVP adaptation reduce geodesic error
    w_s = (0.8 * np.eye(32)).astype(np.float64)
    w_a = (0.1 * rng.normal(size=(16, 32))).astype(np.float64)
    bias = np.zeros(32, dtype=np.float64)
    w_val = (0.1 * np.ones((32, 1))).astype(np.float64)
    act = rng.normal(size=(1, 16)).astype(np.float64)
    tgt = rng.normal(size=32)
    tgt /= np.linalg.norm(tgt)
    pred0, _, unc0 = numba_jepa_step(s.reshape(1, -1), act, w_s, w_a, bias, w_val)
    assert 0.0 <= unc0 <= 1.0
    err0 = float(geodesic_distance(pred0.ravel(), tgt))
    for _ in range(15):
        loss = numba_jepa_adapt_step(s.reshape(1, -1), act, tgt, w_s, w_a, bias, lr=0.1, weight_decay=0.0)
        assert math.isfinite(loss) and loss >= 0.0
    pred1, _, _ = numba_jepa_step(s.reshape(1, -1), act, w_s, w_a, bias, w_val)
    err1 = float(geodesic_distance(pred1.ravel(), tgt))
    assert err1 < err0
    assert geodesic_leaky_step(0.5) == pytest.approx(math.log(2.0), rel=1e-9)
    assert geodesic_leaky_step(0.0) == 0.0


def test_pillar3_notears_pade66_oracle_and_strong_edge_without_clip() -> None:
    """Filar 3: Pade(6,6) matches scipy.linalg.expm to < 1e-10 & discovers strong SEM edge > 1.0 (no clip[-1,1])."""
    rng = np.random.default_rng(32504)
    for dim in (8, 16, 32):
        w = rng.normal(scale=0.3, size=(dim, dim))
        np.fill_diagonal(w, 0.0)
        m = w * w
        h_ref = float(np.trace(expm(m)) - dim)
        h_pade = ck.cpp23_notears_expm_h(w)
        assert abs(h_pade - h_ref) / max(1.0, h_ref) < 1e-10

    # SEM with W_{0,1} = 1.35 (> 1.0!): old hard clip(W, -1, 1) capped this at <= 1.0
    n_steps = 600
    z = rng.normal(size=(n_steps + 1, 6)).astype(np.float64)
    z[1:, 1] = 1.35 * z[:-1, 0] + 0.05 * rng.normal(size=n_steps)
    z[1:, 2] = 0.70 * z[:-1, 1] + 0.05 * rng.normal(size=n_steps)
    w_est, h_est, _ = ck.cpp23_notears_causal_discover(
        z[:-1].astype(np.float32),
        z[1:].astype(np.float32),
        lambda_l1=0.02,
        max_iter=20,
    )
    assert float(w_est[0, 1]) > 1.05, f"Expected |W[0,1]| > 1.0 without hard clip, got {w_est[0, 1]:.4f}"
    assert float(w_est[1, 2]) > 0.55
    assert 0.0 <= float(h_est) < 1e-5


def test_pillar4_ttt_smooth_spectral_contraction_and_hopfield_dim_scaling() -> None:
    """Filar 4: C^2 smooth TTT contraction preserves erank & handles singular clusters; Hopfield beta_eff(d,M)."""
    # 1. C^2 continuity across sigma_0 = 0.80 and strict < 0.95 ceiling without erank collapse
    sigmas = [0.50, 0.79, 0.80, 0.81, 0.95, 1.50, 5.0]
    phis = []
    eranks_before = []
    eranks_after = []
    rng = np.random.default_rng(32505)
    u_ortho, _ = np.linalg.qr(rng.normal(size=(16, 16)))
    v_ortho, _ = np.linalg.qr(rng.normal(size=(16, 16)))
    rel_spec = np.geomspace(1.0, 0.25, 16)
    for sig in sigmas:
        s_vec = sig * rel_spec
        w = (u_ortho @ np.diag(s_vec) @ v_ortho).astype(np.float64)
        p_b = s_vec / np.sum(s_vec)
        eranks_before.append(float(np.exp(-np.sum(p_b * np.log(p_b)))))
        _smooth_spectral_contract_matrix(w)
        sv = np.linalg.svd(w, compute_uv=False)
        phis.append(float(sv[0]))
        p_a = sv / np.sum(sv)
        eranks_after.append(float(np.exp(-np.sum(p_a * np.log(p_a)))))

    assert phis[0] == pytest.approx(0.50, abs=1e-12)
    assert phis[1] == pytest.approx(0.79, abs=1e-12)
    assert phis[2] == pytest.approx(0.80, abs=1e-12)
    assert all(0.80 < phi < 0.95 for phi in phis[3:])
    assert phis == sorted(phis)
    for eb, ea in zip(eranks_before, eranks_after, strict=True):
        assert abs(ea - eb) < 1e-6

    # Clustered singular values [1.50, 1.49] in C++23 Jacobi + smooth contraction < 0.95
    w_cluster = np.diag(np.array([1.50, 1.49] + [0.4] * 14, dtype=np.float32))
    x = rng.normal(size=(2, 32)).astype(np.float32)
    tk = np.eye(32, 16, dtype=np.float32) * 0.2
    tv = np.eye(32, 16, dtype=np.float32) * 0.2
    tq = np.eye(32, 16, dtype=np.float32) * 0.2
    w_py = w_cluster.astype(np.float64).copy()
    ck.cpp23_ttt_adapt_step(x, tk, tv, tq, w_cluster, lr=0.05, weight_decay=0.01, lambda_iso=0.05)
    numba_ttt_fast_weight_adapt_step(
        x.astype(np.float64), tk.astype(np.float64), tv.astype(np.float64), tq.astype(np.float64),
        w_py, lr=0.05, weight_decay=0.01, lambda_iso=0.05,
    )
    assert float(np.linalg.svd(w_cluster, compute_uv=False)[0]) < 0.95
    assert float(np.linalg.svd(w_py, compute_uv=False)[0]) < 0.95

    # Krylov-Lanczos d=64 accuracy (last-axis spike & clustered spectrum) + sub-0.5ms speed
    import time as _time
    w_spike64 = np.diag(np.array([0.0] * 63 + [1.5], dtype=np.float32))
    w_clust64 = np.diag(np.linspace(1.5, 1.4, 64, dtype=np.float32))
    x64 = rng.normal(size=(1, 64)).astype(np.float32)
    eye64 = (0.2 * np.eye(64, dtype=np.float32))
    ck.cpp23_ttt_adapt_step(x64, eye64, eye64, eye64, w_spike64, lr=0.05, weight_decay=0.01, lambda_iso=0.05)
    t_l0 = _time.perf_counter()
    ck.cpp23_ttt_adapt_step(x64, eye64, eye64, eye64, w_clust64, lr=0.05, weight_decay=0.01, lambda_iso=0.05)
    dt_64_ms = (_time.perf_counter() - t_l0) * 1000.0
    assert float(np.linalg.svd(w_spike64, compute_uv=False)[0]) < 0.95
    assert float(np.linalg.svd(w_clust64, compute_uv=False)[0]) < 0.95
    assert dt_64_ms < 0.5, f"Krylov-Lanczos d=64 adapt_step too slow: {dt_64_ms:.3f}ms"

    # 2. Modern Hopfield beta_eff(d, M): variance of logits stays O(1) across dims {16, 32, 64, 128}
    assert hopfield_effective_beta(32, 1) == pytest.approx(8.0, abs=1e-9)
    logit_stds = []
    for dim in (16, 32, 64, 128):
        p_mat = rng.normal(size=(64, dim)).astype(np.float32)
        p_mat /= np.linalg.norm(p_mat, axis=1, keepdims=True)
        q_vec = p_mat[0].copy()
        beta_eff = hopfield_effective_beta(dim, k_mem=64)
        # Random orthogonal-ish attractors index 1..63 have dot ~ N(0, 1/d)
        dots = p_mat[1:] @ q_vec
        logit_stds.append(float(np.std(beta_eff * dots)))
        z_star, e_hop = ck.cpp23_hopfield_retrieve(p_mat, q_vec, beta=None, alpha_hop=0.35)
        assert abs(float(np.linalg.norm(z_star)) - 1.0) < 1e-5
        assert 0.0 <= e_hop <= 1.0 and float(np.dot(z_star, p_mat[0])) > 0.95
    assert max(logit_stds) / min(logit_stds) < 1.5, f"Logit std drifted across dimensions: {logit_stds}"


def test_pillar5_adaptive_entropy_fusion_and_exact_dp_knapsack() -> None:
    """Filar 5: Scale-invariant sharp-channel fusion precision & exact 0/1 DP beats greedy knapsack counterexample."""
    # A) Channel fusion: uniform DEFAULT_CHANNEL_WEIGHTS=[0.25]*4, scale invariance & entropy adaptation
    assert np.allclose(TensorRetrievalFuser.DEFAULT_CHANNEL_WEIGHTS, np.full(4, 0.25), atol=1e-9)

    n = 8
    # Channel 0 (BM25): sharp single winner -> low entropy -> HIGH precision
    bm25 = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    # Channel 2 (PPR): flat/noisy uniform scores -> max entropy -> LOW precision
    ppr = np.full(n, 0.6, dtype=np.float32)
    dense = np.zeros(n, dtype=np.float32)
    mask = np.full(n, 7, dtype=np.uint8)

    pi_1x = TensorRetrievalFuser.compute_channel_entropy_precisions(bm25, dense, ppr, mask)
    pi_10x = TensorRetrievalFuser.compute_channel_entropy_precisions(bm25 * 10.0, dense, ppr * 10.0, mask)
    assert pi_1x[0] > 2.5 * pi_1x[2], f"Expected sharp BM25 pi > 2.5x flat PPR pi, got {pi_1x}"
    assert np.allclose(pi_1x, pi_10x, rtol=1e-4)

    # Unanimous high dense scores preserve consensus recall across both candidates
    unanimous_batch = CandidateSoABatch(
        keys=["fact:consensus", "fact:dense_only"],
        vectors=np.ones((2, 32), dtype=np.float32) / math.sqrt(32.0),
        raw_bm25=np.zeros(2, dtype=np.float32),
        raw_dense=np.array([0.81, 0.81], dtype=np.float32),
        raw_ppr=np.array([0.64, 0.0], dtype=np.float32),
        channel_mask=np.array([6, 2], dtype=np.uint8),
        confidences=np.ones(2, dtype=np.float32),
        timestamps=np.zeros(2, dtype=np.float64),
        cpof_severities=np.zeros(2, dtype=np.float32),
        token_counts=np.full(2, 20, dtype=np.int32),
    )
    assert len(TensorRetrievalFuser.fuse_soa(unanimous_batch, token_budget=1000)) == 2

    batch = CandidateSoABatch(
        keys=[f"doc-{i}" for i in range(n)],
        vectors=np.ones((n, 32), dtype=np.float32) / math.sqrt(32.0),
        raw_bm25=bm25.copy(),
        raw_dense=np.array([0.05, 0.90, 0.89, 0.88, 0.87, 0.86, 0.85, 0.84], dtype=np.float32),
        raw_ppr=ppr.copy(),
        channel_mask=mask.copy(),
        confidences=np.ones(n, dtype=np.float32),
        timestamps=np.zeros(n, dtype=np.float64),
        cpof_severities=np.zeros(n, dtype=np.float32),
        token_counts=np.full(n, 40, dtype=np.int32),
    )
    winners = TensorRetrievalFuser.fuse_soa(batch, token_budget=500)
    assert len(winners) > 0 and winners[0] == 0

    # B) Knapsack counterexample killing greedy density (v/w):
    # Item A: tiny high-density decoy (score=2.0, short object -> ~11 tokens, density ~ 0.18)
    # Item B: massive high-value payload (score=10.0, ~95 tokens, density ~ 0.105)
    # Budget = 100 tokens (< 11 + 95): greedy picks A (total 2.0), exact DP MUST pick B (total 10.0).
    rec_a = {
        "key": "decoy",
        "subject": "decoy_a",
        "object": "alpha_item",
        "score": 2.0,
    }
    rec_b = {
        "key": "target",
        "subject": "target_b",
        "object": "x" * 310,
        "score": 10.0,
    }
    packed_no_q = pack_knapsack_01([rec_a, rec_b], budget=100, query="")
    assert [r["key"] for r in packed_no_q] == ["target"]

    packed_with_q = pack_knapsack_01([rec_a, rec_b], budget=100, query="alpha")
    # Even with +35% lemma bonus on decoy_a (2.0 * 1.35 = 2.70), exact DP picks target_b (10.0)
    assert [r["key"] for r in packed_with_q] == ["target"]

    # Large budget > 8192 triggers C++23 Ibarra-Kim FPTAS (not greedy) with (1 - eps) * OPT guarantee
    vals_big = np.array([100.0, 2.0, 99.0, 4.0], dtype=np.float32)
    wts_big = np.array([8500, 10, 8400, 200], dtype=np.int32)
    picked_fptas = ck.cpp23_knapsack_pack(vals_big, wts_big, budget=9000)
    assert int(np.sum(wts_big[picked_fptas])) <= 9000
    assert float(np.sum(vals_big[picked_fptas])) >= 0.98 * 104.0

    # Python FPTAS solver in render.py at budget=5000 (> 4096) also beats greedy
    recs_big = [
        {
            "key": f"big_{i}",
            "subject": f"topic_{i}_{chr(97 + i)}",
            "object": f"unique_content_{i}_" + ("z" * 1150),
            "score": float(10 + i),
        }
        for i in range(20)
    ]
    packed_big = pack_knapsack_01(recs_big, budget=5000, query="")
    assert len(packed_big) > 0 and sum(r["score"] for r in packed_big) >= 200.0
