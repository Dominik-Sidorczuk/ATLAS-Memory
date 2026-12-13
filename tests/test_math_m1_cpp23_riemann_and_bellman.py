"""Cycle M1 (Math Ring 1): C++23 kernels, Riemannian geometry, MCTS Bellman & Lie-Stiefel tests."""
from __future__ import annotations

import math
import threading

import numpy as np
import pytest

from atlas_memory.math.cpp23.bridge import (
    bind_native_lib,
    cpp23_hierarchical_jepa_step,
    cpp23_hopfield_retrieve,
    cpp23_jepa_step,
    cpp23_latent_mcts_search,
    cpp23_soa_tensor_fuse,
    cpp23_stiefel_project_batch,
    cpp23_ttt_forward,
    get_cpp23_lib,
    is_cpp23_available,
)
from atlas_memory.math.dynamics import JEPALatentBuffer
from atlas_memory.math.lie_jepa import (
    cayley_orthogonal_matrix,
    compose_skew_generator,
    fit_lie_generator_batch,
    init_lie_generator_basis,
    project_skew_symmetric,
    riemannian_lie_update,
)
from atlas_memory.math.manifolds import (
    DeterministicFallbackEncoder,
    StiefelManifoldProjector,
    geodesic_leaky_step,
    parallel_transport,
    project_tangent_sphere,
    riemannian_exp_map,
    riemannian_geodesic_interpolate,
    riemannian_log_map,
    spherical_normalize,
)
from atlas_memory.spec.models import ActionPlan


def _oracle_mcts_step(
    parent_state: np.ndarray,
    action_vec: np.ndarray,
    w_s: np.ndarray,
    w_a: np.ndarray,
    bias: np.ndarray,
    c_star_u: np.ndarray,
    haz: float,
    epi: float,
    w_prag: float,
    w_haz: float,
    w_epist: float,
) -> tuple[np.ndarray, float]:
    """Float64 oracle matching C++23 mcts_riemannian_transition + step_g."""
    raw = (
        bias.astype(np.float64)
        + parent_state.astype(np.float64) @ w_s.astype(np.float64)
        + action_vec.astype(np.float64) @ w_a.astype(np.float64)
    )
    h = np.tanh(raw)
    next_s = riemannian_exp_map(
        parent_state.astype(np.float64),
        h,
        step_scale=geodesic_leaky_step(0.5),
        clamp_half_pi=True,
    )
    chord_sq = float(np.sum((next_s - c_star_u) ** 2))
    d_geo = 2.0 * math.asin(min(1.0, max(0.0, 0.5 * math.sqrt(chord_sq))))
    prag = math.sin(0.5 * d_geo) ** 2
    hc = min(max(float(haz), 0.0), 1.0 - 1e-4)
    ov = max(0.0, hc - 0.50)
    haz_bar = -math.log(1.0 - hc) + 2.0 * ov * ov
    step_g = float(w_prag * prag + w_haz * haz_bar - w_epist * float(epi))
    return next_s.astype(np.float32), step_g


def test_m1_t1_mcts_exact_bellman_backup_and_numpy_isomorphism() -> None:
    """M1-T1: Exact Bellman backup, zero double-counting of G, non-zero zero-epi prior & C++/NumPy parity."""
    assert is_cpp23_available() is True

    d = 32
    s0 = np.zeros(d, dtype=np.float32)
    s0[1] = 1.0
    c_star = np.zeros(d, dtype=np.float32)
    c_star[0] = 1.0

    # Action 0: high hazard (0.85) steering directly toward c_star (low pragmatic leaf cost);
    # Action 1: low hazard (0.05) staying away from c_star (moderate pragmatic leaf cost).
    actions = np.zeros((2, d), dtype=np.float32)
    actions[0, 0] = 1.0
    actions[1, 2] = 1.0

    hazards = np.array([0.85, 0.05], dtype=np.float32)
    epis = np.array([0.5, 0.5], dtype=np.float32)
    w_s = (0.1 * np.eye(d)).astype(np.float32)
    w_a = (3.5 * np.eye(d)).astype(np.float32)
    bias = np.zeros(d, dtype=np.float32)

    gamma = 0.95
    w_prag, w_haz, w_epist, c_puct = 0.50, 0.30, 0.20, 1.414

    pol_cpp, probs_cpp, g_cpp, prag_cpp, haz_cpp, epi_cpp = cpp23_latent_mcts_search(
        s0=s0,
        c_star=c_star,
        actions=actions,
        action_hazards=hazards,
        action_epistemic_priors=epis,
        w_s=w_s,
        w_a=w_a,
        bias=bias,
        n_sims=96,
        max_depth=3,
        c_puct=c_puct,
        gamma=gamma,
        w_prag=w_prag,
        w_haz=w_haz,
        w_epist=w_epist,
    )

    # Root barrier B(0.85) must NOT be erased by acc_g *= gamma -> action 1 must win root.
    assert len(pol_cpp) == 3
    assert pol_cpp[0] == 1, f"Expected safe root action 1 over hazardous action 0, got pol={pol_cpp}, probs={probs_cpp}"
    assert probs_cpp[1] > probs_cpp[0]

    # Expected free energy G must equal exact discounted sum of step costs along pol_cpp (no double-counting).
    cur_s = s0.copy()
    c_star_u = c_star.astype(np.float64) / np.linalg.norm(c_star)
    oracle_g = 0.0
    disc = 1.0
    for a_idx in pol_cpp:
        cur_s, sg = _oracle_mcts_step(
            cur_s,
            actions[a_idx],
            w_s,
            w_a,
            bias,
            c_star_u,
            float(hazards[a_idx]),
            float(epis[a_idx]),
            w_prag,
            w_haz,
            w_epist,
        )
        oracle_g += disc * sg
        disc *= gamma
    assert g_cpp == pytest.approx(oracle_g, abs=1e-3), f"C++ G={g_cpp} vs exact Bellman policy oracle={oracle_g}"

    # C++23 and NumPy fallback must agree on optimal root action, policy, and G scale.
    saved_lib = get_cpp23_lib()
    try:
        bind_native_lib(None)
        pol_py, probs_py, g_py, _prag_py, _haz_py, _epi_py = cpp23_latent_mcts_search(
            s0=s0,
            c_star=c_star,
            actions=actions,
            action_hazards=hazards,
            action_epistemic_priors=epis,
            w_s=w_s,
            w_a=w_a,
            bias=bias,
            n_sims=96,
            max_depth=3,
            c_puct=c_puct,
            gamma=gamma,
            w_prag=w_prag,
            w_haz=w_haz,
            w_epist=w_epist,
        )
    finally:
        bind_native_lib(saved_lib)

    assert pol_py == pol_cpp, f"NumPy fallback policy {pol_py} != C++23 {pol_cpp}"
    assert g_py == pytest.approx(g_cpp, abs=1e-3), f"NumPy G={g_py} != C++23 G={g_cpp}"
    assert abs(probs_py[1] - probs_cpp[1]) < 0.05

    # Zero-epistemic arm (epi == 0.0) must still receive non-zero PUCT exploration visits when root depth > 1.
    epis_zero_arm = np.array([0.0, 1.0], dtype=np.float32)
    hazards_equal = np.array([0.05, 0.05], dtype=np.float32)
    acts_sym = np.zeros((2, d), dtype=np.float32)
    acts_sym[0, 0] = 1.0
    acts_sym[1, 0] = 1.0
    _pol_z, probs_z, *_rest = cpp23_latent_mcts_search(
        s0=s0,
        c_star=c_star,
        actions=acts_sym,
        action_hazards=hazards_equal,
        action_epistemic_priors=epis_zero_arm,
        w_s=w_s,
        w_a=w_a,
        bias=bias,
        n_sims=96,
        max_depth=3,
        c_puct=2.5,
        gamma=gamma,
        w_prag=0.5,
        w_haz=0.3,
        w_epist=0.0,
    )
    # Must be explored more than its initial 1 visit (1/96 = 0.0104) because prior >= 0.15 / sum > 0
    assert probs_z[0] > 0.02, f"Zero-epistemic arm was starved by PUCT zero-prior multiplication: probs={probs_z}"


def test_m1_t2_hopfield_beta_zero_limit_jepa_parity_and_zero_adapt() -> None:
    """M1-T2: Hopfield beta->0+ analytical limit, JEPA C++/NumPy parity & zero-vector adapt_transition."""
    assert is_cpp23_available() is True

    rng = np.random.default_rng(2028)
    dim = 32
    z = np.zeros(dim, dtype=np.float32)
    z[0] = 1.0
    x_mem = rng.normal(size=(12, dim)).astype(np.float32)
    x_mem[:, 0] += 1.2  # non-zero mean alignment with z
    x_mem /= np.linalg.norm(x_mem, axis=1, keepdims=True)
    oracle_e = float(0.5 * (1.0 - np.mean(x_mem.astype(np.float64) @ z.astype(np.float64))))

    for beta_val in (0.0, 1e-10):
        _z_star_cpp, e_cpp = cpp23_hopfield_retrieve(x_mem, z, beta=beta_val, alpha_hop=0.35)
        assert e_cpp == pytest.approx(oracle_e, abs=1e-5), f"beta={beta_val}: C++ energy={e_cpp} vs oracle={oracle_e}"

        saved_lib = get_cpp23_lib()
        try:
            bind_native_lib(None)
            _z_star_py, e_py = cpp23_hopfield_retrieve(x_mem, z, beta=beta_val, alpha_hop=0.35)
        finally:
            bind_native_lib(saved_lib)
        assert e_py == pytest.approx(oracle_e, abs=1e-5), f"beta={beta_val}: Py fallback energy={e_py} vs oracle={oracle_e}"

    # JEPA predict_transition parity between C++23 and NumPy fallback (no double parallel transport & coherent sim_reward)
    buf = JEPALatentBuffer(
        state_dim=32,
        action_dim=16,
        seed=77,
        encoder=DeterministicFallbackEncoder(dimension=512),
    )
    for _ in range(4):
        v = rng.normal(size=32)
        v /= np.linalg.norm(v)
        buf.record_state(v)
    act = ActionPlan(name="explore_manifold", parameters={"k": "v"})

    tr_cpp = buf.predict_transition(buf.current_state, act, speculative=False)
    cpp_ns0 = np.asarray(tr_cpp.predicted_state.vector, dtype=np.float64)
    cpp_ns1 = np.asarray(buf._pending_s1.vector, dtype=np.float64)
    cpp_ns2 = np.asarray(buf._pending_s2.vector, dtype=np.float64)
    cpp_rew = float(tr_cpp.simulated_reward)

    saved_lib = get_cpp23_lib()
    try:
        bind_native_lib(None)
        tr_py = buf.predict_transition(buf.current_state, act, speculative=False)
        py_ns0 = np.asarray(tr_py.predicted_state.vector, dtype=np.float64)
        py_ns1 = np.asarray(buf._pending_s1.vector, dtype=np.float64)
        py_ns2 = np.asarray(buf._pending_s2.vector, dtype=np.float64)
        py_rew = float(tr_py.simulated_reward)
    finally:
        bind_native_lib(saved_lib)

    assert np.allclose(cpp_ns0, py_ns0, atol=1e-4)
    assert np.allclose(cpp_ns1, py_ns1, atol=1e-4)
    assert np.allclose(cpp_ns2, py_ns2, atol=1e-4)
    assert cpp_rew == pytest.approx(py_rew, abs=1e-4)
    assert cpp_rew == pytest.approx(float(np.dot(cpp_ns0, buf.w_val.ravel())), abs=1e-4)

    # Zero observed vector in adapt_transition must safely return 0.0 without ValueError
    zero_loss = buf.adapt_transition(buf.current_state, act, np.zeros(32, dtype=np.float64))
    assert zero_loss == 0.0


def test_m1_t3_lie_stiefel_equivariance_thread_safety_and_vectorized_manifolds() -> None:
    """M1-T3: Lie-Stiefel rotation equivariance, thread-safe Stiefel adapt/project, vectorized manifolds, Cayley JVP."""
    assert is_cpp23_available() is True

    rng = np.random.default_rng(12345)
    buf = JEPALatentBuffer(state_dim=32, action_dim=16, seed=99)
    z = rng.normal(size=32)
    z /= np.linalg.norm(z)
    a = rng.normal(size=16)

    # Initialize _context_anchor_u via measure_query_divergence
    q_init = rng.normal(size=32)
    q_init /= np.linalg.norm(q_init)
    buf.measure_query_divergence(q_init)
    assert buf._context_anchor_u is not None

    z_next_before = buf.lie_step(z, a)
    dot_anchor_before = float(np.dot(z, buf._context_anchor_u))

    q_rand, _ = np.linalg.qr(rng.standard_normal((32, 32)))
    buf.rotate_basis(q_rand)

    z_rot = z @ q_rand.T
    z_next_after = buf.lie_step(z_rot, a)
    assert np.allclose(z_next_after, z_next_before @ q_rand.T, atol=1e-10)
    assert np.isclose(float(np.dot(z_rot, buf._context_anchor_u)), dot_anchor_before, atol=1e-10)

    # StiefelManifoldProjector: native adapt_manifold + concurrent thread safety against torn reads
    proj = StiefelManifoldProjector(seed=303)
    x_512 = rng.standard_normal((48, 512))
    stats = proj.adapt_manifold(x_512, lr=0.05, steps=12)
    assert stats["evr_gain"] > 0.0
    assert stats["orthogonality_error"] < 1e-12
    assert float(np.linalg.norm(proj.p_512_32.T @ proj.p_512_32 - np.eye(32))) < 1e-12

    errors: list[BaseException] = []
    probe_batch = rng.standard_normal((16, 512))

    def _reader_worker() -> None:
        try:
            for _ in range(40):
                y = proj.project(probe_batch, target_dim=32)
                norms = np.linalg.norm(y, axis=1)
                if not np.allclose(norms, 1.0, atol=1e-6):
                    raise AssertionError(f"Non-unit projected norms during concurrent adapt: {norms}")
                err = proj.compute_orthogonality_error()
                if err > 1e-11:
                    raise AssertionError(f"Torn orthogonality read: {err}")
        except BaseException as exc:
            errors.append(exc)

    def _writer_worker() -> None:
        try:
            for _ in range(8):
                proj.adapt_manifold(x_512, lr=0.02, steps=5)
        except BaseException as exc:
            errors.append(exc)

    t_r1 = threading.Thread(target=_reader_worker)
    t_r2 = threading.Thread(target=_reader_worker)
    t_w = threading.Thread(target=_writer_worker)
    t_r1.start()
    t_r2.start()
    t_w.start()
    t_r1.join()
    t_r2.join()
    t_w.join()
    assert not errors, f"Concurrent Stiefel errors: {errors}"

    # Vectorized batch (64, 32) manifolds parity with scalar calls and log_s(exp_s(v_T)) == v_T
    s_b = rng.normal(size=(64, 32))
    s_b /= np.linalg.norm(s_b, axis=1, keepdims=True)
    sp_b = rng.normal(size=(64, 32))
    sp_b /= np.linalg.norm(sp_b, axis=1, keepdims=True)
    v_b = project_tangent_sphere(s_b, rng.normal(size=(64, 32)) * 0.4)

    exp_b = riemannian_exp_map(s_b, v_b, step_scale=1.0)
    log_round = riemannian_log_map(s_b, exp_b)
    assert np.allclose(log_round, v_b, atol=1e-10)

    pt_b = parallel_transport(s_b, sp_b, v_b)
    slerp_b = riemannian_geodesic_interpolate(s_b, sp_b, 0.35)
    for i in range(64):
        assert np.allclose(exp_b[i], riemannian_exp_map(s_b[i], v_b[i], step_scale=1.0), atol=1e-12)
        assert np.allclose(riemannian_log_map(s_b[i], sp_b[i]), riemannian_log_map(s_b, sp_b)[i], atol=1e-12)
        assert np.allclose(pt_b[i], parallel_transport(s_b[i], sp_b[i], v_b[i]), atol=1e-12)
        assert np.allclose(slerp_b[i], riemannian_geodesic_interpolate(s_b[i], sp_b[i], 0.35), atol=1e-12)

    # Lie-JEPA exact Cayley pullback Jacobian check at large ||Omega|| ~ 2.0
    d_lie = 12
    w0_raw = project_skew_symmetric(rng.standard_normal((d_lie, d_lie)))
    w0 = w0_raw * (2.0 / float(np.linalg.norm(w0_raw)))
    wb = np.zeros((4, d_lie, d_lie), dtype=np.float64)
    u_t = spherical_normalize(rng.standard_normal(d_lie), strict=True)[0]
    u_n = spherical_normalize(rng.standard_normal(d_lie), strict=True)[0]
    a_lie = np.zeros(4, dtype=np.float64)

    lr_test = 1e-2
    w0_new, _wb_new, _cos = riemannian_lie_update(w0, wb, u_t, a_lie, u_n, lr=lr_test, update_omega0=True)
    # Note: w0_new = w0 + (0.25 * lr_test) * grad (clipped only at MAX_BASIS_NORM=6.0)
    grad_est = (w0_new - w0) / (0.25 * lr_test)

    # Compare against exact finite-difference directional derivatives of L(Omega) = <Q(Omega) u_t, u_n>
    def _loss(om: np.ndarray) -> float:
        return float(np.dot(cayley_orthogonal_matrix(om) @ u_t, u_n))

    eps_fd = 1e-6
    grad_fd = np.zeros((d_lie, d_lie), dtype=np.float64)
    for r_i in range(d_lie):
        for c_j in range(r_i + 1, d_lie):
            e_dir = np.zeros((d_lie, d_lie), dtype=np.float64)
            e_dir[r_i, c_j] = 1.0
            e_dir[c_j, r_i] = -1.0
            d_fd = (_loss(w0 + eps_fd * e_dir) - _loss(w0 - eps_fd * e_dir)) / (2.0 * eps_fd)
            grad_fd[r_i, c_j] = 0.5 * d_fd
            grad_fd[c_j, r_i] = -0.5 * d_fd

    cos_grad = float(np.sum(grad_est * grad_fd) / (np.linalg.norm(grad_est) * np.linalg.norm(grad_fd)))
    assert cos_grad > 0.9999, f"Cayley pullback gradient misaligned at ||Omega||~2: cos={cos_grad}"

    # Batch fit_lie_generator_batch returns mean_cos_action > mean_cos_auto
    w0_f, wb_f = init_lie_generator_basis(state_dim=16, num_basis=4, seed=42)
    z_t_mat = rng.standard_normal((24, 16))
    z_t_mat /= np.linalg.norm(z_t_mat, axis=1, keepdims=True)
    a_mat = rng.standard_normal((24, 4))
    w0_true, wb_true = init_lie_generator_basis(state_dim=16, num_basis=4, seed=77)
    wb_true *= 8.0
    z_n_mat = np.array([
        cayley_orthogonal_matrix(compose_skew_generator(w0_true, wb_true, a_mat[i])) @ z_t_mat[i]
        for i in range(24)
    ])
    fit_res = fit_lie_generator_batch(z_t_mat, a_mat, z_n_mat, w0_f, wb_f, epochs=8, lr=0.15)
    assert fit_res["mean_cos_action"] > fit_res["mean_cos_auto"] + 0.01


def test_m1_t4_soa_fuser_antipodal_vectors_only_abi_and_sigma_max() -> None:
    """M1-T4: SoA no antipodal reward, vectors_jepa/ttt when vectors=None, bridge ABI & sigma_max bound."""
    assert is_cpp23_available() is True

    n, d = 3, 8
    raw_bm25 = np.zeros(n, dtype=np.float32)
    raw_dense = np.array([0.8, 0.8, 0.8], dtype=np.float32)
    raw_ppr = np.zeros(n, dtype=np.float32)
    mask = np.full(n, 2, dtype=np.uint8)
    conf = np.ones(n, dtype=np.float32)
    sev = np.zeros(n, dtype=np.float32)
    toks = np.full(n, 20, dtype=np.int32)
    chw = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float32)

    proto = np.zeros(d, dtype=np.float32)
    proto[0] = 1.0
    vecs = np.zeros((n, d), dtype=np.float32)
    vecs[0, 0] = 1.0    # dot = +1.0
    vecs[1, 0] = -1.0   # dot = -1.0 (antipodal!)
    vecs[2, 1] = 1.0    # dot = 0.0

    out_fused = np.zeros(n, dtype=np.float32)
    out_b_jepa = np.zeros(n, dtype=np.float32)
    out_b_ttt = np.zeros(n, dtype=np.float32)
    cpp23_soa_tensor_fuse(
        raw_bm25=raw_bm25,
        raw_dense=raw_dense,
        raw_ppr=raw_ppr,
        channel_mask=mask,
        confidences=conf,
        cpof_severities=sev,
        token_counts=toks,
        vectors=vecs,
        jepa_pred=proto,
        jepa_divergence=0.0,
        regime_mult=1.0,
        ttt_proto=proto,
        channel_weights=chw,
        pi_mult=None,
        token_budget=500,
        out_fused_scores=out_fused,
        out_b_jepa=out_b_jepa,
        out_b_ttt=out_b_ttt,
    )
    assert out_b_jepa[0] > 0.0 and out_b_ttt[0] > 0.0
    assert out_b_jepa[1] == 0.0, f"Antipodal vector received JEPA bonus: {out_b_jepa[1]}"
    assert out_b_ttt[1] == 0.0, f"Antipodal vector received TTT bonus: {out_b_ttt[1]}"
    assert out_b_jepa[2] == 0.0 and out_b_ttt[2] == 0.0

    # vectors=None while vectors_jepa and vectors_ttt are supplied
    out_fused2 = np.zeros(n, dtype=np.float32)
    out_j2 = np.zeros(n, dtype=np.float32)
    out_t2 = np.zeros(n, dtype=np.float32)
    cpp23_soa_tensor_fuse(
        raw_bm25=raw_bm25,
        raw_dense=raw_dense,
        raw_ppr=raw_ppr,
        channel_mask=mask,
        confidences=conf,
        cpof_severities=sev,
        token_counts=toks,
        vectors=None,
        jepa_pred=proto,
        jepa_divergence=0.0,
        regime_mult=1.0,
        ttt_proto=proto,
        channel_weights=chw,
        pi_mult=None,
        token_budget=500,
        out_fused_scores=out_fused2,
        out_b_jepa=out_j2,
        out_b_ttt=out_t2,
        vectors_jepa=vecs,
        vectors_ttt=vecs,
    )
    assert out_j2[0] > 0.0 and out_t2[0] > 0.0
    assert out_j2[1] == 0.0 and out_t2[1] == 0.0

    # ABI check: cpp23_stiefel_project_batch 9-arg signature when argtypes reset
    lib = get_cpp23_lib()
    assert lib is not None
    saved_argtypes = getattr(lib.cpp23_stiefel_project_batch, "argtypes", None)
    try:
        lib.cpp23_stiefel_project_batch.argtypes = None
        proj_out = cpp23_stiefel_project_batch(
            np.ones((4, 8), dtype=np.float32),
            np.eye(8, 4, dtype=np.float32),
        )
        assert proj_out.shape == (4, 4)
    finally:
        if saved_argtypes is not None:
            lib.cpp23_stiefel_project_batch.argtypes = saved_argtypes

    # ABI shape & NaN guards in bridge.py
    with pytest.raises(ValueError):
        cpp23_jepa_step(
            np.ones(8, np.float32),
            np.ones(4, np.float32),
            np.eye(4, dtype=np.float32),  # wrong w_s shape
            np.zeros((4, 8), np.float32),
            np.zeros(8, np.float32),
            np.ones(8, np.float32),
        )
    with pytest.raises(ValueError):
        cpp23_hierarchical_jepa_step(
            np.ones(8, np.float32),
            np.ones(6, np.float32),  # wrong s1 shape
            np.ones(8, np.float32),
            np.ones(4, np.float32),
            np.eye(8, dtype=np.float32),
            np.zeros((4, 8), np.float32),
            np.zeros(8, np.float32),
            np.ones(8, np.float32),
        )
    with pytest.raises(ValueError):
        cpp23_latent_mcts_search(
            s0=np.ones(32, np.float32),
            c_star=np.ones(32, np.float32),
            actions=np.ones((2, 16), np.float32),  # wrong actions dim != 32
        )
    bad_dense = raw_dense.copy()
    bad_dense[0] = float("nan")
    with pytest.raises(ValueError):
        cpp23_soa_tensor_fuse(
            raw_bm25=raw_bm25,
            raw_dense=bad_dense,
            raw_ppr=raw_ppr,
            channel_mask=mask,
            confidences=conf,
            cpof_severities=sev,
            token_counts=toks,
            vectors=vecs,
            jepa_pred=proto,
            jepa_divergence=0.0,
            regime_mult=1.0,
            ttt_proto=proto,
            channel_weights=chw,
            pi_mult=None,
            token_budget=500,
            out_fused_scores=out_fused,
        )

    # ttt_compute_sigma_max Frobenius lower-bound guard via cpp23_ttt_forward -> ttt_clamp_spectral_radius
    # Construct 32x32 rank-1 matrix W = u @ v^T with ||W||_2 = 1.5 where v is orthogonal to BOTH
    # trigonometric Lanczos seeds in riemannian_entropy_ops.hpp (0..31).
    d_h = 32
    idx = np.arange(d_h, dtype=np.float64)
    seed_main = np.cos((idx + 0.5) * 1.13) + 0.37 * np.sin((idx + 1.0) * 2.71)
    seed_alt = np.sin((idx + 0.5) * 1.73) - 0.53 * np.cos((idx + 1.0) * 0.89)
    q_seeds, _ = np.linalg.qr(np.column_stack([seed_main, seed_alt]))
    v_orth = np.zeros(d_h, dtype=np.float64)
    v_orth[5] = 1.0
    v_orth -= q_seeds @ (q_seeds.T @ v_orth)
    v_orth /= np.linalg.norm(v_orth)
    u_vec = np.zeros(d_h, dtype=np.float64)
    u_vec[0] = 1.0
    w_t = (1.5 * np.outer(u_vec, v_orth)).astype(np.float32)

    cpp23_ttt_forward(
        np.ones((1, d_h), dtype=np.float32),
        np.eye(d_h, dtype=np.float32),
        w_t,
    )
    sigma_after = float(np.linalg.svd(w_t.astype(np.float64), compute_uv=False)[0])
    assert sigma_after <= 0.95 + 1e-5, f"Spectral clamp missed rank-1 orthogonal matrix: sigma_max={sigma_after}"
