"""V284: C++23 Mathematical Physics, HPC Cache-Locality & Thread-Safety Verification."""
from __future__ import annotations

import ctypes
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from atlas_memory.math.cpp23.bridge import (
    cpp23_hopfield_retrieve,
    cpp23_jepa_step,
    cpp23_knapsack_pack,
    cpp23_latent_mcts_search,
    cpp23_ttt_adapt_step,
    cpp23_ttt_forward,
    cpp23_ttt_spectral_metrics,
    get_cpp23_lib,
)
from atlas_memory.math.optimization import CandidateSoABatch, TensorRetrievalFuser


def test_v284_jacobi_svd_spectral_metrics_exact() -> None:
    """Verify ttt_spectral_metrics computes exact Jacobi SVD & Roy-Vetterli effective rank."""
    ones = np.ones((32, 32), dtype=np.float32)
    eff_rank_1, sigma_max_1 = cpp23_ttt_spectral_metrics(ones)
    assert abs(eff_rank_1 - 1.0) < 1e-4, f"Expected rank 1.0, got {eff_rank_1}"
    assert abs(sigma_max_1 - 32.0) < 1e-3, f"Expected sigma_max 32.0, got {sigma_max_1}"

    eye = np.eye(32, dtype=np.float32)
    eff_rank_32, sigma_max_32 = cpp23_ttt_spectral_metrics(eye)
    assert abs(eff_rank_32 - 32.0) < 1e-4, f"Expected rank 32.0, got {eff_rank_32}"
    assert abs(sigma_max_32 - 1.0) < 1e-4, f"Expected sigma_max 1.0, got {sigma_max_32}"

    rng = np.random.default_rng(42)
    u = rng.normal(size=(32, 3)).astype(np.float32)
    v = rng.normal(size=(3, 32)).astype(np.float32)
    rank3 = (u @ v).astype(np.float32)
    eff_rank_3, sigma_max_3 = cpp23_ttt_spectral_metrics(rank3)
    s_ref = np.linalg.svd(rank3, compute_uv=False)
    s_pos = s_ref[s_ref > 1e-6]
    p = s_pos / np.sum(s_pos)
    ref_eff = float(np.exp(-np.sum(p * np.log(p))))
    assert abs(eff_rank_3 - ref_eff) < 1e-3
    assert abs(sigma_max_3 - float(s_ref[0])) < 1e-3


def test_v284_soa_tensor_fuse_512d_with_32d_jepa_and_64d_ttt() -> None:
    """Verify 512-D candidate vectors produce strictly positive b_jepa & b_ttt with 32-D JEPA & 64-D TTT."""
    rng = np.random.default_rng(7)
    n = 8
    vecs = rng.normal(size=(n, 512)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    batch = CandidateSoABatch(
        keys=[f"doc-{i}" for i in range(n)],
        timestamps=np.zeros(n, dtype=np.float64),
        raw_bm25=np.linspace(0.2, 0.9, n, dtype=np.float32),
        raw_dense=np.linspace(0.3, 0.95, n, dtype=np.float32),
        raw_ppr=np.linspace(0.1, 0.8, n, dtype=np.float32),
        channel_mask=np.full(n, 7, dtype=np.uint8),
        confidences=np.full(n, 0.9, dtype=np.float32),
        cpof_severities=np.full(n, 0.1, dtype=np.float32),
        token_counts=np.full(n, 32, dtype=np.int32),
        vectors=vecs,
    )
    jepa_pred = rng.normal(size=(32,)).astype(np.float32)
    ttt_proto = rng.normal(size=(64,)).astype(np.float32)

    winners = TensorRetrievalFuser.fuse_soa(
        batch=batch,
        jepa_predicted_state=jepa_pred,
        jepa_divergence=0.25,
        regime="EXPLORING",
        token_budget=1024,
        ttt_zq_proto=ttt_proto,
    )
    assert len(winners) > 0
    assert float(np.max(batch.b_jepa)) > 0.0, f"Expected b_jepa > 0, got {batch.b_jepa}"
    assert float(np.max(batch.b_ttt)) > 0.0, f"Expected b_ttt > 0, got {batch.b_ttt}"


def test_v284_hopfield_retrieve_native_cpp23_and_latency() -> None:
    """Verify cpp23_hopfield_retrieve invokes native C++23 kernel accurately in < 10 us."""
    lib = get_cpp23_lib()
    assert lib is not None and hasattr(lib, "cpp23_hopfield_retrieve")
    assert getattr(lib.cpp23_hopfield_retrieve, "argtypes", None) is not None

    rng = np.random.default_rng(11)
    x_mem = rng.normal(size=(16, 32)).astype(np.float32)
    x_mem /= np.linalg.norm(x_mem, axis=1, keepdims=True)
    z_in = x_mem[3] + 0.05 * rng.normal(size=(32,)).astype(np.float32)

    z_star, e_hop = cpp23_hopfield_retrieve(x_mem, z_in, beta=8.0, alpha_hop=0.35)
    assert z_star.shape == (32,)
    assert abs(float(np.linalg.norm(z_star)) - 1.0) < 1e-5
    assert 0.0 <= e_hop <= 1.0

    # Benchmark pure C++ kernel call latency (< 10 us)
    out_r = np.empty(32, dtype=np.float32)
    out_e = ctypes.c_float(0.0)
    x_ptr = x_mem.ctypes.data_as(ctypes.c_void_p)
    z_ptr = z_in.ctypes.data_as(ctypes.c_void_p)
    r_ptr = out_r.ctypes.data_as(ctypes.c_void_p)
    e_ptr = ctypes.byref(out_e)
    for _ in range(50):
        lib.cpp23_hopfield_retrieve(x_ptr, z_ptr, r_ptr, e_ptr, 16, 32, 8.0, 0.35)
    t0 = time.perf_counter_ns()
    for _ in range(500):
        lib.cpp23_hopfield_retrieve(x_ptr, z_ptr, r_ptr, e_ptr, 16, 32, 8.0, 0.35)
    elapsed_us = (time.perf_counter_ns() - t0) / 500.0 / 1000.0
    assert elapsed_us < 10.0, f"Expected < 10 us C++ Hopfield latency, got {elapsed_us:.2f} us"


def test_v284_residual_transitions_and_twice_is_enough_stiefel() -> None:
    """Verify JEPA/MCTS residual consistency, Twice-is-Enough Stiefel orthogonality & flat knapsack."""
    lib = get_cpp23_lib()
    assert lib is not None

    # 1. JEPA residual step: next_s = normalize((1 - alpha_res) * s + alpha_res * tanh(...))
    s = np.ones((1, 16), dtype=np.float32) / 4.0
    a = np.zeros((1, 8), dtype=np.float32)
    w_s = np.zeros((16, 16), dtype=np.float32)
    w_a = np.zeros((8, 16), dtype=np.float32)
    bias = np.zeros(16, dtype=np.float32)
    w_val = np.ones(16, dtype=np.float32)
    ns, rew, unc = cpp23_jepa_step(s, a, w_s, w_a, bias, w_val, alpha_res=0.5)
    assert abs(float(np.linalg.norm(ns)) - 1.0) < 1e-5
    assert np.isfinite(rew) and 0.0 <= unc <= 1.0

    # 2. Latent MCTS stack path
    rng = np.random.default_rng(19)
    s0 = rng.normal(size=(32,)).astype(np.float32)
    c_star = rng.normal(size=(32,)).astype(np.float32)
    actions = rng.normal(size=(4, 32)).astype(np.float32)
    pol, probs, g_tot, _, _, _ = cpp23_latent_mcts_search(s0, c_star, actions, n_sims=24, max_depth=4)
    assert len(pol) > 0 and abs(sum(probs) - 1.0) < 1e-4 and np.isfinite(g_tot)

    # 3. Twice-is-Enough Stiefel retraction: ||P^T P - I||_F < 1e-14
    n, p_dim = 128, 32
    p_mat, _ = np.linalg.qr(rng.normal(size=(n, p_dim)))
    p_mat = np.ascontiguousarray(p_mat, dtype=np.float64)
    g_mat = np.ascontiguousarray(rng.normal(size=(n, p_dim)), dtype=np.float64)
    out_p = np.empty((n, p_dim), dtype=np.float64)
    rc = lib.cpp23_stiefel_tangent_project_and_retract(
        p_mat.ctypes.data_as(ctypes.c_void_p),
        g_mat.ctypes.data_as(ctypes.c_void_p),
        out_p.ctypes.data_as(ctypes.c_void_p),
        n,
        p_dim,
        0.1,
    )
    assert rc == 0
    ortho_err = float(np.linalg.norm(out_p.T @ out_p - np.eye(p_dim), ord="fro"))
    assert ortho_err < 1e-14, f"Expected Stiefel error < 1e-14, got {ortho_err:.3e}"

    # 4. Flat 0/1 Knapsack DP
    vals = np.array([10.0, 40.0, 30.0, 50.0], dtype=np.float32)
    wts = np.array([5, 4, 6, 3], dtype=np.int32)
    picks = cpp23_knapsack_pack(vals, wts, budget=10)
    assert picks == [1, 3], f"Expected optimal picks [1, 3], got {picks}"


def test_v284_multithreaded_safety_and_ttt_forward() -> None:
    """Verify zero global-buffer data races under concurrent calls to spectral metrics & adapt_step."""
    rng = np.random.default_rng(123)
    x = rng.normal(size=(4, 16)).astype(np.float32)
    tk = rng.normal(size=(16, 16)).astype(np.float32) * 0.1
    tv = rng.normal(size=(16, 16)).astype(np.float32) * 0.1
    tq = rng.normal(size=(16, 16)).astype(np.float32) * 0.1
    w0 = np.zeros((16, 16), dtype=np.float32)

    y = cpp23_ttt_forward(x, tq, w0.copy(), lr=0.01)
    assert y.shape == (4, 16) and np.all(np.isfinite(y))

    def _worker(idx: int) -> tuple[float, float, float]:
        mat = np.ones((16, 16), dtype=np.float32) if idx % 2 == 0 else np.eye(16, dtype=np.float32)
        er, sm = cpp23_ttt_spectral_metrics(mat)
        loss, gnorm, _ = cpp23_ttt_adapt_step(x, tk, tv, tq, w0.copy(), lr=0.05, weight_decay=0.01)
        assert np.isfinite(loss) and np.isfinite(gnorm)
        return er, sm, loss

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_worker, range(64)))

    for idx, (er, sm, _) in enumerate(results):
        if idx % 2 == 0:
            assert abs(er - 1.0) < 1e-4 and abs(sm - 16.0) < 1e-3
        else:
            assert abs(er - 16.0) < 1e-4 and abs(sm - 1.0) < 1e-4
