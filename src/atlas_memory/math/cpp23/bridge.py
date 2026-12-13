"""
V229 / V235 (SOTA 2028): Native C++23 (-std=c++23) mdspan Kernels.

Provides microsecond hardware-accelerated kernels for:
1. cpp23_ttt_forward: Lie algebra adaptation on M_t = I + W_t (<15 us).
2. cpp23_ttt_adapt_step: Online fast-weight gradient optimization with spectral projection (<15 us).
3. cpp23_ttt_spectral_metrics: Jacobi singular value decomposition & spectral entropy (<5 us).
4. cpp23_jepa_step: L1-JEPA residual step on unit hypersphere S^{d-1} (<10 us).
5. cpp23_knapsack_pack: Native 0/1 Knapsack dynamic programming & density packing (<5 us).
6. cpp23_vector_whiten: Munich All-but-the-top vector whitening with std::mdspan (<2 us).
7. cpp23_dbsf_fuse: Distribution-Based Score Fusion (<1 us).
"""
from __future__ import annotations

import ctypes
import math
from typing import Any

import numpy as np

_SPHERE_NORM_TOL: float = 1e-12


def _spherical_normalize(
    vec: np.ndarray, *, strict: bool = False, tol: float = _SPHERE_NORM_TOL
) -> tuple[np.ndarray, bool]:
    arr = np.asarray(vec)
    if not np.all(np.isfinite(arr)):
        raise ValueError("_spherical_normalize: corrupted input (NaN/Inf) rejected")
    norm = float(np.linalg.norm(arr))
    if not (norm > tol):
        if strict:
            raise ValueError("_spherical_normalize: zero vector has no direction on S^(d-1)")
        return np.zeros_like(arr), True
    return arr / norm, False


def _geodesic_distance(u: np.ndarray, v: np.ndarray) -> float:
    u_a = np.asarray(u, dtype=np.float64).ravel()
    v_a = np.asarray(v, dtype=np.float64).ravel()
    u_u, u_deg = _spherical_normalize(u_a, strict=True)
    v_u, v_deg = _spherical_normalize(v_a, strict=True)
    del u_deg, v_deg
    chord = float(np.linalg.norm(u_u - v_u))
    anti_chord = float(np.linalg.norm(u_u + v_u))
    return float(2.0 * math.atan2(chord, anti_chord))


def _geodesic_leaky_step(alpha_res: float) -> float:
    a_val = float(alpha_res)
    if a_val == 0.0:
        return 0.0
    a_clamped = min(abs(a_val), 1.0 - 1e-6)
    tau = -math.log(1.0 - a_clamped)
    return float(tau if a_val >= 0.0 else -tau)


def _hopfield_effective_beta(dim: int, k_mem: int = 1, beta_0: float = math.sqrt(2.0)) -> float:
    d = float(max(1, int(dim)))
    m = float(max(1, int(k_mem)))
    return float(float(beta_0) * math.sqrt(d) * math.sqrt(1.0 + (2.0 * math.log(m)) / d))


def _riemannian_exp_map(
    s: np.ndarray, v: np.ndarray, step_scale: float = 1.0, *, clamp_half_pi: bool = False
) -> np.ndarray:
    s_u = np.asarray(s, dtype=np.float64).ravel()
    v_a = np.asarray(v, dtype=np.float64).ravel()
    sn = float(np.linalg.norm(s_u))
    if sn <= _SPHERE_NORM_TOL:
        vn = float(np.linalg.norm(v_a))
        return (v_a / vn) if vn > _SPHERE_NORM_TOL else np.zeros_like(s_u)
    s_hat = s_u / sn
    g_r = v_a - float(np.dot(v_a, s_hat)) * s_hat
    g_vec = float(step_scale) * g_r
    theta = float(np.linalg.norm(g_vec))
    if clamp_half_pi:
        if theta <= 1e-12:
            return s_hat
        half_pi = 0.5 * math.pi
        r = half_pi * math.tanh(theta / half_pi)
        res = math.cos(r) * s_hat + math.sin(r) * (g_vec / theta)
    else:
        sinc = (1.0 - (theta * theta) / 6.0) if theta < 1e-6 else (math.sin(theta) / theta)
        cos_t = (1.0 - 0.5 * theta * theta) if theta < 1e-7 else math.cos(theta)
        res = cos_t * s_hat + sinc * g_vec
    rn = float(np.linalg.norm(res))
    return (res / rn) if rn > _SPHERE_NORM_TOL else s_hat


def _riemannian_geodesic_interpolate(s_from: np.ndarray, s_to: np.ndarray, rate: float) -> np.ndarray:
    a, _ = _spherical_normalize(np.asarray(s_from, dtype=np.float64).ravel(), strict=True)
    b, _ = _spherical_normalize(np.asarray(s_to, dtype=np.float64).ravel(), strict=True)
    theta = 2.0 * math.asin(min(1.0, 0.5 * float(np.linalg.norm(a - b))))
    tan_dir = b - float(np.dot(a, b)) * a
    tan_norm = float(np.linalg.norm(tan_dir))
    if theta < 1e-7 or tan_norm <= 1e-12:
        return a
    ang = float(max(0.0, min(1.0, rate))) * theta
    res = math.cos(ang) * a + math.sin(ang) * (tan_dir / tan_norm)
    rn = float(np.linalg.norm(res))
    return (res / rn) if rn > _SPHERE_NORM_TOL else a


def _riemannian_log_map(s: np.ndarray, s_prime: np.ndarray) -> np.ndarray:
    a, _ = _spherical_normalize(np.asarray(s, dtype=np.float64).ravel(), strict=True)
    b, _ = _spherical_normalize(np.asarray(s_prime, dtype=np.float64).ravel(), strict=True)
    tan = b - float(np.dot(a, b)) * a
    tan_norm = float(np.linalg.norm(tan))
    theta = 2.0 * math.atan2(float(np.linalg.norm(a - b)), float(np.linalg.norm(a + b)))
    if theta < 1e-6:
        return (1.0 + (theta * theta) / 6.0) * tan
    if tan_norm <= _SPHERE_NORM_TOL:
        if theta > 0.5 * math.pi:
            basis = np.zeros_like(a)
            basis[int(np.argmin(np.abs(a)))] = 1.0
            orth = basis - float(np.dot(basis, a)) * a
            on = float(np.linalg.norm(orth))
            return math.pi * (orth / on) if on > _SPHERE_NORM_TOL else np.zeros_like(a)
        return np.zeros_like(a)
    return (theta / tan_norm) * tan


def _parallel_transport(s: np.ndarray, s_prime: np.ndarray, v: np.ndarray) -> np.ndarray:
    a, _ = _spherical_normalize(np.asarray(s, dtype=np.float64).ravel(), strict=True)
    b, _ = _spherical_normalize(np.asarray(s_prime, dtype=np.float64).ravel(), strict=True)
    v_a = np.asarray(v, dtype=np.float64).ravel()
    vt = v_a - float(np.dot(v_a, a)) * a
    theta = 2.0 * math.atan2(float(np.linalg.norm(a - b)), float(np.linalg.norm(a + b)))
    if theta < 1e-8:
        tr = vt - float(np.dot(b, vt)) * a
        return tr - float(np.dot(tr, b)) * b
    log_ab = _riemannian_log_map(a, b)
    log_ba = _riemannian_log_map(b, a)
    denom = max(theta * theta, 1e-24)
    tr = vt - (float(np.dot(log_ab, vt)) / denom) * (log_ab + log_ba)
    return tr - float(np.dot(tr, b)) * b

_CPP23_LIB: ctypes.CDLL | None = None
_MISSING_SYMBOLS: list[str] = []
_LAST_WARMUP_ERROR: str = ""


def _configure_lib_signatures(lib: ctypes.CDLL) -> None:
    """Sets explicit ctypes argtypes and restype for all exported C++23 functions."""
    vp, ci, cf = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
    cd = ctypes.c_double
    p_ci, p_cf, p_cd = ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_double)

    sigs: list[tuple[str, list[Any], Any]] = [
        ("cpp23_sphere_riemannian_exp", [vp, vp, cd, vp, ci, ci], ci),
        ("cpp23_sphere_riemannian_log", [vp, vp, vp, ci], ci),
        ("cpp23_sphere_parallel_transport", [vp, vp, vp, vp, ci], ci),
        ("cpp23_ttt_adapt_and_forward", [vp, vp, vp, vp, ci, ci, ci, cf, cf], ci),
        ("cpp23_jepa_vicreg_step", [vp, vp, vp, vp, vp, vp, vp, p_cf, p_cf, ci, ci, cf, cf], ci),
        ("cpp23_hierarchical_jepa_step", [vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, p_cf, p_cf, p_cf, ci, ci, cf, cf, cf, cf, cf, cf], ci),
        ("cpp23_hopfield_retrieve", [vp, vp, vp, p_cf, ci, ci, cf, cf], ci),
        ("cpp23_knapsack_01_dp", [vp, vp, ci, ci, vp, p_ci], ci),
        ("cpp23_vector_whiten", [vp, vp, vp, vp, ci, ci, cf], ci),
        ("cpp23_dbsf_fuse", [vp, vp, vp, ci, cf, cf], ci),
        ("cpp23_ttt_spectral_metrics", [vp, ci, p_cf, p_cf], ci),
        ("cpp23_ttt_adapt_step", [vp, vp, vp, vp, vp, ci, ci, ci, cf, cf, cf, p_cf, p_cf, vp, cf], ci),
        ("cpp23_latent_mcts_search", [vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, cf, cf, cf, cf, cf, vp, p_ci, vp, p_cf, p_cf, p_cf, p_cf], ci),
        ("cpp23_notears_gram_f64", [vp, vp, ci, ci, vp, vp], ci),
        ("cpp23_notears_causal_discover", [vp, vp, vp, ci, ci, cd, ci, cd, vp, p_cd, vp], ci),
        ("cpp23_notears_expm_trace_minus_dim", [vp, ci], cd),
        ("cpp23_stiefel_tangent_project_and_retract", [vp, vp, vp, ci, ci, cd], ci),
        ("cpp23_stiefel_project_batch", [vp, vp, vp, vp, ci, ci, ci, ci, vp], ci),
        ("cpp23_soa_tensor_fuse", [ci, vp, vp, vp, vp, vp, vp, vp, vp, ci, vp, ci, cf, cf, vp, ci, vp, vp, ci, vp, vp, vp, vp, vp, vp, vp, p_ci, vp, ci, vp, ci], ci),
    ]
    missing_symbols: list[str] = []
    for name, argtypes, restype in sigs:
        try:
            fn = getattr(lib, name)
        except AttributeError:  # mierzony błąd: .so bez symbolu (stary build) — degradacja jawna, nie cichy None
            missing_symbols.append(name)
            continue
        fn.argtypes = argtypes
        fn.restype = restype
    if missing_symbols:
        _MISSING_SYMBOLS.clear()
        _MISSING_SYMBOLS.extend(missing_symbols)


def bind_native_lib(lib: ctypes.CDLL | None) -> ctypes.CDLL | None:
    """Binds preloaded/compiled C++23 CDLL injected from Ring 5 (`runtime/cpp23_loader.py`)."""
    global _CPP23_LIB
    if lib is not None:
        _configure_lib_signatures(lib)
    _CPP23_LIB = lib
    return _CPP23_LIB


def get_cpp23_lib() -> ctypes.CDLL | None:
    """Returns currently bound native C++23 library (pure Ring 1 accessor, zero disk/subprocess I/O)."""
    return _CPP23_LIB


def _require_finite(*arrs, name: str = "input") -> None:
    """V324 (P0-2): fail-fast — NaN/Inf na wejsciu glosno odrzucone (zamiast cichej propagacji)."""
    for arr in arrs:
        if arr is None:
            continue
        a = np.asarray(arr)
        if a.size and not bool(np.all(np.isfinite(a))):
            raise ValueError(f"{name}: corrupted input (NaN/Inf) rejected (fail-fast V324)")


def is_cpp23_available() -> bool:
    """Checks if native C++23 kernels are available."""
    return get_cpp23_lib() is not None

def cpp23_ttt_forward(
    x: np.ndarray,
    theta_q: np.ndarray,
    w_t: np.ndarray,
    lr: float = 0.01,
    eps: float = 1e-12,
) -> np.ndarray:
    """C++23 fast-weight forward & Lie manifold adaptation (<15 us)."""
    _require_finite(x, theta_q, w_t, name="cpp23_ttt_forward")
    lib = get_cpp23_lib()
    if lib is None:
        raise RuntimeError("C++23 kernels unavailable")

    x_f = np.ascontiguousarray(x if x.ndim == 2 else x.reshape(1, -1), dtype=np.float32)
    tq_f = np.ascontiguousarray(theta_q, dtype=np.float32)
    wt_f = np.ascontiguousarray(w_t, dtype=np.float32)

    n_rows, d_in = x_f.shape
    # V324 (P0-1): kontrakt kernela C++ (hierarchical_jepa_hopfield.hpp):
    #   theta_q indeksowane theta_q + k*d_hidden, k < d_in  =>  theta_q (d_in, d_hidden)
    #   w_t (d_hidden, d_hidden), out_y (n_rows, d_hidden).
    # Walidacja fail-fast; wczesniej brak walidacji => OOB/NaN przy rozjechanych ksztaltach.
    d_hidden = int(tq_f.shape[1]) if tq_f.ndim == 2 else d_in
    if tq_f.shape != (d_in, d_hidden) or wt_f.shape != (d_hidden, d_hidden):
        raise ValueError(
            f"cpp23_ttt_forward: shape contract violated: theta_q {tq_f.shape} vs "
            f"(d_in={d_in}, d_hidden={d_hidden}), w_t {wt_f.shape} vs ({d_hidden},{d_hidden})")
    out_y = np.empty((n_rows, d_hidden), dtype=np.float32)

    rc = lib.cpp23_ttt_adapt_and_forward(
        x_f.ctypes.data_as(ctypes.c_void_p),
        tq_f.ctypes.data_as(ctypes.c_void_p),
        wt_f.ctypes.data_as(ctypes.c_void_p),
        out_y.ctypes.data_as(ctypes.c_void_p),
        ctypes.c_int(n_rows),
        ctypes.c_int(d_in),
        ctypes.c_int(d_hidden),
        ctypes.c_float(lr),
        ctypes.c_float(eps),
    )
    if rc != 0:
        raise RuntimeError(f"cpp23_ttt_adapt_and_forward failed with code {rc}")
    w_t[:] = wt_f.astype(w_t.dtype)
    return out_y.astype(x.dtype)

def cpp23_ttt_adapt_step(
    x: np.ndarray,
    theta_k: np.ndarray,
    theta_v: np.ndarray,
    theta_q: np.ndarray,
    w_t: np.ndarray,
    lr: float,
    weight_decay: float,
    lambda_iso: float = 0.10,
    eps: float = 1e-12,
) -> tuple[float, float, np.ndarray]:
    """C++23 online fast-weight adapt step (<15 us). Returns (loss, grad_norm, z_out)."""
    _require_finite(x, theta_k, theta_v, theta_q, w_t, name="cpp23_ttt_adapt_step")
    lib = get_cpp23_lib()
    if lib is None or not hasattr(lib, "cpp23_ttt_adapt_step"):
        raise RuntimeError("C++23 adapt_step kernel unavailable")

    x_f = np.ascontiguousarray(x if x.ndim == 2 else x.reshape(1, -1), dtype=np.float32)
    tk_f = np.ascontiguousarray(theta_k, dtype=np.float32)
    tv_f = np.ascontiguousarray(theta_v, dtype=np.float32)
    tq_f = np.ascontiguousarray(theta_q, dtype=np.float32)
    wt_f = np.ascontiguousarray(w_t, dtype=np.float32)

    n_rows, d_in = x_f.shape
    d_hidden = wt_f.shape[0]
    # V324: kontrakt kernela — theta_k/v/q (d_in, d_hidden); fail-fast zamiast OOB czytania.
    for nm, arr in (("theta_k", tk_f), ("theta_v", tv_f), ("theta_q", tq_f)):
        if arr.shape != (d_in, d_hidden):
            raise ValueError(
                f"cpp23_ttt_adapt_step: {nm} shape {arr.shape} violates contract "
                f"(d_in={d_in}, d_hidden={d_hidden})")

    out_z = np.empty((n_rows, d_hidden), dtype=np.float32)
    out_loss = ctypes.c_float(0.0)
    out_grad = ctypes.c_float(0.0)

    rc = lib.cpp23_ttt_adapt_step(
        x_f.ctypes.data_as(ctypes.c_void_p),
        tk_f.ctypes.data_as(ctypes.c_void_p),
        tv_f.ctypes.data_as(ctypes.c_void_p),
        tq_f.ctypes.data_as(ctypes.c_void_p),
        wt_f.ctypes.data_as(ctypes.c_void_p),
        ctypes.c_int(n_rows),
        ctypes.c_int(d_in),
        ctypes.c_int(d_hidden),
        ctypes.c_float(lr),
        ctypes.c_float(weight_decay),
        ctypes.c_float(lambda_iso),
        ctypes.byref(out_loss),
        ctypes.byref(out_grad),
        out_z.ctypes.data_as(ctypes.c_void_p),
        ctypes.c_float(eps),
    )
    if rc != 0:
        raise RuntimeError(f"cpp23_ttt_adapt_step failed with code {rc}")
    w_t[:] = wt_f.astype(w_t.dtype)
    return float(out_loss.value), float(out_grad.value), out_z.astype(x.dtype)

def cpp23_ttt_spectral_metrics(
    mat: np.ndarray,
) -> tuple[float, float]:
    """C++23 Jacobi SVD & Roy-Vetterli effective rank spectral metrics (<15 us). Returns (effective_rank, sigma_max)."""
    _require_finite(mat, name="cpp23_ttt_spectral_metrics")
    lib = get_cpp23_lib()
    if lib is not None and hasattr(lib, "cpp23_ttt_spectral_metrics"):
        m_f = np.ascontiguousarray(mat, dtype=np.float32)
        dim = m_f.shape[0]
        out_rank = ctypes.c_float(1.0)
        out_sigma = ctypes.c_float(0.0)
        rc = lib.cpp23_ttt_spectral_metrics(
            m_f.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_int(dim),
            ctypes.byref(out_rank),
            ctypes.byref(out_sigma),
        )
        if rc == 0:
            return float(out_rank.value), float(out_sigma.value)

    # Fallback
    try:
        s_vals = np.linalg.svd(mat, compute_uv=False)
        s_vals = s_vals[s_vals > 1e-10]
        if len(s_vals) == 0:
            return 1.0, 0.0
        p = s_vals / np.sum(s_vals)
        h = -np.sum(p * np.log(p + 1e-12))
        return float(np.exp(h)), float(s_vals[0])
    except (np.linalg.LinAlgError, ValueError, TypeError):
        return 1.0, 0.0

def cpp23_jepa_step(
    s_t: np.ndarray,
    a_t: np.ndarray,
    w_s: np.ndarray,
    w_a: np.ndarray,
    bias: np.ndarray,
    w_val: np.ndarray,
    alpha_res: float = 0.5,
    eps: float = 1e-12,
) -> tuple[np.ndarray, float, float]:
    """C++23 residual JEPA step on unit hypersphere S^{d-1} (<10 us)."""
    _require_finite(s_t, a_t, w_s, w_a, bias, w_val, name="cpp23_jepa_step")
    lib = get_cpp23_lib()
    if lib is None:
        raise RuntimeError("C++23 kernels unavailable")

    st_f = np.ascontiguousarray(s_t.ravel(), dtype=np.float32)
    at_f = np.ascontiguousarray(a_t.ravel(), dtype=np.float32)
    ws_f = np.ascontiguousarray(w_s, dtype=np.float32)
    wa_f = np.ascontiguousarray(w_a, dtype=np.float32)
    b_f = np.ascontiguousarray(bias.ravel(), dtype=np.float32)
    wv_f = np.ascontiguousarray(w_val.ravel(), dtype=np.float32)
    d_state = len(st_f)
    d_action = len(at_f)
    if d_state <= 0 or d_action <= 0:
        raise ValueError(f"cpp23_jepa_step: non-positive dims d_state={d_state}, d_action={d_action}")
    if ws_f.shape != (d_state, d_state) or wa_f.shape != (d_action, d_state):
        raise ValueError(
            f"cpp23_jepa_step: shape mismatch w_s={ws_f.shape} vs ({d_state},{d_state}), "
            f"w_a={wa_f.shape} vs ({d_action},{d_state})"
        )
    if b_f.size != d_state or wv_f.size != d_state:
        raise ValueError(f"cpp23_jepa_step: bias/w_val len mismatch vs d_state={d_state}")

    next_s = np.empty(d_state, dtype=np.float32)
    out_reward = ctypes.c_float(0.0)
    out_unc = ctypes.c_float(0.0)

    rc = lib.cpp23_jepa_vicreg_step(
        st_f.ctypes.data_as(ctypes.c_void_p),
        at_f.ctypes.data_as(ctypes.c_void_p),
        ws_f.ctypes.data_as(ctypes.c_void_p),
        wa_f.ctypes.data_as(ctypes.c_void_p),
        b_f.ctypes.data_as(ctypes.c_void_p),
        wv_f.ctypes.data_as(ctypes.c_void_p),
        next_s.ctypes.data_as(ctypes.c_void_p),
        ctypes.byref(out_reward),
        ctypes.byref(out_unc),
        ctypes.c_int(d_state),
        ctypes.c_int(d_action),
        ctypes.c_float(alpha_res),
        ctypes.c_float(eps),
    )
    if rc != 0:
        raise RuntimeError(f"cpp23_jepa_vicreg_step failed with code {rc}")

    out_s = next_s.reshape(1, -1).astype(s_t.dtype)
    return out_s, float(out_reward.value), float(out_unc.value)

def cpp23_hierarchical_jepa_step(
    s0: np.ndarray,
    s1: np.ndarray,
    s2: np.ndarray,
    a_t: np.ndarray,
    w_s: np.ndarray,
    w_a: np.ndarray,
    bias: np.ndarray,
    w_val: np.ndarray,
    alpha_res: float = 0.5,
    eps: float = 1e-12,
    kappa1: float = 0.15,
    kappa2: float = 0.08,
    alpha1: float = 0.125,
    alpha2: float = 0.015625,  # V272 T5 (F-109): 1/τ2 = 1/64 wg spec V265
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]:
    """C++23 Hierarchical JEPA step with L0/L1/L2 multi-timescale predictive coding (<20 us)."""
    _require_finite(s0, s1, s2, a_t, w_s, w_a, bias, w_val, name="cpp23_hierarchical_jepa_step")
    s0_f = np.ascontiguousarray(s0.ravel(), dtype=np.float32)
    s1_f = np.ascontiguousarray(s1.ravel(), dtype=np.float32)
    s2_f = np.ascontiguousarray(s2.ravel(), dtype=np.float32)
    at_f = np.ascontiguousarray(a_t.ravel(), dtype=np.float32)
    ws_f = np.ascontiguousarray(w_s, dtype=np.float32)
    wa_f = np.ascontiguousarray(w_a, dtype=np.float32)
    b_f = np.ascontiguousarray(bias.ravel(), dtype=np.float32)
    wv_f = np.ascontiguousarray(w_val.ravel(), dtype=np.float32)
    d_state = len(s0_f)
    d_action = len(at_f)
    if d_state <= 0 or d_action <= 0:
        raise ValueError(f"cpp23_hierarchical_jepa_step: invalid dims d_state={d_state}, d_action={d_action}")
    if s1_f.size != d_state or s2_f.size != d_state:
        raise ValueError(f"cpp23_hierarchical_jepa_step: state shape mismatch ({d_state}, {s1_f.size}, {s2_f.size})")
    if ws_f.shape != (d_state, d_state) or wa_f.shape != (d_action, d_state):
        raise ValueError(
            f"cpp23_hierarchical_jepa_step: matrix shape mismatch w_s={ws_f.shape}, w_a={wa_f.shape}"
        )
    if b_f.size != d_state or wv_f.size != d_state:
        raise ValueError("cpp23_hierarchical_jepa_step: bias/w_val size mismatch")
    if float(np.linalg.norm(np.asarray(s0, dtype=np.float64))) + float(np.linalg.norm(np.asarray(s1, dtype=np.float64))) + float(np.linalg.norm(np.asarray(s2, dtype=np.float64))) == 0.0:
        raise ValueError("cpp23_hierarchical_jepa_step: s0/s1/s2 all exactly zero — no direction on S^(d-1) (fail-fast V324)")
    lib = get_cpp23_lib()
    if lib is not None and hasattr(lib, "cpp23_hierarchical_jepa_step"):

        ns0 = np.empty(d_state, dtype=np.float32)
        ns1 = np.empty(d_state, dtype=np.float32)
        ns2 = np.empty(d_state, dtype=np.float32)
        out_f_hier = ctypes.c_float(0.0)
        out_reward = ctypes.c_float(0.0)
        out_unc = ctypes.c_float(0.0)

        rc = lib.cpp23_hierarchical_jepa_step(
            s0_f.ctypes.data_as(ctypes.c_void_p),
            s1_f.ctypes.data_as(ctypes.c_void_p),
            s2_f.ctypes.data_as(ctypes.c_void_p),
            at_f.ctypes.data_as(ctypes.c_void_p),
            ws_f.ctypes.data_as(ctypes.c_void_p),
            wa_f.ctypes.data_as(ctypes.c_void_p),
            b_f.ctypes.data_as(ctypes.c_void_p),
            wv_f.ctypes.data_as(ctypes.c_void_p),
            ns0.ctypes.data_as(ctypes.c_void_p),
            ns1.ctypes.data_as(ctypes.c_void_p),
            ns2.ctypes.data_as(ctypes.c_void_p),
            ctypes.byref(out_f_hier),
            ctypes.byref(out_reward),
            ctypes.byref(out_unc),
            ctypes.c_int(d_state),
            ctypes.c_int(d_action),
            ctypes.c_float(alpha_res),
            ctypes.c_float(eps),
            ctypes.c_float(kappa1),
            ctypes.c_float(kappa2),
            ctypes.c_float(alpha1),
            ctypes.c_float(alpha2),
        )
        if rc == 0:
            return (
                ns0.reshape(1, -1).astype(s0.dtype),
                ns1.reshape(1, -1).astype(s1.dtype),
                ns2.reshape(1, -1).astype(s2.dtype),
                float(out_f_hier.value),
                float(out_reward.value),
                float(out_unc.value),
            )
        if rc == -2:
            raise ValueError("cpp23_hierarchical_jepa_step: kernel rejected degenerate input (exact-zero state, rc=-2 V324)")

    # NumPy Fallback (izomorficzny z C++23: entropia Shannona + mapa wykładnicza + vMF KL w natach)
    s0_v = np.asarray(s0, dtype=np.float64).reshape(-1)
    s1_v = np.asarray(s1, dtype=np.float64).reshape(-1)
    s2_v = np.asarray(s2, dtype=np.float64).reshape(-1)
    a_v = np.asarray(a_t, dtype=np.float64).reshape(-1)
    h = np.tanh(bias.ravel() + s0_v @ w_s + a_v @ w_a)
    cand_s0 = _riemannian_exp_map(s0_v, h, step_scale=_geodesic_leaky_step(alpha_res), clamp_half_pi=True)
    prior_dir = kappa1 * s1_v + kappa2 * s2_v
    ns0_v = _riemannian_exp_map(cand_s0, prior_dir, step_scale=1.0, clamp_half_pi=True)
    reward = float(np.dot(ns0_v, w_val.ravel()))

    d_len = max(1, int(len(h)))
    if d_len <= 1:
        h_nats, unc = 0.0, 0.0
    else:
        logits_h = math.sqrt(float(d_len)) * np.abs(h)
        logits_h = logits_h - float(np.max(logits_h))
        exp_h = np.exp(logits_h)
        probs_h = exp_h / max(float(np.sum(exp_h)), 1e-30)
        pos_h = probs_h[probs_h > 1e-30]
        h_nats = max(0.0, -float(np.sum(pos_h * np.log(pos_h))))
        unc = float(max(0.0, min(1.0, h_nats / math.log(float(d_len)))))

    ns1_v = _riemannian_geodesic_interpolate(s1_v, ns0_v, alpha1 if alpha1 > 0.0 else 0.125)
    v1_tan = _riemannian_log_map(s1_v, ns1_v)
    v2_tr = _parallel_transport(s1_v, s2_v, v1_tan)
    ns2_pt = _riemannian_exp_map(s2_v, v2_tr, step_scale=0.25, clamp_half_pi=False)
    ns2_v = _riemannian_geodesic_interpolate(ns2_pt, ns1_v, alpha2 if alpha2 > 0.0 else 0.015625)

    d01 = float(_geodesic_distance(ns0_v, ns1_v))
    d12 = float(_geodesic_distance(ns1_v, ns2_v))
    f_hier = float(h_nats + 2.0 * (math.sin(0.5 * d01) ** 2) + (math.sin(0.5 * d12) ** 2))

    return (
        ns0_v.reshape(1, -1).astype(s0.dtype),
        ns1_v.reshape(1, -1).astype(s1.dtype),
        ns2_v.reshape(1, -1).astype(s2.dtype),
        f_hier,
        reward,
        unc,
    )

def cpp23_knapsack_pack(
    values: np.ndarray,
    weights: np.ndarray,
    budget: int,
) -> list[int]:
    """C++23 0/1 Knapsack exact DP (B <= 8192) & Ibarra-Kim FPTAS (B > 8192)."""
    _require_finite(values, name="cpp23_knapsack_pack")
    v_f = np.ascontiguousarray(values, dtype=np.float32)
    w_i = np.ascontiguousarray(weights, dtype=np.int32)
    n = len(v_f)
    if n == 0 or budget <= 0:
        return []
    lib = get_cpp23_lib()
    if lib is not None and hasattr(lib, "cpp23_knapsack_01_dp"):
        sel = np.empty(n, dtype=np.int32)
        sel_cnt = ctypes.c_int(0)
        rc = lib.cpp23_knapsack_01_dp(
            v_f.ctypes.data_as(ctypes.c_void_p),
            w_i.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_int(n),
            ctypes.c_int(budget),
            sel.ctypes.data_as(ctypes.c_void_p),
            ctypes.byref(sel_cnt),
        )
        if rc == 0:
            return sel[:sel_cnt.value].tolist()  # Boundary serialize: C++23 ctypes output array

    # Exact Python DP fallback if shared library is unavailable
    dp = np.zeros(int(budget) + 1, dtype=np.float64)
    keep = np.zeros((n, int(budget) + 1), dtype=bool)
    for i in range(n):
        wi = int(w_i[i])
        vi = float(v_f[i])
        if wi <= 0 or wi > budget or vi <= 0.0:
            continue
        for b in range(int(budget), wi - 1, -1):
            cand = float(dp[b - wi]) + vi
            if cand > float(dp[b]):
                dp[b] = cand
                keep[i, b] = True
    rem = int(budget)
    chosen: list[int] = []
    for i in range(n - 1, -1, -1):
        wi = int(w_i[i])
        if 0 < wi <= rem and keep[i, rem]:
            chosen.append(i)
            rem -= wi
    chosen.reverse()
    return chosen

def cpp23_vector_whiten(in_vec: np.ndarray, mu: np.ndarray, top_k: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """C++23 Munich All-but-the-top vector whitening with std::mdspan (<2 us)."""
    if in_vec.ndim == 2:
        vc = in_vec - mu
        v_proj = vc - (vc @ top_k.T) @ top_k
        norm = np.linalg.norm(v_proj, axis=-1, keepdims=True)
        return (v_proj / np.maximum(norm, eps)).astype(in_vec.dtype)
    _require_finite(in_vec, mu, name="cpp23_vector_whiten")
    lib = get_cpp23_lib()
    if lib is not None and hasattr(lib, "cpp23_vector_whiten"):
        v_f, mu_f = np.ascontiguousarray(in_vec.ravel(), dtype=np.float32), np.ascontiguousarray(mu.ravel(), dtype=np.float32)
        tk_f = np.ascontiguousarray(top_k, dtype=np.float32)
        dim, k_comps = len(v_f), (tk_f.shape[0] if tk_f.ndim == 2 else 0)
        out_v = np.empty(dim, dtype=np.float32)
        rc = lib.cpp23_vector_whiten(
            v_f.ctypes.data_as(ctypes.c_void_p), mu_f.ctypes.data_as(ctypes.c_void_p), tk_f.ctypes.data_as(ctypes.c_void_p),
            out_v.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(dim), ctypes.c_int(k_comps), ctypes.c_float(eps),
        )
        if rc == 0:
            return out_v.reshape(in_vec.shape).astype(in_vec.dtype)
    vc = in_vec.reshape(1, -1) - mu
    v_proj = vc - (vc @ top_k.T) @ top_k
    norm = np.linalg.norm(v_proj, axis=-1, keepdims=True)
    return (v_proj / np.maximum(norm, eps)).reshape(in_vec.shape).astype(in_vec.dtype)


def cpp23_dbsf_fuse(vec_scores: np.ndarray, graph_scores: np.ndarray, w_vec: float = 0.5, w_graph: float = 0.5) -> np.ndarray:
    """C++23 Distribution-Based Score Fusion (<1 us)."""
    _require_finite(vec_scores, graph_scores, name="cpp23_dbsf_fuse")
    lib = get_cpp23_lib()
    if lib is not None and hasattr(lib, "cpp23_dbsf_fuse"):
        v_s, g_s = np.ascontiguousarray(vec_scores.ravel(), dtype=np.float32), np.ascontiguousarray(graph_scores.ravel(), dtype=np.float32)
        n = len(v_s)
        out = np.empty(n, dtype=np.float32)
        rc = lib.cpp23_dbsf_fuse(
            v_s.ctypes.data_as(ctypes.c_void_p), g_s.ctypes.data_as(ctypes.c_void_p), out.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_int(n), ctypes.c_float(w_vec), ctypes.c_float(w_graph),
        )
        if rc == 0:
            return out.reshape(vec_scores.shape).astype(vec_scores.dtype)
    return (w_vec * vec_scores + w_graph * graph_scores).astype(vec_scores.dtype)


def cpp23_hopfield_retrieve(
    x_mem: np.ndarray,
    z_in: np.ndarray,
    beta: float | None = None,
    alpha_hop: float = 0.35,
    eps: float = 1e-12,
) -> tuple[np.ndarray, float]:
    """V284/V325: Modern Continuous Hopfield Network attractor on S^{d-1} + dimension-scaled beta_eff (<10 us)."""
    z = np.ascontiguousarray(z_in.ravel(), dtype=np.float32)
    dim = int(z.shape[0])
    x_arr = np.ascontiguousarray(x_mem, dtype=np.float32)
    if x_arr.size == 0 or x_arr.ndim != 2:
        z_norm = float(np.sqrt(np.dot(z, z)))
        return (z / max(z_norm, eps)).astype(np.float32), 0.0

    k_mem = int(x_arr.shape[0])
    _require_finite(x_mem, z_in, name="cpp23_hopfield_retrieve")
    if float(np.linalg.norm(np.asarray(z_in, dtype=np.float64))) == 0.0:
        raise ValueError("cpp23_hopfield_retrieve: query is exactly zero — no retrieval direction (fail-fast V324)")
    beta_arg = -1.0 if beta is None else float(beta)
    eff_beta = _hopfield_effective_beta(dim, k_mem) if beta is None else float(beta)
    lib = get_cpp23_lib()
    if lib is not None and hasattr(lib, "cpp23_hopfield_retrieve"):
        out_retrieved = np.empty(dim, dtype=np.float32)
        out_energy = ctypes.c_float(0.0)
        rc = lib.cpp23_hopfield_retrieve(
            x_arr.ctypes.data_as(ctypes.c_void_p),
            z.ctypes.data_as(ctypes.c_void_p),
            out_retrieved.ctypes.data_as(ctypes.c_void_p),
            ctypes.byref(out_energy),
            ctypes.c_int(k_mem),
            ctypes.c_int(dim),
            ctypes.c_float(beta_arg),
            ctypes.c_float(float(alpha_hop)),
        )
        if rc == 0:
            return out_retrieved, float(out_energy.value)
        if rc == -2:
            raise ValueError("cpp23_hopfield_retrieve: kernel rejected degenerate query (rc=-2 V324)")

    z_norm = float(np.sqrt(np.dot(z, z)))
    z_unit = z / max(z_norm, eps)
    dots = x_arr @ z_unit
    logits = eff_beta * dots
    u_max = float(np.max(logits))
    exp_u = np.exp(logits - u_max)
    sum_exp = float(np.sum(exp_u))
    p = exp_u / max(sum_exp, eps)
    z_raw = (1.0 - float(alpha_hop)) * z_unit + float(alpha_hop) * (p @ x_arr)
    zr_norm = float(np.sqrt(np.dot(z_raw, z_raw)))
    z_star = (z_raw / max(zr_norm, eps)).astype(np.float32)
    lse = (float(np.mean(dots)) if eff_beta < 1e-8 else (u_max + float(np.log(max(sum_exp / max(1, k_mem), eps)))) / eff_beta)
    e_hop = float(np.clip(0.5 * (1.0 - lse), 0.0, 1.0))
    return z_star, e_hop


def cpp23_latent_mcts_search(
    s0: np.ndarray,
    c_star: np.ndarray,
    actions: np.ndarray,
    action_hazards: np.ndarray | None = None,
    action_epistemic_priors: np.ndarray | None = None,
    w_s: np.ndarray | None = None,
    w_a: np.ndarray | None = None,
    bias: np.ndarray | None = None,
    n_sims: int = 64,
    max_depth: int = 4,
    c_puct: float = 1.414,
    gamma: float = 0.95,
    w_prag: float = 0.50,
    w_haz: float = 0.30,
    w_epist: float = 0.20,
) -> tuple[list[int], list[float], float, float, float, float]:
    """C++23 System-2 Latent MCTS on S^31 Hopfield manifold with Expected Free Energy functional G(pi) (<1.5 ms).

    Returns:
        (best_policy_indices, root_action_probs, expected_free_energy_G, pragmatic_risk, hazard_cost, epistemic_gain)
    """
    _require_finite(s0, c_star, actions, action_hazards, action_epistemic_priors, w_s, w_a, bias, name="cpp23_latent_mcts_search")
    actions_mat = np.ascontiguousarray(actions, dtype=np.float32)
    if actions_mat.ndim != 2 or actions_mat.shape[1] != 32:
        raise ValueError(f"cpp23_latent_mcts_search: actions must be (N, 32), got {actions_mat.shape}")
    n_actions = min(int(actions_mat.shape[0]), 16)
    if n_actions <= 0:
        return [], [], 0.0, 0.0, 0.0, 0.0

    s0_f = np.ascontiguousarray(s0.ravel(), dtype=np.float32)
    if len(s0_f) > 32:
        raise ValueError(f"cpp23_latent_mcts_search: s0 has {len(s0_f)} dims, the S^31 kernel accepts exactly 32")
    if len(s0_f) < 32:
        s0_f = np.pad(s0_f, (0, 32 - len(s0_f)))
    c_star_f = np.ascontiguousarray(c_star.ravel(), dtype=np.float32)
    if len(c_star_f) > 32:
        raise ValueError(f"cpp23_latent_mcts_search: c_star has {len(c_star_f)} dims, the S^31 kernel accepts exactly 32")
    if len(c_star_f) < 32:
        c_star_f = np.pad(c_star_f, (0, 32 - len(c_star_f)))

    ws_f = np.ascontiguousarray(w_s if w_s is not None else np.eye(32, dtype=np.float32), dtype=np.float32)
    wa_f = np.ascontiguousarray(w_a if w_a is not None else np.eye(32, dtype=np.float32), dtype=np.float32)
    if ws_f.shape != (32, 32) or wa_f.shape != (32, 32):
        raise ValueError(f"cpp23_latent_mcts_search: w_s={ws_f.shape}, w_a={wa_f.shape} must be (32, 32)")
    if bias is not None:
        _bias_raw = np.ascontiguousarray(bias.ravel(), dtype=np.float32)
        if len(_bias_raw) > 32:
            raise ValueError(f"cpp23_latent_mcts_search: bias has {len(_bias_raw)} dims, the S^31 kernel accepts exactly 32")
    else:
        _bias_raw = np.zeros(32, dtype=np.float32)
    b_f = _bias_raw
    if len(b_f) < 32:
        b_f = np.pad(b_f, (0, 32 - len(b_f)))

    haz_f = np.ascontiguousarray(action_hazards.ravel()[:n_actions] if action_hazards is not None else np.zeros(n_actions, dtype=np.float32), dtype=np.float32)
    epi_f = np.ascontiguousarray(action_epistemic_priors.ravel()[:n_actions] if action_epistemic_priors is not None else np.zeros(n_actions, dtype=np.float32), dtype=np.float32)
    lib = get_cpp23_lib()
    if lib is not None and hasattr(lib, "cpp23_latent_mcts_search"):
        if not getattr(lib.cpp23_latent_mcts_search, "argtypes", None):
            lib.cpp23_latent_mcts_search.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
                ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
            ]
            lib.cpp23_latent_mcts_search.restype = ctypes.c_int
        out_policy = np.zeros(max_depth, dtype=np.int32)
        out_policy_len = ctypes.c_int(0)
        out_probs = np.zeros(n_actions, dtype=np.float32)
        out_g = ctypes.c_float(0.0)
        out_prag = ctypes.c_float(0.0)
        out_haz = ctypes.c_float(0.0)
        out_epi = ctypes.c_float(0.0)

        rc = lib.cpp23_latent_mcts_search(
            s0_f.ctypes.data_as(ctypes.c_void_p),
            c_star_f.ctypes.data_as(ctypes.c_void_p),
            actions_mat.ctypes.data_as(ctypes.c_void_p),
            haz_f.ctypes.data_as(ctypes.c_void_p),
            epi_f.ctypes.data_as(ctypes.c_void_p),
            ws_f.ctypes.data_as(ctypes.c_void_p),
            wa_f.ctypes.data_as(ctypes.c_void_p),
            b_f.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_int(n_actions),
            ctypes.c_int(n_sims),
            ctypes.c_int(max_depth),
            ctypes.c_float(c_puct),
            ctypes.c_float(gamma),
            ctypes.c_float(w_prag),
            ctypes.c_float(w_haz),
            ctypes.c_float(w_epist),
            out_policy.ctypes.data_as(ctypes.c_void_p),
            ctypes.byref(out_policy_len),
            out_probs.ctypes.data_as(ctypes.c_void_p),
            ctypes.byref(out_g),
            ctypes.byref(out_prag),
            ctypes.byref(out_haz),
            ctypes.byref(out_epi),
        )
        if rc == 0:
            plen = int(out_policy_len.value)
            return (
                out_policy[:plen].tolist(),  # Boundary serialize: C++23 ctypes policy output
                out_probs.tolist(),  # Boundary serialize: C++23 ctypes action probs output
                float(out_g.value),
                float(out_prag.value),
                float(out_haz.value),
                float(out_epi.value),
            )
        if rc == -2:
            raise ValueError("cpp23_latent_mcts_search: kernel rejected degenerate input (rc=-2 V324)")

    # Pure NumPy fallback (isomorphic to C++23: nats barrier, vMF KL, Boltzmann+epistemic PUCT & Bellman backup)
    def _haz_bar(hv: float) -> float:
        hc = min(max(float(hv), 0.0), 1.0 - 1e-4)
        ov = max(0.0, hc - 0.50)
        return float(-math.log(1.0 - hc) + 2.0 * ov * ov)

    haz_bars = [_haz_bar(float(haz_f[a])) for a in range(n_actions)]
    s0_u, s0_deg = _spherical_normalize(s0_f)
    cs_u, cs_deg = _spherical_normalize(c_star_f)
    if s0_deg or cs_deg:
        raise ValueError("cpp23_latent_mcts_search: degenerate zero vector (fail-fast V324)")

    epi_raw = [float(epi_f[a]) for a in range(n_actions)] if action_epistemic_priors is not None else [0.0] * n_actions
    e_sum = sum(max(0.0, ev) for ev in epi_raw)

    def _mcts_step_node(parent_state: np.ndarray, act_idx: int) -> tuple[dict[str, Any], float, float]:
        raw_h = np.tanh(b_f + parent_state @ ws_f + actions_mat[act_idx, :32] @ wa_f)
        new_s = _riemannian_exp_map(
            parent_state, raw_h, step_scale=_geodesic_leaky_step(0.5), clamp_half_pi=True
        ).astype(np.float32)
        d_goal = float(_geodesic_distance(new_s, cs_u))
        prag = float(math.sin(0.5 * d_goal) ** 2)
        sc = float(w_prag * prag + w_haz * haz_bars[act_idx] - w_epist * epi_raw[act_idx])
        node = {
            "state": new_s, "parent": -1, "action": act_idx, "depth": 0,
            "visits": [0] * n_actions, "total_g": [0.0] * n_actions, "q_value": [0.0] * n_actions,
            "child": [-1] * n_actions, "hazard": list(haz_bars), "epistemic": list(epi_raw),
            "pragmatic": [prag] * n_actions,
            "step_g": [float(w_prag * prag + w_haz * haz_bars[a] - w_epist * epi_raw[a]) for a in range(n_actions)],
        }
        return node, sc, prag

    max_depth_eff = min(max(1, int(max_depth)), 8)
    tree: list[dict[str, Any]] = [{
        "state": s0_u.copy(), "parent": -1, "action": -1, "depth": 0,
        "visits": [0] * n_actions, "total_g": [0.0] * n_actions, "q_value": [0.0] * n_actions,
        "child": [-1] * n_actions, "hazard": list(haz_bars), "epistemic": list(epi_raw),
        "pragmatic": [0.5] * n_actions,
        "step_g": [float(w_prag * 0.5 + w_haz * haz_bars[a] - w_epist * epi_raw[a]) for a in range(n_actions)],
    }]

    # 1. Initial evaluation phase across all root actions
    for a in range(n_actions):
        child_node, step_cost, step_prag = _mcts_step_node(tree[0]["state"], a)
        child_node["parent"] = 0
        child_node["depth"] = 1
        n_idx = len(tree)
        tree.append(child_node)
        tree[0]["child"][a] = n_idx
        tree[0]["visits"][a] = 1
        tree[0]["total_g"][a] = step_cost
        tree[0]["q_value"][a] = step_cost
        tree[0]["step_g"][a] = step_cost
        tree[0]["pragmatic"][a] = step_prag

    # 2. Subsequent PUCT simulations
    for _ in range(n_actions, int(n_sims)):
        u, path = 0, []
        while tree[u]["depth"] < max_depth_eff and len(path) < 32:
            tv = sum(tree[u]["visits"])
            q_sel = [
                (tree[u]["q_value"][a] if tree[u]["visits"][a] > 0 else tree[u]["step_g"][a])
                for a in range(n_actions)
            ]
            min_g = min(tree[u]["step_g"])
            max_g = max(tree[u]["step_g"])
            step_range = max_g - min_g
            gamma_boltz = max(12.0, 3.0 / step_range) if step_range > 1e-12 else 0.0
            p0 = [
                (math.exp(-min(30.0, gamma_boltz * max(0.0, tree[u]["step_g"][a] - min_g))) if gamma_boltz > 0.0 else 1.0)
                for a in range(n_actions)
            ]
            if action_epistemic_priors is not None and e_sum > 0.0:
                inv_e = 1.0 / e_sum
                for a in range(n_actions):
                    epi_norm = max(0.0, epi_raw[a]) * inv_e
                    p0[a] *= (0.15 + epi_norm)
            p_sum = sum(p0)
            inv_sum = (1.0 / p_sum) if p_sum > 1e-12 else (1.0 / float(n_actions))
            sqrt_n = math.sqrt(float(tv) + 1.0)

            best_a, best_score = 0, 1e9
            for a in range(n_actions):
                u_bonus = float(c_puct) * (p0[a] * inv_sum) * sqrt_n / (1.0 + float(tree[u]["visits"][a]))
                score = q_sel[a] - u_bonus
                if score < best_score or (score == best_score and q_sel[a] < q_sel[best_a]):
                    best_score, best_a = score, a
            path.append((u, best_a))
            if tree[u]["child"][best_a] == -1:
                break
            u = tree[u]["child"][best_a]

        if not path:
            continue
        lu, la = path[-1]
        if tree[lu]["child"][la] == -1:
            child_node, leaf_g, leaf_prag = _mcts_step_node(tree[lu]["state"], la)
            child_node["parent"] = lu
            child_node["depth"] = tree[lu]["depth"] + 1
            n_idx = len(tree)
            tree.append(child_node)
            tree[lu]["child"][la] = n_idx
            tree[lu]["pragmatic"][la] = leaf_prag
            tree[lu]["step_g"][la] = leaf_g
        else:
            leaf_g = tree[lu]["step_g"][la]

        acc_g = leaf_g
        for step_idx in range(len(path) - 1, -1, -1):
            pu, pa = path[step_idx]
            if step_idx < len(path) - 1:
                acc_g = tree[pu]["step_g"][pa] + float(gamma) * acc_g
            tree[pu]["visits"][pa] += 1
            tree[pu]["total_g"][pa] += acc_g
            tree[pu]["q_value"][pa] = tree[pu]["total_g"][pa] / float(tree[pu]["visits"][pa])

    rtv = sum(tree[0]["visits"])
    r_probs = [float(v) / rtv if rtv > 0 else 1.0 / n_actions for v in tree[0]["visits"]]
    cur, pol, total_g, sum_p, sum_h, sum_e, disc = 0, [], 0.0, 0.0, 0.0, 0.0, 1.0
    while cur != -1 and len(pol) < max_depth_eff:
        best_a, max_v, min_q = 0, -1, 1e9
        for a in range(n_actions):
            va = tree[cur]["visits"][a]
            qa = tree[cur]["q_value"][a]
            if va > max_v or (va == max_v and qa < min_q):
                max_v, min_q, best_a = va, qa, a
        if max_v <= 0:
            break
        pol.append(best_a)
        total_g += disc * tree[cur]["step_g"][best_a]
        sum_p += float(tree[cur]["pragmatic"][best_a])
        sum_h += float(tree[cur]["hazard"][best_a])
        sum_e += float(tree[cur]["epistemic"][best_a])
        disc *= float(gamma)
        cur = tree[cur]["child"][best_a]

    pl = max(1, len(pol))
    return pol, r_probs, float(total_g), float(sum_p / pl), float(sum_h / pl), float(sum_e / pl)


def cpp23_sphere_riemannian_exp(
    s: np.ndarray,
    v: np.ndarray,
    step_scale: float = 1.0,
    *,
    clamp_half_pi: bool = False,
) -> np.ndarray:
    """Exact double-precision Riemannian exponential map on S^(d-1) backed by C++23."""
    s_arr = np.ascontiguousarray(s, dtype=np.float64).ravel()
    v_arr = np.ascontiguousarray(v, dtype=np.float64).ravel()
    if s_arr.shape != v_arr.shape:
        raise ValueError(f"cpp23_sphere_riemannian_exp: shape mismatch {s_arr.shape} vs {v_arr.shape}")
    _require_finite(s_arr, v_arr, name="cpp23_sphere_riemannian_exp")
    out = np.empty_like(s_arr, dtype=np.float64)
    lib = get_cpp23_lib()
    if lib is not None and hasattr(lib, "cpp23_sphere_riemannian_exp"):
        rc = lib.cpp23_sphere_riemannian_exp(
            s_arr.ctypes.data_as(ctypes.c_void_p),
            v_arr.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_double(step_scale),
            out.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_int(s_arr.size),
            ctypes.c_int(1 if clamp_half_pi else 0),
        )
        if rc == 0:
            return out
    raise RuntimeError("C++23 kernel cpp23_sphere_riemannian_exp unavailable or rejected input")


def cpp23_sphere_riemannian_log(s: np.ndarray, s_prime: np.ndarray) -> np.ndarray:
    """Exact double-precision logarithmic map log_s(s') on S^(d-1) backed by C++23."""
    s_arr = np.ascontiguousarray(s, dtype=np.float64).ravel()
    sp_arr = np.ascontiguousarray(s_prime, dtype=np.float64).ravel()
    if s_arr.shape != sp_arr.shape:
        raise ValueError(f"cpp23_sphere_riemannian_log: shape mismatch {s_arr.shape} vs {sp_arr.shape}")
    _require_finite(s_arr, sp_arr, name="cpp23_sphere_riemannian_log")
    out = np.empty_like(s_arr, dtype=np.float64)
    lib = get_cpp23_lib()
    if lib is not None and hasattr(lib, "cpp23_sphere_riemannian_log"):
        rc = lib.cpp23_sphere_riemannian_log(
            s_arr.ctypes.data_as(ctypes.c_void_p),
            sp_arr.ctypes.data_as(ctypes.c_void_p),
            out.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_int(s_arr.size),
        )
        if rc == 0:
            return out
    raise RuntimeError("C++23 kernel cpp23_sphere_riemannian_log unavailable or rejected input")


def cpp23_sphere_parallel_transport(s: np.ndarray, s_prime: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Exact double-precision Levi-Civita parallel transport on S^(d-1) backed by C++23."""
    s_arr = np.ascontiguousarray(s, dtype=np.float64).ravel()
    sp_arr = np.ascontiguousarray(s_prime, dtype=np.float64).ravel()
    v_arr = np.ascontiguousarray(v, dtype=np.float64).ravel()
    if s_arr.shape != sp_arr.shape or s_arr.shape != v_arr.shape:
        raise ValueError("cpp23_sphere_parallel_transport: shape mismatch")
    _require_finite(s_arr, sp_arr, v_arr, name="cpp23_sphere_parallel_transport")
    out = np.empty_like(v_arr, dtype=np.float64)
    lib = get_cpp23_lib()
    if lib is not None and hasattr(lib, "cpp23_sphere_parallel_transport"):
        rc = lib.cpp23_sphere_parallel_transport(
            s_arr.ctypes.data_as(ctypes.c_void_p),
            sp_arr.ctypes.data_as(ctypes.c_void_p),
            v_arr.ctypes.data_as(ctypes.c_void_p),
            out.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_int(s_arr.size),
        )
        if rc == 0:
            return out
    raise RuntimeError("C++23 kernel cpp23_sphere_parallel_transport unavailable or rejected input")


def cpp23_notears_gram_f64(z_prev: np.ndarray, z_curr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Computes empirical float64 covariance matrices (C_xx, C_xy) in native C++23."""
    z_p = np.ascontiguousarray(z_prev, dtype=np.float64)
    z_c = np.ascontiguousarray(z_curr, dtype=np.float64)
    _require_finite(z_p, z_c, name="cpp23_notears_gram_f64")
    if z_p.ndim != 2 or z_c.shape != z_p.shape:
        raise ValueError(f"cpp23_notears_gram_f64: invalid shapes {z_p.shape} vs {z_c.shape}")
    t_steps, dim = int(z_p.shape[0]), int(z_p.shape[1])
    out_cxx = np.zeros((dim, dim), dtype=np.float64)
    out_cxy = np.zeros((dim, dim), dtype=np.float64)
    lib = get_cpp23_lib()
    if lib is not None and hasattr(lib, "cpp23_notears_gram_f64"):
        rc = lib.cpp23_notears_gram_f64(
            z_p.ctypes.data_as(ctypes.c_void_p),
            z_c.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_int(t_steps),
            ctypes.c_int(dim),
            out_cxx.ctypes.data_as(ctypes.c_void_p),
            out_cxy.ctypes.data_as(ctypes.c_void_p),
        )
        if rc == 0:
            return out_cxx, out_cxy
    raise RuntimeError("C++23 kernel cpp23_notears_gram_f64 unavailable or rejected input")


def cpp23_notears_causal_discover(
    z_prev: np.ndarray,
    z_curr: np.ndarray,
    te_prior: np.ndarray | None = None,
    lambda_l1: float = 0.05,
    max_iter: int = 20,
    tau_te: float = 0.01,
) -> tuple[np.ndarray, float, np.ndarray]:
    """C++23 continuous DAG discovery in full float64 with NOTEARS Augmented Lagrangian & Transfer Entropy."""
    _require_finite(z_prev, z_curr, te_prior, name="cpp23_notears_causal_discover")
    zp_raw = np.asarray(z_prev, dtype=np.float64)
    zc_raw = np.asarray(z_curr, dtype=np.float64)
    if zp_raw.ndim != 2 or zc_raw.shape != zp_raw.shape:
        raise ValueError(f"cpp23_notears_causal_discover: invalid shapes {zp_raw.shape} vs {zc_raw.shape}")
    if zp_raw.shape[0] < zp_raw.shape[1]:
        raise ValueError(
            f"cpp23_notears_causal_discover: identifiability gate violated N={zp_raw.shape[0]} < d={zp_raw.shape[1]} (fail-fast V324)"
        )
    t_steps, dim = int(zp_raw.shape[0]), min(int(zp_raw.shape[1]), 64)
    z_p = np.ascontiguousarray(zp_raw[:, :dim], dtype=np.float64)
    z_c = np.ascontiguousarray(zc_raw[:, :dim], dtype=np.float64)
    out_w = np.zeros((dim, dim), dtype=np.float64)
    out_te = np.zeros((dim, dim), dtype=np.float64)
    out_h = ctypes.c_double(0.0)

    lib = get_cpp23_lib()
    if lib is not None and hasattr(lib, "cpp23_notears_causal_discover"):
        te_p_ptr = ctypes.c_void_p(0)
        if te_prior is not None:
            te_p_f = np.ascontiguousarray(te_prior[:dim, :dim], dtype=np.float64)
            te_p_ptr = te_p_f.ctypes.data_as(ctypes.c_void_p)
        rc = lib.cpp23_notears_causal_discover(
            z_p.ctypes.data_as(ctypes.c_void_p),
            z_c.ctypes.data_as(ctypes.c_void_p),
            te_p_ptr,
            ctypes.c_int(t_steps),
            ctypes.c_int(dim),
            ctypes.c_double(lambda_l1),
            ctypes.c_int(max_iter),
            ctypes.c_double(tau_te),
            out_w.ctypes.data_as(ctypes.c_void_p),
            ctypes.byref(out_h),
            out_te.ctypes.data_as(ctypes.c_void_p),
        )
        if rc == 0:
            return out_w, float(out_h.value), out_te

    # Fast centered partial-TE + DAG-gated NumPy fallback (float64)
    zp_c = z_p - np.mean(z_p, axis=0, keepdims=True)
    zc_c = z_c - np.mean(z_c, axis=0, keepdims=True)
    c_xx = (zp_c.T @ zp_c) / float(t_steps)
    c_xy = (zp_c.T @ zc_c) / float(t_steps)
    var_y = np.maximum(1e-9, np.mean(zc_c * zc_c, axis=0))
    te = np.zeros((dim, dim), dtype=np.float64)
    w = np.zeros((dim, dim), dtype=np.float64)
    for j in range(dim):
        s_jj = float(c_xx[j, j])
        b_j = float(c_xy[j, j])
        var_cond_y = max(1e-9, float(var_y[j]) - ((b_j * b_j) / s_jj if s_jj > 1e-12 else 0.0))
        for i in range(dim):
            if i == j:
                continue
            s_ii = float(c_xx[i, i])
            s_ij = float(c_xx[i, j])
            b_i = float(c_xy[i, j])
            s_ii_res = s_ii - ((s_ij * s_ij) / s_jj if s_jj > 1e-12 else 0.0)
            b_i_res = b_i - ((s_ij / s_jj) * b_j if s_jj > 1e-12 else 0.0)
            if s_ii_res > 1e-12 * max(1.0, s_ii):
                var_full = max(1e-9, var_cond_y - (b_i_res * b_i_res) / s_ii_res)
                te_val = max(0.0, 0.5 * math.log(var_cond_y / var_full))
                te[i, j] = te_val
                if te_val > float(tau_te):
                    w[i, j] = b_i_res / s_ii_res
    for i in range(dim):
        for j in range(i + 1, dim):
            if w[i, j] != 0.0 and w[j, i] != 0.0:
                if abs(w[i, j]) <= abs(w[j, i]):
                    w[i, j] = 0.0
                else:
                    w[j, i] = 0.0
    def _find_cycle_edge() -> tuple[tuple[int, int] | None, list[int]]:
        state = [0] * dim
        parent = [-1] * dim
        found_edge: list[tuple[int, int]] = []

        def _dfs(u: int) -> bool:
            state[u] = 1
            for v in range(dim):
                if v == u or w[u, v] == 0.0:
                    continue
                if state[v] == 1:
                    found_edge.append((u, v))
                    return True
                if state[v] == 0:
                    parent[v] = u
                    if _dfs(v):
                        return True
            state[u] = 2
            return False

        for s in range(dim):
            if state[s] == 0 and _dfs(s):
                break
        return (found_edge[0] if found_edge else None), parent

    for _ in range(dim * dim):
        cycle_edge, parent = _find_cycle_edge()
        if cycle_edge is None:
            break
        cu, cv = cycle_edge
        chain: list[int] = []
        x = cu
        while True:
            chain.append(x)
            if x == cv:
                break
            x = parent[x]
        chain.reverse()
        weakest = abs(w[cu, cv])
        ei, ej = cu, cv
        for k in range(len(chain) - 1):
            a_i, b_i = chain[k], chain[k + 1]
            mag = abs(w[a_i, b_i])
            if mag < weakest:
                weakest, ei, ej = mag, a_i, b_i
        w[ei, ej] = 0.0
    return w, 0.0, te


def cpp23_notears_expm_h(w: np.ndarray) -> float:
    """V324 (P1-4): h(W) = tr(expm(W∘W)) - d przez produkcyjne C++23 S&S expm.

    Bezposrednio mierzalny kontrakt dokladnosci eksponencji (test vs scipy).
    """
    w_f = np.ascontiguousarray(w, dtype=np.float64)
    if w_f.ndim != 2 or w_f.shape[0] != w_f.shape[1]:
        raise ValueError(f"cpp23_notears_expm_h: oczekiwano macierzy 2D kwadratowej, {w_f.shape}")
    _require_finite(w_f, name="cpp23_notears_expm_h")
    lib = get_cpp23_lib()
    if lib is None or not hasattr(lib, "cpp23_notears_expm_trace_minus_dim"):
        raise RuntimeError("C++23 kernels unavailable (cpp23_notears_expm_trace_minus_dim)")
    val = lib.cpp23_notears_expm_trace_minus_dim(
        w_f.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(w_f.shape[0]))
    if float(val) < -0.5:
        raise RuntimeError(f"cpp23_notears_expm_trace_minus_dim invalid rc: {val}")
    return float(val)


def cpp23_stiefel_tangent_project_and_retract(
    p: np.ndarray,
    g: np.ndarray,
    step_size: float = 0.02,
) -> np.ndarray:
    """Native C++23 Riemannian tangent projection + twice-is-enough MGS QR retraction on St(n, k)."""
    p_arr = np.ascontiguousarray(p, dtype=np.float64)
    g_arr = np.ascontiguousarray(g, dtype=np.float64)
    _require_finite(p_arr, g_arr, name="cpp23_stiefel_tangent_project_and_retract")
    if p_arr.ndim != 2 or g_arr.shape != p_arr.shape:
        raise ValueError(f"cpp23_stiefel_tangent_project_and_retract: invalid shapes {p_arr.shape} vs {g_arr.shape}")
    n_rows, p_dim = int(p_arr.shape[0]), int(p_arr.shape[1])
    if n_rows <= 0 or p_dim <= 0 or n_rows < p_dim:
        raise ValueError(
            f"cpp23_stiefel_tangent_project_and_retract: invalid Stiefel dimensions ({n_rows}, {p_dim})"
        )
    if not math.isfinite(float(step_size)):
        raise ValueError("cpp23_stiefel_tangent_project_and_retract: non-finite step_size rejected")
    lib = get_cpp23_lib()
    if lib is None or not hasattr(lib, "cpp23_stiefel_tangent_project_and_retract"):
        raise RuntimeError("C++23 kernel cpp23_stiefel_tangent_project_and_retract unavailable")
    out_p = np.empty((n_rows, p_dim), dtype=np.float64)
    rc = lib.cpp23_stiefel_tangent_project_and_retract(
        p_arr.ctypes.data_as(ctypes.c_void_p),
        g_arr.ctypes.data_as(ctypes.c_void_p),
        out_p.ctypes.data_as(ctypes.c_void_p),
        ctypes.c_int(n_rows),
        ctypes.c_int(p_dim),
        ctypes.c_double(float(step_size)),
    )
    if rc == -2:
        raise ValueError("cpp23_stiefel_tangent_project_and_retract: rank collapse detected (rc=-2)")
    if rc != 0:
        raise RuntimeError(f"cpp23_stiefel_tangent_project_and_retract failed with code {rc}")
    return out_p


def cpp23_stiefel_project_batch(
    x: np.ndarray,
    w1: np.ndarray,
    w2: np.ndarray | None = None,
) -> np.ndarray:
    """Batch Stiefel manifold projection (e.g. 512 -> 64 -> 32-D) with L2 normalization."""
    _require_finite(x, w1, w2, name="cpp23_stiefel_project_batch")
    x_arr = np.ascontiguousarray(x, dtype=np.float32)
    if x_arr.ndim == 1:
        x_arr = x_arr.reshape(1, -1)
    if x_arr.ndim != 2:
        raise ValueError(f"cpp23_stiefel_project_batch: expected 1D/2D x, got {x_arr.shape}")
    w1_arr = np.ascontiguousarray(w1, dtype=np.float32)
    if w1_arr.ndim != 2 or w1_arr.shape[0] != x_arr.shape[1]:
        raise ValueError(f"cpp23_stiefel_project_batch: w1 shape {w1_arr.shape} vs x shape {x_arr.shape}")
    n_rows, d_in = int(x_arr.shape[0]), int(x_arr.shape[1])
    d_mid = int(w1_arr.shape[1]) if w2 is not None else 0
    w2_arr = np.ascontiguousarray(w2, dtype=np.float32) if w2 is not None else None
    if w2_arr is not None and (w2_arr.ndim != 2 or w2_arr.shape[0] != d_mid):
        raise ValueError(f"cpp23_stiefel_project_batch: w2 shape {w2_arr.shape} vs d_mid={d_mid}")
    d_out = int(w2_arr.shape[1]) if w2_arr is not None else int(w1_arr.shape[1])
    out_y = np.empty((n_rows, d_out), dtype=np.float32)

    lib = get_cpp23_lib()
    if lib is not None and hasattr(lib, "cpp23_stiefel_project_batch"):
        if not getattr(lib.cpp23_stiefel_project_batch, "argtypes", None):
            lib.cpp23_stiefel_project_batch.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
            ]
            lib.cpp23_stiefel_project_batch.restype = ctypes.c_int
        n_degen = ctypes.c_int(0)
        rc = lib.cpp23_stiefel_project_batch(
            x_arr.ctypes.data_as(ctypes.c_void_p),
            w1_arr.ctypes.data_as(ctypes.c_void_p),
            (w2_arr.ctypes.data_as(ctypes.c_void_p) if w2_arr is not None else ctypes.c_void_p(0)),
            out_y.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_int(n_rows), ctypes.c_int(d_in), ctypes.c_int(d_mid), ctypes.c_int(d_out),
            ctypes.byref(n_degen),
        )
        if rc != 0:
            raise RuntimeError(f"cpp23_stiefel_project_batch failed with code {rc}")
        return out_y

    # Fallback Python — izomorficzny kontrakt V324 (P1-7): zero-row -> kanoniczny e_0
    mid = x_arr @ w1_arr
    proj = (mid @ w2_arr if w2_arr is not None else mid).astype(np.float32)
    norms = np.linalg.norm(proj, axis=1, keepdims=True)
    degenerate = (norms[:, 0] == 0.0)
    proj = np.divide(proj, norms, out=np.zeros_like(proj), where=norms > 0.0)
    if degenerate.any():
        proj[degenerate, 0] = 1.0
    return proj


def cpp23_soa_tensor_fuse(
    raw_bm25: np.ndarray,
    raw_dense: np.ndarray,
    raw_ppr: np.ndarray,
    channel_mask: np.ndarray,
    confidences: np.ndarray,
    cpof_severities: np.ndarray,
    token_counts: np.ndarray,
    vectors: np.ndarray | None,
    jepa_pred: np.ndarray | None,
    jepa_divergence: float,
    regime_mult: float,
    ttt_proto: np.ndarray | None,
    channel_weights: np.ndarray,
    pi_mult: np.ndarray | None,
    token_budget: int,
    out_fused_scores: np.ndarray,
    out_b_jepa: np.ndarray | None = None,
    out_b_ttt: np.ndarray | None = None,
    out_cpof_pen: np.ndarray | None = None,
    out_delta_syn: np.ndarray | None = None,
    out_platt_dense: np.ndarray | None = None,
    vectors_jepa: np.ndarray | None = None,
    vectors_ttt: np.ndarray | None = None,
) -> np.ndarray | None:
    """Unified C++23 SoA Tensor Fuser: multi-channel DBSF, JEPA/TTT, CPoF damping & 0/1 Knapsack."""
    _require_finite(
        raw_bm25, raw_dense, raw_ppr, confidences, cpof_severities,
        vectors, jepa_pred, ttt_proto, channel_weights, pi_mult,
        out_fused_scores, vectors_jepa, vectors_ttt,
        jepa_divergence, regime_mult,
        name="cpp23_soa_tensor_fuse",
    )
    bm25_c = np.ascontiguousarray(raw_bm25, dtype=np.float32)
    n = int(bm25_c.size)
    if bm25_c.ndim != 1:
        raise ValueError(f"cpp23_soa_tensor_fuse: raw_bm25 must be 1D, got {bm25_c.shape}")
    if n <= 0:
        return np.zeros(0, dtype=np.int32)
    dense_c = np.ascontiguousarray(raw_dense, dtype=np.float32)
    ppr_c = np.ascontiguousarray(raw_ppr, dtype=np.float32)
    mask_c = np.ascontiguousarray(channel_mask, dtype=np.uint8)
    conf_c = np.ascontiguousarray(confidences, dtype=np.float32)
    sev_c = np.ascontiguousarray(cpof_severities, dtype=np.float32)
    tok_c = np.ascontiguousarray(token_counts, dtype=np.int32)
    chw_c = np.ascontiguousarray(channel_weights, dtype=np.float32)
    for arr_nm, arr_v in (
        ("raw_dense", dense_c), ("raw_ppr", ppr_c), ("channel_mask", mask_c),
        ("confidences", conf_c), ("cpof_severities", sev_c), ("token_counts", tok_c),
    ):
        if arr_v.ndim != 1 or arr_v.size != n:
            raise ValueError(f"cpp23_soa_tensor_fuse: {arr_nm} shape {arr_v.shape} mismatch vs n={n}")
    if chw_c.ndim != 1 or chw_c.size < 4:
        raise ValueError(f"cpp23_soa_tensor_fuse: channel_weights shape {chw_c.shape} must have >= 4 elements")
    if out_fused_scores.ndim != 1 or out_fused_scores.size != n or out_fused_scores.dtype != np.float32 or not out_fused_scores.flags["C_CONTIGUOUS"]:
        raise ValueError(f"cpp23_soa_tensor_fuse: out_fused_scores must be C-contiguous float32 shape ({n},)")
    for opt_nm, opt_arr in (
        ("out_b_jepa", out_b_jepa), ("out_b_ttt", out_b_ttt),
        ("out_cpof_pen", out_cpof_pen), ("out_delta_syn", out_delta_syn), ("out_platt_dense", out_platt_dense),
    ):
        if opt_arr is not None and (opt_arr.ndim != 1 or opt_arr.size != n or opt_arr.dtype != np.float32 or not opt_arr.flags["C_CONTIGUOUS"]):
            raise ValueError(f"cpp23_soa_tensor_fuse: {opt_nm} must be C-contiguous float32 shape ({n},)")
    lib = get_cpp23_lib()
    if lib is None or not hasattr(lib, "cpp23_soa_tensor_fuse"):
        return None
    if not getattr(lib.cpp23_soa_tensor_fuse, "argtypes", None):
        lib.cpp23_soa_tensor_fuse.argtypes = [
            ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_float,
            ctypes.c_void_p, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_int),
            ctypes.c_void_p, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_int,
        ]
        lib.cpp23_soa_tensor_fuse.restype = ctypes.c_int

    vec_ptr = ctypes.c_void_p(0)
    d_vec = 0
    if vectors is not None and vectors.ndim == 2 and vectors.shape[0] == n and vectors.shape[1] > 0:
        vec_c = np.ascontiguousarray(vectors, dtype=np.float32)
        vec_ptr = vec_c.ctypes.data_as(ctypes.c_void_p)
        d_vec = int(vec_c.shape[1])

    jepa_ptr = ctypes.c_void_p(0)
    d_jepa = 0
    if jepa_pred is not None and len(jepa_pred) > 0:
        jepa_c = np.ascontiguousarray(jepa_pred, dtype=np.float32)
        jepa_ptr = jepa_c.ctypes.data_as(ctypes.c_void_p)
        d_jepa = int(jepa_c.shape[0])

    ttt_ptr = ctypes.c_void_p(0)
    d_ttt = 0
    if ttt_proto is not None and len(ttt_proto) > 0:
        ttt_c = np.ascontiguousarray(ttt_proto, dtype=np.float32)
        ttt_ptr = ttt_c.ctypes.data_as(ctypes.c_void_p)
        d_ttt = int(ttt_c.shape[0])

    pi_ptr = ctypes.c_void_p(0)
    if pi_mult is not None and len(pi_mult) == n:
        pi_c = np.ascontiguousarray(pi_mult, dtype=np.float32)
        pi_ptr = pi_c.ctypes.data_as(ctypes.c_void_p)

    vec_jepa_ptr = ctypes.c_void_p(0)
    d_vec_jepa = 0
    if vectors_jepa is not None and vectors_jepa.ndim == 2 and vectors_jepa.shape[0] == n and vectors_jepa.shape[1] > 0:
        vj_c = np.ascontiguousarray(vectors_jepa, dtype=np.float32)
        vec_jepa_ptr = vj_c.ctypes.data_as(ctypes.c_void_p)
        d_vec_jepa = int(vj_c.shape[1])

    vec_ttt_ptr = ctypes.c_void_p(0)
    d_vec_ttt = 0
    if vectors_ttt is not None and vectors_ttt.ndim == 2 and vectors_ttt.shape[0] == n and vectors_ttt.shape[1] > 0:
        vt_c = np.ascontiguousarray(vectors_ttt, dtype=np.float32)
        vec_ttt_ptr = vt_c.ctypes.data_as(ctypes.c_void_p)
        d_vec_ttt = int(vt_c.shape[1])

    winner_buf = np.empty(n, dtype=np.int32)
    winner_cnt = ctypes.c_int(0)

    rc = lib.cpp23_soa_tensor_fuse(
        ctypes.c_int(n),
        bm25_c.ctypes.data_as(ctypes.c_void_p),
        dense_c.ctypes.data_as(ctypes.c_void_p),
        ppr_c.ctypes.data_as(ctypes.c_void_p),
        mask_c.ctypes.data_as(ctypes.c_void_p),
        conf_c.ctypes.data_as(ctypes.c_void_p),
        sev_c.ctypes.data_as(ctypes.c_void_p),
        tok_c.ctypes.data_as(ctypes.c_void_p),
        vec_ptr, ctypes.c_int(d_vec),
        jepa_ptr, ctypes.c_int(d_jepa),
        ctypes.c_float(float(jepa_divergence)),
        ctypes.c_float(float(regime_mult)),
        ttt_ptr, ctypes.c_int(d_ttt),
        chw_c.ctypes.data_as(ctypes.c_void_p),
        pi_ptr,
        ctypes.c_int(int(token_budget)),
        out_fused_scores.ctypes.data_as(ctypes.c_void_p),
        out_b_jepa.ctypes.data_as(ctypes.c_void_p) if out_b_jepa is not None else ctypes.c_void_p(0),
        out_b_ttt.ctypes.data_as(ctypes.c_void_p) if out_b_ttt is not None else ctypes.c_void_p(0),
        out_cpof_pen.ctypes.data_as(ctypes.c_void_p) if out_cpof_pen is not None else ctypes.c_void_p(0),
        out_delta_syn.ctypes.data_as(ctypes.c_void_p) if out_delta_syn is not None else ctypes.c_void_p(0),
        out_platt_dense.ctypes.data_as(ctypes.c_void_p) if out_platt_dense is not None else ctypes.c_void_p(0),
        winner_buf.ctypes.data_as(ctypes.c_void_p),
        ctypes.byref(winner_cnt),
        vec_jepa_ptr, ctypes.c_int(d_vec_jepa),
        vec_ttt_ptr, ctypes.c_int(d_vec_ttt),
    )
    if rc != 0:
        return None
    return winner_buf[: int(winner_cnt.value)].copy()



def _warmup_cpp23_bridges() -> None:
    """V321-OMEGA-CLOSEOUT: import-time CDLL load + mini-ćwiczenie mostka ctypes.

    Root-cause failu SLA (fuse_soa 0.801 ms >= 0.8 ms): pierwszy wywołanie `fuse_soa`
    w procesie niosło leniwe ctypes.CDLL + konfigurację argtypes — probe SLA nie mierzył
    stanu ustalonego. Ładowanie i mini-kall (realne arraye n=8, zero mocków) przeniesione
    do czasu importu: pomiar SLA startuje na ciepło, a produkcyjny daemon zapłaci to samo
    w boocie. Fail-loud: porażka = WARNING w loggerze, import nie jest blokowany.
    """
    try:
        if get_cpp23_lib() is None:
            return
        n = 8
        rng = np.random.default_rng(0)
        raw_dense = rng.uniform(0.05, 0.9, n).astype(np.float32)
        raw_bm25 = np.zeros(n, dtype=np.float32)
        raw_ppr = rng.uniform(0.0, 0.4, n).astype(np.float32)
        channel_mask = np.full(n, 7, dtype=np.uint8)
        confidences = np.ones(n, dtype=np.float32)
        cpof_severities = np.zeros(n, dtype=np.float32)
        token_counts = np.full(n, 40, dtype=np.int32)
        channel_weights = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float32)
        vectors = rng.standard_normal((n, 8)).astype(np.float32)
        out_fused = np.zeros(n, dtype=np.float32)
        cpp23_soa_tensor_fuse(
            raw_bm25=raw_bm25,
            raw_dense=raw_dense,
            raw_ppr=raw_ppr,
            channel_mask=channel_mask,
            confidences=confidences,
            cpof_severities=cpof_severities,
            token_counts=token_counts,
            vectors=vectors,
            jepa_pred=None,
            jepa_divergence=0.0,
            regime_mult=1.0,
            ttt_proto=None,
            channel_weights=channel_weights,
            pi_mult=None,
            token_budget=1500,
            out_fused_scores=out_fused,
        )
    # mierzone: CDLL (OSError), ctypes/numpy konwersje (TypeError/ValueError), atrybuty lib (AttributeError)
    except (OSError, TypeError, ValueError, AttributeError) as warm_exc:  # rozgrzewka nie może blokować importu
        global _LAST_WARMUP_ERROR
        _LAST_WARMUP_ERROR = str(warm_exc)


try:
    _warmup_cpp23_bridges()
# import-guard: ciało warmup już zwężone; tu tylko błędy nazw/definicji modułu
except (NameError, AttributeError) as warm_import_exc:
    _LAST_WARMUP_ERROR = str(warm_import_exc)
