"""Ring 1 (math): Spherical Manifolds, Riemannian Ops, Stiefel Projection & Fallback Encoder."""
from __future__ import annotations

import functools
import math
import threading
import zlib
from collections.abc import Sequence
from typing import Any

import msgspec
import numpy as np

from atlas_memory.math.cpp23.bridge import cpp23_stiefel_tangent_project_and_retract, is_cpp23_available
from atlas_memory.spec.protocols import get_checkpoint_store

_LOCK = threading.RLock()
_LAST_STIEFEL_ERROR: str = ""

"""V324 (P1-7): pojedynczy kontrakt normalizacji sferycznej S^(d-1).

Zastępuje rozproszone `arr / (norm + 1e-12)`: wektor zerowy (norma <= tol)
NIGDY nie jest zapisywany jako punkt na sferze — helper zwraca
(zero_wektor, degenerate=True) albo, przy strict=True, rzuca ValueError.
NaN/Inf na wejściu odrzucane zawsze (fail-fast V324).
"""



SPHERE_NORM_TOL: float = 1e-12


def spherical_normalize(vec, *, strict: bool = False,
                        tol: float = SPHERE_NORM_TOL) -> tuple[np.ndarray, bool]:
    """Zwraca (jednostkowy wektor, degenerate). Norma 0 -> (zeros, True) | ValueError."""
    arr = np.asarray(vec)
    if not np.all(np.isfinite(arr)):
        raise ValueError("spherical_normalize: corrupted input (NaN/Inf) rejected (fail-fast V324)")
    norm = float(np.linalg.norm(arr))
    if not (norm > tol):
        if strict:
            raise ValueError(
                "spherical_normalize: zero vector has no direction on S^(d-1) (fail-fast V324)")
        return np.zeros_like(arr), True
    unit = arr / norm
    return unit, False


def _unit_rows(arr: np.ndarray, *, name: str) -> np.ndarray:
    """Normalizuje wektory wzdłuż ostatniej osi w float64; NaN/Inf/zero -> ValueError."""
    x = np.asarray(arr, dtype=np.float64)
    if not np.all(np.isfinite(x)):
        raise ValueError(f"{name}: corrupted input (NaN/Inf) rejected (fail-fast)")
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    if np.any(norms <= SPHERE_NORM_TOL):
        raise ValueError(f"{name}: zero vector has no direction on S^(d-1)")
    return x / norms


def project_tangent_sphere(s, v) -> np.ndarray:
    """Projects ambient vector(s) v onto tangent space T_s S^(d-1): v - <v, s_hat> s_hat."""
    s_arr = np.asarray(s, dtype=np.float64)
    v_arr = np.asarray(v, dtype=np.float64)
    if s_arr.shape != v_arr.shape:
        raise ValueError(f"project_tangent_sphere: shape mismatch {s_arr.shape} vs {v_arr.shape}")
    if not np.all(np.isfinite(v_arr)):
        raise ValueError("project_tangent_sphere: corrupted input v (NaN/Inf) rejected")
    s_unit = _unit_rows(s_arr, name="project_tangent_sphere")
    dot = np.sum(v_arr * s_unit, axis=-1, keepdims=True)
    return v_arr - dot * s_unit


def geodesic_distance(u, v) -> float | np.ndarray:
    """Stabilna odległość geodezyjna d_S(u, v) = 2 * arcsin(min(1, 0.5 * ||u_hat - v_hat||_2)) in [0, pi]."""
    u_arr = np.asarray(u, dtype=np.float64)
    v_arr = np.asarray(v, dtype=np.float64)
    if u_arr.shape != v_arr.shape:
        raise ValueError(f"geodesic_distance: shape mismatch {u_arr.shape} vs {v_arr.shape}")
    u_unit = _unit_rows(u_arr, name="geodesic_distance")
    v_unit = _unit_rows(v_arr, name="geodesic_distance")
    chord = np.linalg.norm(u_unit - v_unit, axis=-1)
    anti_chord = np.linalg.norm(u_unit + v_unit, axis=-1)
    dist = 2.0 * np.arctan2(chord, anti_chord)
    return float(dist) if u_arr.ndim == 1 else dist


def riemannian_exp_map(s, v, step_scale: float = 1.0, *, clamp_half_pi: bool = False) -> np.ndarray:
    """Exact exponential map exp_s(t * v_T) on S^(d-1) with Taylor sinc branch and analytical unit norm.

    Preserves ||exp_s||_2 == 1 and exact inverse log_s(exp_s(v_T)) == v_T (<1e-10) for ||v_T|| < pi.
    When clamp_half_pi=True, bounds geodesic angle via (pi/2)*tanh(r/(pi/2)) for residual JEPA steps.
    """
    s_arr = np.asarray(s, dtype=np.float64)
    v_arr = np.asarray(v, dtype=np.float64)
    if s_arr.shape != v_arr.shape:
        raise ValueError(f"riemannian_exp_map: shape mismatch {s_arr.shape} vs {v_arr.shape}")
    if not (np.all(np.isfinite(s_arr)) and np.all(np.isfinite(v_arr))):
        raise ValueError("riemannian_exp_map: corrupted input (NaN/Inf) rejected")

    orig_shape = s_arr.shape
    s_flat = s_arr.reshape(-1, s_arr.shape[-1])
    v_flat = v_arr.reshape(-1, v_arr.shape[-1])
    sn = np.linalg.norm(s_flat, axis=-1, keepdims=True)
    vn = np.linalg.norm(v_flat, axis=-1, keepdims=True)

    s_deg = sn <= SPHERE_NORM_TOL
    sn_safe = np.where(s_deg, 1.0, sn)
    s_u = np.where(s_deg, 0.0, s_flat / sn_safe)
    v_deg = vn <= SPHERE_NORM_TOL
    vn_safe = np.where(v_deg, 1.0, vn)
    fallback_v = np.where(v_deg, 0.0, v_flat / vn_safe)

    g_r = v_flat - np.sum(v_flat * s_u, axis=-1, keepdims=True) * s_u
    g_vec = float(step_scale) * g_r
    theta = np.linalg.norm(g_vec, axis=-1, keepdims=True)

    if clamp_half_pi:
        half_pi = 0.5 * math.pi
        r = half_pi * np.tanh(theta / half_pi)
        theta_safe = np.where(theta > 1e-12, theta, 1.0)
        res = np.where(theta <= 1e-12, s_u, np.cos(r) * s_u + np.sin(r) * (g_vec / theta_safe))
    else:
        theta_safe = np.where(theta >= 1e-6, theta, 1.0)
        sinc = np.where(theta < 1e-6, 1.0 - (theta * theta) / 6.0, np.sin(theta_safe) / theta_safe)
        cos_t = np.where(theta < 1e-7, 1.0 - 0.5 * theta * theta, np.cos(theta))
        res = cos_t * s_u + sinc * g_vec

    rn = np.linalg.norm(res, axis=-1, keepdims=True)
    rn_safe = np.where(rn > SPHERE_NORM_TOL, rn, 1.0)
    res_normed = np.where(rn > SPHERE_NORM_TOL, res / rn_safe, s_u)
    out = np.where(s_deg, fallback_v, res_normed)
    return out.reshape(orig_shape)


def riemannian_log_map(s, s_prime) -> np.ndarray:
    """Exact logarithmic map log_s(s') on S^(d-1): inverse of riemannian_exp_map for d(s,s') < pi."""
    s_arr = np.asarray(s, dtype=np.float64)
    sp_arr = np.asarray(s_prime, dtype=np.float64)
    if s_arr.shape != sp_arr.shape:
        raise ValueError(f"riemannian_log_map: shape mismatch {s_arr.shape} vs {sp_arr.shape}")
    s_u = _unit_rows(s_arr, name="riemannian_log_map")
    sp_u = _unit_rows(sp_arr, name="riemannian_log_map")
    orig_shape = s_arr.shape
    a = s_u.reshape(-1, s_arr.shape[-1])
    b = sp_u.reshape(-1, sp_arr.shape[-1])

    dot = np.sum(a * b, axis=-1, keepdims=True)
    tan = b - dot * a
    tan_norm = np.linalg.norm(tan, axis=-1, keepdims=True)
    theta = 2.0 * np.arctan2(
        np.linalg.norm(a - b, axis=-1, keepdims=True),
        np.linalg.norm(a + b, axis=-1, keepdims=True),
    )

    out_small = (1.0 + (theta * theta) / 6.0) * tan
    tn_safe = np.where(tan_norm > SPHERE_NORM_TOL, tan_norm, 1.0)
    out_gen = (theta / tn_safe) * tan

    min_idx = np.argmin(np.abs(a), axis=-1)
    basis = np.zeros_like(a)
    basis[np.arange(a.shape[0]), min_idx] = 1.0
    orth = basis - np.sum(basis * a, axis=-1, keepdims=True) * a
    on = np.linalg.norm(orth, axis=-1, keepdims=True)
    on_safe = np.where(on > SPHERE_NORM_TOL, on, 1.0)
    out_anti = np.where(on > SPHERE_NORM_TOL, math.pi * (orth / on_safe), 0.0)
    out_deg = np.where(theta > 0.5 * math.pi, out_anti, 0.0)

    out = np.where(theta < 1e-6, out_small, np.where(tan_norm <= SPHERE_NORM_TOL, out_deg, out_gen))
    return out.reshape(orig_shape)


def parallel_transport(s, s_prime, v) -> np.ndarray:
    """Exact Levi-Civita parallel transport Gamma_{s -> s'}(v) along minimal geodesic on S^(d-1)."""
    s_arr = np.asarray(s, dtype=np.float64)
    sp_arr = np.asarray(s_prime, dtype=np.float64)
    v_arr = np.asarray(v, dtype=np.float64)
    if s_arr.shape != sp_arr.shape or s_arr.shape != v_arr.shape:
        raise ValueError("parallel_transport: shape mismatch across s, s_prime, v")
    s_u = _unit_rows(s_arr, name="parallel_transport")
    sp_u = _unit_rows(sp_arr, name="parallel_transport")
    v_t = project_tangent_sphere(s_u, v_arr)
    orig_shape = s_arr.shape
    a = s_u.reshape(-1, s_arr.shape[-1])
    b = sp_u.reshape(-1, sp_arr.shape[-1])
    vt = v_t.reshape(-1, v_arr.shape[-1])

    theta = 2.0 * np.arctan2(
        np.linalg.norm(a - b, axis=-1, keepdims=True),
        np.linalg.norm(a + b, axis=-1, keepdims=True),
    )
    tr_small = vt - np.sum(b * vt, axis=-1, keepdims=True) * a
    out_small = tr_small - np.sum(tr_small * b, axis=-1, keepdims=True) * b

    log_ab = riemannian_log_map(a, b)
    log_ba = riemannian_log_map(b, a)
    denom = np.maximum(theta * theta, 1e-24)
    tr_gen = vt - (np.sum(log_ab * vt, axis=-1, keepdims=True) / denom) * (log_ab + log_ba)
    out_gen = tr_gen - np.sum(tr_gen * b, axis=-1, keepdims=True) * b

    out = np.where(theta < 1e-8, out_small, out_gen)
    return out.reshape(orig_shape)


def project_tangent_stiefel(p: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Riemannian tangent projection onto T_P St(n, k): G - P sym(P^T G)."""
    p_arr = np.asarray(p, dtype=np.float64)
    g_arr = np.asarray(g, dtype=np.float64)
    if p_arr.shape != g_arr.shape or p_arr.ndim != 2:
        raise ValueError(f"project_tangent_stiefel: expected matching 2D matrices, got {p_arr.shape} vs {g_arr.shape}")
    if not (np.all(np.isfinite(p_arr)) and np.all(np.isfinite(g_arr))):
        raise ValueError("project_tangent_stiefel: corrupted input (NaN/Inf) rejected")
    ptg = p_arr.T @ g_arr
    sym_ptg = 0.5 * (ptg + ptg.T)
    return np.ascontiguousarray(g_arr - p_arr @ sym_ptg, dtype=np.float64)


def stiefel_retract(p_cand: np.ndarray, *, min_diag_tol: float = 1e-10) -> np.ndarray:
    """QR retraction onto St(n, k) with diagonal sign canonicalization and rank-collapse guard."""
    arr = np.asarray(p_cand, dtype=np.float64)
    if arr.ndim != 2 or not np.all(np.isfinite(arr)):
        raise ValueError("stiefel_retract: expected finite 2D matrix")
    q_mat, r_mat = np.linalg.qr(arr)
    d = np.diag(r_mat)
    if d.size == 0 or bool(np.any(np.abs(d) < float(min_diag_tol))):
        raise ValueError(
            f"stiefel_retract: rank collapse detected (min |R_ii|={float(np.min(np.abs(d))) if d.size else 0.0:.3e})"
        )
    ph = np.where(d >= 0.0, 1.0, -1.0)
    return np.ascontiguousarray(q_mat * ph[np.newaxis, :], dtype=np.float64)


def riemannian_geodesic_interpolate(s_from, s_to, rate: float) -> np.ndarray:
    """Przepływ geodezyjny (SLERP) na S^(d-1): exp_{s_from}(rate * log_{s_from}(s_to))."""
    sf = np.asarray(s_from, dtype=np.float64)
    st = np.asarray(s_to, dtype=np.float64)
    if sf.shape != st.shape:
        raise ValueError(f"riemannian_geodesic_interpolate: shape mismatch {sf.shape} vs {st.shape}")
    sf_u = _unit_rows(sf, name="riemannian_geodesic_interpolate")
    st_u = _unit_rows(st, name="riemannian_geodesic_interpolate")
    orig_shape = sf.shape
    a = sf_u.reshape(-1, sf.shape[-1])
    b = st_u.reshape(-1, st.shape[-1])
    t = float(max(0.0, min(1.0, rate)))

    chord = np.linalg.norm(a - b, axis=-1, keepdims=True)
    theta = 2.0 * np.arcsin(np.minimum(1.0, 0.5 * chord))
    tan_dir = b - np.sum(a * b, axis=-1, keepdims=True) * a
    tan_norm = np.linalg.norm(tan_dir, axis=-1, keepdims=True)

    tn_safe = np.where(tan_norm > 1e-12, tan_norm, 1.0)
    ang = t * theta
    res = np.cos(ang) * a + np.sin(ang) * (tan_dir / tn_safe)
    rn = np.linalg.norm(res, axis=-1, keepdims=True)
    rn_safe = np.where(rn > SPHERE_NORM_TOL, rn, 1.0)
    res_normed = np.where(rn > SPHERE_NORM_TOL, res / rn_safe, a)
    out = np.where((theta < 1e-7) | (tan_norm <= 1e-12), a, res_normed)
    return out.reshape(orig_shape)


def hopfield_effective_beta(dim: int, k_mem: int = 1, beta_0: float = math.sqrt(2.0)) -> float:
    """Skalowanie temperatury odwrotnej Modern Hopfielda: beta_eff = beta_0 * sqrt(d) * sqrt(1 + 2*ln(M)/d)."""
    d = float(max(1, int(dim)))
    m = float(max(1, int(k_mem)))
    return float(float(beta_0) * math.sqrt(d) * math.sqrt(1.0 + (2.0 * math.log(m)) / d))


def geodesic_leaky_step(alpha_res: float) -> float:
    """Exact continuous-time leaky geodesic horizon tau(alpha) = -ln(1 - alpha) on S^{d-1}."""
    a_val = float(alpha_res)
    if a_val == 0.0:
        return 0.0
    a_clamped = min(abs(a_val), 1.0 - 1e-6)
    tau = -math.log(1.0 - a_clamped)
    return float(tau if a_val >= 0.0 else -tau)


__all__ = [
    "SPHERE_NORM_TOL",
    "geodesic_angles",
    "geodesic_distance",
    "geodesic_leaky_step",
    "hopfield_effective_beta",
    "parallel_transport",
    "project_tangent_sphere",
    "project_tangent_stiefel",
    "riemannian_exp_map",
    "riemannian_geodesic_interpolate",
    "riemannian_log_map",
    "spherical_normalize",
    "stiefel_retract",
]


def geodesic_angles(U, V) -> "np.ndarray":
    """V324 (P1-8): kat geodezyjny theta = 2*atan2(||u-v||, ||u+v||) na S^(d-1).

    Stabilny numerycznie (zero NaN przy cos = 1 +- 1e-7 float32) i rozroznia
    antypodalnosc (theta -> pi) od ortogonalnosci (theta = pi/2) — wczesniejsze
    clip(cos, 0, 1) zlewalo obie do 0.0. Wektory MUSZA byc jednostkowe;
    NaN/Inf odrzucane fail-fast.
    """
    u = np.asarray(U, dtype=np.float64)
    v = np.asarray(V, dtype=np.float64)
    if u.shape != v.shape:
        raise ValueError(f"geodesic_angles: shape mismatch {u.shape} vs {v.shape}")
    if not (np.all(np.isfinite(u)) and np.all(np.isfinite(v))):
        raise ValueError("geodesic_angles: corrupted input (NaN/Inf) rejected (fail-fast V324)")
    return 2.0 * np.arctan2(np.linalg.norm(u - v, axis=-1), np.linalg.norm(u + v, axis=-1))






def _canonical_qr(in_dim: int, out_dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    if in_dim >= out_dim:
        gaussian_matrix = rng.standard_normal((in_dim, out_dim))
        q_matrix, r_matrix = np.linalg.qr(gaussian_matrix)
        d = np.diag(r_matrix)
        ph = np.where(d >= 0.0, 1.0, -1.0)
        return np.ascontiguousarray(q_matrix * ph[np.newaxis, :], dtype=np.float64)
    else:
        gaussian_matrix = rng.standard_normal((out_dim, in_dim))
        q_matrix, r_matrix = np.linalg.qr(gaussian_matrix)
        d = np.diag(r_matrix)
        ph = np.where(d >= 0.0, 1.0, -1.0)
        return np.ascontiguousarray((q_matrix * ph[np.newaxis, :]).T, dtype=np.float64)




def compute_orthogonal_basis_rotation(p_old: np.ndarray, p_new: np.ndarray) -> np.ndarray:
    """Computes polar orthogonal factor R_32 = polar(P_new^T @ P_old) in O(32) for row-vector transport z @ R_32.T."""
    overlap = np.asarray(p_new, dtype=np.float64).T @ np.asarray(p_old, dtype=np.float64)
    u, _, vt = np.linalg.svd(overlap, full_matrices=False)
    return np.ascontiguousarray(u @ vt, dtype=np.float64)


class StiefelManifoldProjector(msgspec.Struct, gc=False, kw_only=True):
    """V265/V320: Riemannian Stiefel Manifold Projector St(512, 64) -> St(64, 32)."""

    seed: int = 180
    raw_p_512_64: bytes = b""
    raw_p_64_32: bytes = b""
    raw_last_rotation_32: bytes = b""
    last_evr_gain: float = 0.0
    last_orthogonality_error: float = 0.0
    adaptation_count: int = 0

    def __post_init__(self) -> None:
        if not self.raw_p_512_64:
            self.raw_p_512_64 = _canonical_qr(512, 64, self.seed).tobytes()
        if not self.raw_p_64_32:
            self.raw_p_64_32 = _canonical_qr(64, 32, self.seed + 1).tobytes()

    @property
    def p_512_64(self) -> np.ndarray:
        with _LOCK:
            return np.frombuffer(self.raw_p_512_64, dtype=np.float64).reshape(512, 64).copy()

    @property
    def p_64_32(self) -> np.ndarray:
        with _LOCK:
            return np.frombuffer(self.raw_p_64_32, dtype=np.float64).reshape(64, 32).copy()

    @property
    def p_512_32(self) -> np.ndarray:
        with _LOCK:
            p1 = np.frombuffer(self.raw_p_512_64, dtype=np.float64).reshape(512, 64)
            p2 = np.frombuffer(self.raw_p_64_32, dtype=np.float64).reshape(64, 32)
            return np.ascontiguousarray(p1 @ p2, dtype=np.float64)

    @property
    def last_rotation_32(self) -> np.ndarray:
        with _LOCK:
            if not self.raw_last_rotation_32:
                return np.eye(32, dtype=np.float64)
            return np.frombuffer(self.raw_last_rotation_32, dtype=np.float64).reshape(32, 32).copy()

    def compute_orthogonality_error(self) -> float:
        with _LOCK:
            p1 = np.frombuffer(self.raw_p_512_64, dtype=np.float64).reshape(512, 64).copy()
            p2 = np.frombuffer(self.raw_p_64_32, dtype=np.float64).reshape(64, 32).copy()
        err_64 = float(np.linalg.norm(p1.T @ p1 - np.eye(64, dtype=np.float64)))
        err_32 = float(np.linalg.norm(p2.T @ p2 - np.eye(32, dtype=np.float64)))
        p_prod = p1 @ p2
        err_prod = float(np.linalg.norm(p_prod.T @ p_prod - np.eye(32, dtype=np.float64)))
        return max(err_64, err_32, err_prod)

    def adapt_manifold(
        self,
        vectors_512: np.ndarray | Sequence[Sequence[float]],
        lr: float = 0.02,
        steps: int = 15,
        latent_buffer: Any | None = None,
    ) -> dict[str, float]:
        """Riemannian gradient descent on St(512, 64) x St(64, 32) tangent bundle with orthogonal state rotation."""
        x_mat = np.ascontiguousarray(np.asarray(vectors_512, dtype=np.float64))
        if x_mat.ndim == 1:
            x_mat = x_mat.reshape(1, -1)
        if x_mat.shape[1] != 512 or x_mat.shape[0] < 2:
            return {
                "evr_before": 0.0,
                "evr_after": 0.0,
                "evr_gain": 0.0,
                "orthogonality_error": self.compute_orthogonality_error(),
                "rotation_frobenius_delta": 0.0,
                "rotated_states": 0.0,
            }

        n_samples = float(x_mat.shape[0])
        total_var = float(np.linalg.norm(x_mat) ** 2)
        if total_var < 1e-12:
            return {
                "evr_before": 0.0,
                "evr_after": 0.0,
                "evr_gain": 0.0,
                "orthogonality_error": self.compute_orthogonality_error(),
                "rotation_frobenius_delta": 0.0,
                "rotated_states": 0.0,
            }

        with _LOCK:
            p1 = np.frombuffer(self.raw_p_512_64, dtype=np.float64).reshape(512, 64).copy()
            p2 = np.frombuffer(self.raw_p_64_32, dtype=np.float64).reshape(64, 32).copy()

        p_init = p1 @ p2
        evr_before = float(np.linalg.norm(x_mat @ p_init) ** 2 / total_var)
        use_native = is_cpp23_available()

        # Riemannian descent on St(512, 64)
        for _ in range(max(1, steps)):
            g1 = -(1.0 / n_samples) * (x_mat.T @ (x_mat @ p1))
            if use_native:
                p1 = cpp23_stiefel_tangent_project_and_retract(p1, g1, float(lr))
            else:
                p1 = stiefel_retract(p1 - lr * project_tangent_stiefel(p1, g1))

        # Transform data to 64-D for St(64, 32)
        x_64 = x_mat @ p1
        for _ in range(max(1, steps)):
            g2 = -(1.0 / n_samples) * (x_64.T @ (x_64 @ p2))
            if use_native:
                p2 = cpp23_stiefel_tangent_project_and_retract(p2, g2, float(lr))
            else:
                p2 = stiefel_retract(p2 - lr * project_tangent_stiefel(p2, g2))

        p_adapted = p1 @ p2
        evr_after = float(np.linalg.norm(x_mat @ p_adapted) ** 2 / total_var)
        evr_gain = float(evr_after - evr_before)

        r_32 = compute_orthogonal_basis_rotation(p_init, p_adapted)
        rot_delta = float(np.linalg.norm(r_32 - np.eye(32, dtype=np.float64)))
        with _LOCK:
            self.raw_p_512_64 = p1.tobytes()
            self.raw_p_64_32 = p2.tobytes()
            self.raw_last_rotation_32 = r_32.tobytes()
            ortho_err = self.compute_orthogonality_error()
            self.last_evr_gain = evr_gain
            self.last_orthogonality_error = ortho_err
            self.adaptation_count += 1
            adapt_cnt = float(self.adaptation_count)

        rotated_count = 0
        if latent_buffer is not None and hasattr(latent_buffer, "rotate_basis"):
            rotated_count = int(latent_buffer.rotate_basis(r_32))

        return {
            "evr_before": evr_before,
            "evr_after": evr_after,
            "evr_gain": evr_gain,
            "orthogonality_error": ortho_err,
            "rotation_frobenius_delta": rot_delta,
            "rotated_states": float(rotated_count),
            "adaptation_count": adapt_cnt,
        }

    def project(self, vector: np.ndarray | Sequence[float], target_dim: int = 32) -> np.ndarray:
        arr = np.ascontiguousarray(np.asarray(vector, dtype=np.float64))
        if arr.ndim == 1:
            cur_dim = arr.shape[0]
            if cur_dim == target_dim:
                norm = float(np.linalg.norm(arr))
                return arr / norm if norm > 1e-12 else arr
            if cur_dim == 512 and target_dim == 64:
                p_mat = self.p_512_64
            elif cur_dim == 64 and target_dim == 32:
                p_mat = self.p_64_32
            elif cur_dim == 512 and target_dim == 32:
                p_mat = self.p_512_32
            else:
                p_mat = get_orthonormal_projection_matrix(cur_dim, target_dim, seed=self.seed)
            proj = arr @ p_mat
            norm = float(np.linalg.norm(proj))
            return proj / norm if norm > 1e-12 else proj
        elif arr.ndim == 2:
            cur_dim = arr.shape[1]
            if cur_dim == target_dim:
                norms = np.linalg.norm(arr, axis=1, keepdims=True)
                norms[norms < 1e-12] = 1.0
                return arr / norms
            if cur_dim == 512 and target_dim == 64:
                p_mat = self.p_512_64
            elif cur_dim == 64 and target_dim == 32:
                p_mat = self.p_64_32
            elif cur_dim == 512 and target_dim == 32:
                p_mat = self.p_512_32
            else:
                p_mat = get_orthonormal_projection_matrix(cur_dim, target_dim, seed=self.seed)
            proj = arr @ p_mat
            norms = np.linalg.norm(proj, axis=1, keepdims=True)
            norms[norms < 1e-12] = 1.0
            return proj / norms
        else:
            raise ValueError(f"Expected 1D or 2D array, got {arr.ndim}D")

    def save(self, path: Any = None) -> bool:
        global _LAST_STIEFEL_ERROR
        store = get_checkpoint_store()
        try:
            payload = store.compress_bytes(msgspec.msgpack.encode(self))
            target = path if path is not None else "stiefel_projector.zst"
            return bool(store.write_atomic_bytes(target, "stiefel_projector.zst", payload))
        # mierzone: msgspec encode (EncodeError), zstd + zapis pliku (OSError), ścieżka typy (TypeError, ValueError)
        except (OSError, TypeError, ValueError, msgspec.EncodeError) as exc:
            _LAST_STIEFEL_ERROR = str(exc)
            return False

    @classmethod
    def load(cls, path: Any = None) -> "StiefelManifoldProjector":
        global _LAST_STIEFEL_ERROR
        store = get_checkpoint_store()
        target = path if path is not None else "stiefel_projector.zst"
        raw = store.read_bytes(target, "stiefel_projector.zst")
        if raw:
            try:
                decompressed = store.decompress_bytes(raw)
                return msgspec.msgpack.decode(decompressed, type=cls)
            # mierzone: zstd decompress (OSError), msgspec decode (DecodeError⊂ValueError, TypeError), ścieżka typy
            except (OSError, TypeError, ValueError) as exc:
                _LAST_STIEFEL_ERROR = str(exc)
        return cls()


_GLOBAL_STIEFEL_PROJECTOR: StiefelManifoldProjector | None = None


def get_stiefel_projector() -> StiefelManifoldProjector:
    global _GLOBAL_STIEFEL_PROJECTOR
    if _GLOBAL_STIEFEL_PROJECTOR is None:
        with _LOCK:
            if _GLOBAL_STIEFEL_PROJECTOR is None:
                _GLOBAL_STIEFEL_PROJECTOR = StiefelManifoldProjector.load()
    return _GLOBAL_STIEFEL_PROJECTOR


@functools.lru_cache(maxsize=16)
def _fallback_qr_matrix(in_dim: int, out_dim: int, seed: int) -> np.ndarray:
    return _canonical_qr(in_dim, out_dim, seed)


def get_orthonormal_projection_matrix(
    in_dim: int = 512,
    out_dim: int = 32,
    seed: int = 180,
) -> np.ndarray:
    """Generuje lub pobiera macierz projekcji ortonormalnej ze StiefelManifoldProjector."""
    if in_dim == out_dim:
        return np.eye(in_dim, dtype=np.float64)
    projector = get_stiefel_projector()
    if in_dim == 512 and out_dim == 64:
        return projector.p_512_64
    elif in_dim == 64 and out_dim == 32:
        return projector.p_64_32
    elif in_dim == 512 and out_dim == 32:
        return projector.p_512_32
    return _fallback_qr_matrix(in_dim, out_dim, seed)


def project_vector_orthonormal(
    vector: np.ndarray | Sequence[float],
    target_dim: int = 32,
    seed: int = 180,
) -> np.ndarray:
    """Rzutuje wektor do target_dim z użyciem projekcji rozmaitości Stiefela i normalizacji L2 (float32)."""
    projector = get_stiefel_projector()
    return np.ascontiguousarray(projector.project(vector, target_dim=target_dim), dtype=np.float32)


def adapt_stiefel_windowed(
    vector_store: object | None,
    target_dir: Any = None,
    lr: float = 0.025,
    max_vectors: int = 256,
    latent_buffer: Any | None = None,
) -> int:
    """Adapts the global Stiefel projector on at most the most recent `max_vectors` 512-D embeddings and rotates 32-D latent state coherently."""
    if vector_store is None:
        return 0
    active_vectors = None
    if hasattr(vector_store, "get_all_vectors_sync"):
        active_vectors = vector_store.get_all_vectors_sync()
    elif hasattr(vector_store, "_vectors_ram"):
        active_vectors = [
            v for v in vector_store._vectors_ram.values()
            if v is not None and getattr(v, "size", 0) > 0
        ]
    if not active_vectors:
        return 0
    window = list(active_vectors)[-max(2, int(max_vectors)):]
    mats = [v for v in window if getattr(v, "shape", None) == (512,)]
    if len(mats) < 2:
        return 0
    v_mat = np.asarray(mats, dtype=np.float64)
    projector = get_stiefel_projector()
    projector.adapt_manifold(v_mat, lr=lr, latent_buffer=latent_buffer)
    projector.save(target_dir if target_dir is not None else None)
    return int(len(v_mat))

class DeterministicFallbackEncoder:
    """Deterministic CRC32 hash projection encoder (512D unit sphere, pure Ring 1 numpy/zlib)."""

    def __init__(self, dimension: int = 512, **kwargs: Any) -> None:
        self.dimension = int(dimension)

    def encode(self, text: Any) -> np.ndarray:
        if not isinstance(text, str):
            return np.zeros(self.dimension, dtype=np.float32)
        v = np.zeros(self.dimension, dtype=np.float32)
        words = text.lower().strip().split()
        if words:
            for w in words:
                h = zlib.crc32(w.encode("utf-8"))
                v[h % self.dimension] += 1.0 if (h >> 16) & 1 else -1.0
            norm = float(np.linalg.norm(v))
            if norm > 0.0:
                return np.ascontiguousarray(v / (norm + 1e-9), dtype=np.float32)
        raw = text.strip().encode("utf-8")
        if raw:
            for i, b in enumerate(raw[: self.dimension]):
                v[i % self.dimension] += (1.0 if b % 2 == 0 else -1.0) * (float(b) / 255.0)
            norm = float(np.linalg.norm(v))
            return np.ascontiguousarray(v / (norm + 1e-9), dtype=np.float32)
        return np.zeros(self.dimension, dtype=np.float32)

    def encode_batch(self, texts: Sequence[str]) -> np.ndarray:
        return np.stack([self.encode(t) for t in texts], axis=0) if texts else np.zeros((0, self.dimension), dtype=np.float32)
