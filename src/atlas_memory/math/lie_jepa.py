"""Ring 1 (math): Action-Conditioned Bilinear Lie-Algebra so(d) JEPA Transitions."""
from __future__ import annotations

import math
from typing import Any, TypedDict

import numpy as np
from scipy import stats as scipy_stats

from atlas_memory.math.manifolds import spherical_normalize

DEFAULT_LIE_BASIS_K = 8
MAX_OMEGA_ELEMENT = 1.5
MAX_BASIS_NORM = 6.0


def project_skew_symmetric(mat: np.ndarray) -> np.ndarray:
    """Projects a square matrix onto so(d): 0.5 * (M - M^T)."""
    arr = np.asarray(mat, dtype=np.float64)
    return np.ascontiguousarray(0.5 * (arr - arr.T), dtype=np.float64)


def _truncate_skew_rank(mat: np.ndarray, rank: int) -> np.ndarray:
    skew = project_skew_symmetric(mat)
    if rank <= 0 or rank >= skew.shape[0]:
        return skew
    u_mat, s_vals, vt_mat = np.linalg.svd(skew, full_matrices=False)
    r_keep = min(int(rank) * 2, int(s_vals.size))
    rec = (u_mat[:, :r_keep] * s_vals[:r_keep]) @ vt_mat[:r_keep, :]
    return project_skew_symmetric(rec)


def init_lie_generator_basis(
    state_dim: int = 32,
    num_basis: int = DEFAULT_LIE_BASIS_K,
    rank: int = 0,
    seed: int = 359,
) -> tuple[np.ndarray, np.ndarray]:
    """Initializes skew-symmetric baseline Omega_0 and action basis {B_k} in so(d)."""
    d = max(2, int(state_dim))
    k_cnt = max(1, int(num_basis))
    rng = np.random.default_rng(int(seed))
    omega_0 = project_skew_symmetric(rng.standard_normal((d, d)) * 0.02)
    basis = np.zeros((k_cnt, d, d), dtype=np.float64)
    for k in range(k_cnt):
        if rank > 0:
            r_eff = max(1, min(int(rank), d // 2))
            u_f = rng.standard_normal((d, r_eff))
            v_f = rng.standard_normal((d, r_eff))
            raw_b = u_f @ v_f.T - v_f @ u_f.T
        else:
            raw_b = rng.standard_normal((d, d))
        skew_b = project_skew_symmetric(raw_b)
        n_b = float(np.linalg.norm(skew_b))
        if n_b > 1e-12:
            skew_b = skew_b * (0.15 / n_b)
        basis[k] = skew_b
    return omega_0, basis


def action_coefficients(action_vec: Any, num_basis: int = DEFAULT_LIE_BASIS_K) -> np.ndarray:
    """Maps an action vector deterministically into bounded bilinear coefficients alpha in [-1, 1]^K."""
    k_cnt = max(1, int(num_basis))
    a = np.asarray(action_vec, dtype=np.float64).ravel()
    if a.size == 0:
        return np.zeros(k_cnt, dtype=np.float64)
    n_a = float(np.linalg.norm(a))
    if not math.isfinite(n_a) or n_a <= 1e-15:
        return np.zeros(k_cnt, dtype=np.float64)
    fold = np.zeros(k_cnt, dtype=np.float64)
    for idx in range(int(a.size)):
        fold[idx % k_cnt] += a[idx] * (1.0 if (idx // k_cnt) % 2 == 0 else 0.5)
    return np.tanh(fold)


def compose_skew_generator(
    omega_0: np.ndarray,
    omega_basis: np.ndarray,
    action_vec: Any,
) -> np.ndarray:
    """Evaluates bilinear generator Omega(a_t) = Omega_0 + sum_k alpha_k(a_t) B_k in so(d)."""
    k_cnt = int(omega_basis.shape[0])
    alpha = action_coefficients(action_vec, k_cnt)
    combined = omega_0 + np.tensordot(alpha, omega_basis, axes=(0, 0))
    return project_skew_symmetric(combined)


def cayley_orthogonal_matrix(omega: np.ndarray) -> np.ndarray:
    """Computes exact orthogonal Cayley operator Q = (I - 0.5*W)^{-1} (I + 0.5*W) for W in so(d)."""
    half_w = 0.5 * project_skew_symmetric(omega)
    d = int(half_w.shape[0])
    lhs = -half_w
    lhs.flat[:: d + 1] += 1.0
    rhs = half_w.copy()
    rhs.flat[:: d + 1] += 1.0
    return np.ascontiguousarray(np.linalg.solve(lhs, rhs), dtype=np.float64)


def cayley_orthogonal_step(z: np.ndarray, omega: np.ndarray) -> np.ndarray:
    """Applies exact isometric Cayley step z' = (I - 0.5*W)^{-1} (I + 0.5*W) z on S^{d-1}."""
    z_vec = np.asarray(z, dtype=np.float64).ravel()
    z_unit, _ = spherical_normalize(z_vec, strict=True)
    d = int(z_unit.size)
    half_w = 0.5 * project_skew_symmetric(omega)
    lhs = -half_w
    lhs.flat[:: d + 1] += 1.0
    rhs = z_unit + (half_w @ z_unit)
    z_next = np.linalg.solve(lhs, rhs)
    n_next = float(np.linalg.norm(z_next))
    if not math.isfinite(n_next) or n_next <= 1e-15:
        return z_unit.copy()
    return np.ascontiguousarray(z_next / n_next, dtype=np.float64)


def _action_coefficients_batch(a_mat: np.ndarray, num_basis: int) -> np.ndarray:
    """Vectorized bilinear coefficients alpha in [-1, 1]^(N, K) for batch actions."""
    k_cnt = max(1, int(num_basis))
    arr = np.asarray(a_mat, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    n_rows, d_a = arr.shape
    if n_rows == 0 or d_a == 0:
        return np.zeros((n_rows, k_cnt), dtype=np.float64)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    zero_mask = (~np.isfinite(norms)) | (norms <= 1e-15)
    weights = np.where(((np.arange(d_a) // k_cnt) % 2) == 0, 1.0, 0.5)
    weighted = arr * weights[None, :]
    fold = np.zeros((n_rows, k_cnt), dtype=np.float64)
    for r in range(k_cnt):
        cols = weighted[:, r::k_cnt]
        if cols.shape[1] > 0:
            fold[:, r] = np.sum(cols, axis=1)
    out = np.tanh(fold)
    if np.any(zero_mask):
        out[zero_mask[:, 0]] = 0.0
    return out


def riemannian_lie_update(
    omega_0: np.ndarray,
    omega_basis: np.ndarray,
    z_t: np.ndarray,
    action_vec: Any,
    z_next: np.ndarray,
    lr: float = 0.05,
    rank: int = 0,
    update_omega0: bool = True,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Single Riemannian gradient ascent step on cosine similarity in so(d) via exact Cayley pullback."""
    u_t, deg_t = spherical_normalize(np.asarray(z_t, dtype=np.float64).ravel(), strict=True)
    u_n, deg_n = spherical_normalize(np.asarray(z_next, dtype=np.float64).ravel(), strict=True)
    if deg_t or deg_n:
        return omega_0, omega_basis, 0.0

    alpha = action_coefficients(action_vec, int(omega_basis.shape[0]))
    omega = project_skew_symmetric(omega_0 + np.tensordot(alpha, omega_basis, axes=(0, 0)))
    z_pred = cayley_orthogonal_step(u_t, omega)
    cos_sim = float(np.clip(np.dot(z_pred, u_n), -1.0, 1.0))

    if not math.isfinite(cos_sim) or float(np.linalg.norm(u_n - z_pred)) <= 1e-12:
        return omega_0, omega_basis, cos_sim

    # Exact Cayley inverse-Jacobian pullback for L(Omega) = <Q(Omega) u_t, u_n>:
    # (I - 0.5*W)^T = I + 0.5*W since W in so(d) is skew-symmetric.
    d = int(u_t.size)
    lhs_t = 0.5 * omega
    lhs_t.flat[:: d + 1] += 1.0
    g_pull = np.linalg.solve(lhs_t, u_n)
    y_mid = 0.5 * (u_t + z_pred)
    grad = project_skew_symmetric(np.outer(g_pull, y_mid))
    eff_lr = max(1e-5, min(1.0, float(lr)))
    if update_omega0:
        w0_new = project_skew_symmetric(omega_0 + (0.25 * eff_lr) * grad)
        w0_norm = float(np.linalg.norm(w0_new))
        if w0_norm > MAX_BASIS_NORM:
            w0_new *= MAX_BASIS_NORM / w0_norm
    else:
        w0_new = omega_0

    wb_new = omega_basis + (eff_lr * alpha)[:, None, None] * grad[None, :, :]
    wb_new = 0.5 * (wb_new - np.swapaxes(wb_new, 1, 2))
    if rank > 0:
        for k in range(int(wb_new.shape[0])):
            if abs(float(alpha[k])) > 1e-9:
                wb_new[k] = _truncate_skew_rank(wb_new[k], rank)
    norms = np.linalg.norm(wb_new, axis=(1, 2))
    over = norms > MAX_BASIS_NORM
    if np.any(over):
        wb_new[over] *= (MAX_BASIS_NORM / norms[over])[:, None, None]
    np.clip(wb_new, -MAX_OMEGA_ELEMENT, MAX_OMEGA_ELEMENT, out=wb_new)
    wb_new = np.ascontiguousarray(0.5 * (wb_new - np.swapaxes(wb_new, 1, 2)), dtype=np.float64)

    return w0_new, wb_new, cos_sim


class LieGeneratorFitResult(TypedDict):
    """Typed return structure for bilinear so(d) Lie generator batch fitting."""

    omega_0: np.ndarray
    omega_basis: np.ndarray
    n_pairs: int
    mean_cos_action: float
    mean_cos_auto: float
    delta_cos: float
    wilcoxon_p: float


def fit_lie_generator_batch(
    z_t_mat: np.ndarray,
    a_mat: np.ndarray,
    z_next_mat: np.ndarray,
    omega_0: np.ndarray,
    omega_basis: np.ndarray,
    epochs: int = 6,
    lr: float = 0.10,
    rank: int = 0,
) -> LieGeneratorFitResult:
    """Fits Omega_0 and {B_k} on transition batch (z_t, a_t, z_{t+1}) and compares vs autonomous baseline."""
    z_t = np.asarray(z_t_mat, dtype=np.float64)
    a_m = np.asarray(a_mat, dtype=np.float64)
    z_n = np.asarray(z_next_mat, dtype=np.float64)
    n_pairs = int(min(z_t.shape[0], a_m.shape[0], z_n.shape[0])) if (z_t.ndim == 2 and z_n.ndim == 2) else 0
    if n_pairs < 2:
        return {
            "omega_0": omega_0,
            "omega_basis": omega_basis,
            "n_pairs": n_pairs,
            "mean_cos_action": 0.0,
            "mean_cos_auto": 0.0,
            "delta_cos": 0.0,
            "wilcoxon_p": 1.0,
        }

    w0 = project_skew_symmetric(omega_0.copy())
    wb = omega_basis.copy()
    for k in range(int(wb.shape[0])):
        wb[k] = project_skew_symmetric(wb[k])

    n_epochs = max(1, int(epochs))
    for _ep in range(n_epochs):
        # First pass fits baseline autonomous drift, remaining weight on action-conditioned basis
        for i in range(n_pairs):
            w0, wb, _ = riemannian_lie_update(
                w0, wb, z_t[i], a_m[i], z_n[i], lr=float(lr), rank=rank, update_omega0=True
            )

    zt_sub = z_t[:n_pairs]
    zn_sub = z_n[:n_pairs]
    norms_t = np.linalg.norm(zt_sub, axis=1, keepdims=True)
    norms_n = np.linalg.norm(zn_sub, axis=1, keepdims=True)
    if not (
        np.all(np.isfinite(norms_t))
        and np.all(norms_t > 1e-12)
        and np.all(np.isfinite(norms_n))
        and np.all(norms_n > 1e-12)
    ):
        raise ValueError("fit_lie_generator_batch: degenerate or non-finite state vectors")
    u_t_b = zt_sub / norms_t
    u_n_b = zn_sub / norms_n

    d_dim = int(w0.shape[0])
    alphas_b = _action_coefficients_batch(a_m[:n_pairs], int(wb.shape[0]))
    omegas_b = w0[None, :, :] + np.einsum("nk,kij->nij", alphas_b, wb)
    omegas_b = 0.5 * (omegas_b - np.swapaxes(omegas_b, 1, 2))
    half_w_b = 0.5 * omegas_b
    lhs_b = np.eye(d_dim, dtype=np.float64)[None, :, :] - half_w_b
    rhs_b = u_t_b + np.einsum("nij,nj->ni", half_w_b, u_t_b)
    p_act_raw = np.linalg.solve(lhs_b, rhs_b[..., None])[..., 0]
    act_norms = np.linalg.norm(p_act_raw, axis=1, keepdims=True)
    p_act_b = np.where(
        (act_norms > 1e-15) & np.isfinite(act_norms),
        p_act_raw / np.where(act_norms > 1e-15, act_norms, 1.0),
        u_t_b,
    )
    cos_act = np.clip(np.sum(p_act_b * u_n_b, axis=1), -1.0, 1.0)

    q_auto = cayley_orthogonal_matrix(w0)
    p_auto_raw = u_t_b @ q_auto.T
    auto_norms = np.linalg.norm(p_auto_raw, axis=1, keepdims=True)
    p_auto_b = np.where(
        (auto_norms > 1e-15) & np.isfinite(auto_norms),
        p_auto_raw / np.where(auto_norms > 1e-15, auto_norms, 1.0),
        u_t_b,
    )
    cos_auto = np.clip(np.sum(p_auto_b * u_n_b, axis=1), -1.0, 1.0)

    diff = cos_act - cos_auto
    p_val = 1.0
    if float(np.max(np.abs(diff))) > 1e-12:
        try:
            _stat, raw_p = scipy_stats.wilcoxon(cos_act, cos_auto, alternative="greater")
            if math.isfinite(float(raw_p)):
                p_val = float(raw_p)
        except ValueError:
            p_val = 1.0

    mean_act = float(np.mean(cos_act))
    mean_auto = float(np.mean(cos_auto))
    return {
        "omega_0": w0,
        "omega_basis": wb,
        "n_pairs": n_pairs,
        "mean_cos_action": mean_act,
        "mean_cos_auto": mean_auto,
        "delta_cos": mean_act - mean_auto,
        "wilcoxon_p": p_val,
    }


__all__ = [
    "DEFAULT_LIE_BASIS_K",
    "action_coefficients",
    "cayley_orthogonal_matrix",
    "cayley_orthogonal_step",
    "compose_skew_generator",
    "fit_lie_generator_batch",
    "init_lie_generator_basis",
    "project_skew_symmetric",
    "riemannian_lie_update",
]
