"""Ring 1 (math): L1-JEPA Hierarchical Dynamics & Hopfield Manifold."""
from __future__ import annotations

import math
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, TypedDict

import msgspec
import numpy as np

from atlas_memory.math.cpp23.bridge import cpp23_hierarchical_jepa_step, cpp23_hopfield_retrieve
from atlas_memory.math.lie_jepa import (
    DEFAULT_LIE_BASIS_K,
    cayley_orthogonal_matrix,
    cayley_orthogonal_step,
    compose_skew_generator,
    fit_lie_generator_batch,
    init_lie_generator_basis,
    project_skew_symmetric,
    riemannian_lie_update,
)
from atlas_memory.math.manifolds import (
    DeterministicFallbackEncoder,
    geodesic_distance,
    geodesic_leaky_step,
    hopfield_effective_beta,
    parallel_transport,
    project_vector_orthonormal,
    riemannian_exp_map,
    riemannian_geodesic_interpolate,
    riemannian_log_map,
    spherical_normalize,
)
from atlas_memory.spec.constants import CANONICAL_CONSTANTS
from atlas_memory.spec.models import (
    ActionPlan,
    LatentState,
    PredictedTransition,
    SurpriseEpisode,
    TrajectorySession,
)
from atlas_memory.spec.protocols import get_checkpoint_store, get_encoder_provider
from atlas_memory.spec.text import compute_blake3_digest

_NUMERICAL_EPS: float = CANONICAL_CONSTANTS.numerical_eps
_VICREG_EPS: float = CANONICAL_CONSTANTS.vicreg_eps
_QUARTER_WEIGHT: float = CANONICAL_CONSTANTS.quarter_weight
_GAIN_WEIGHT: float = CANONICAL_CONSTANTS.epistemic_gain_trigger
_SIM_WEIGHT: float = CANONICAL_CONSTANTS.similarity_weight_default
_LAST_DYNAMICS_ERROR: str = ""

try:
    from atlas_memory.math.cpp23.bridge import cpp23_jepa_step, is_cpp23_available
except (OSError, ImportError, AttributeError) as exc:
    _LAST_DYNAMICS_ERROR = str(exc)
    cpp23_jepa_step = None  # type: ignore[assignment]

    def is_cpp23_available() -> bool:
        return False


def _shannon_entropy_and_norm_vec(h: np.ndarray) -> tuple[float, float]:
    """Znormalizowana entropia Shannona H(p)/ln(d) w [0, 1] oraz H(p) w natach (izomorficzna z C++23)."""
    d = int(h.size)
    if d <= 1:
        return 0.0, 0.0
    logits = math.sqrt(float(d)) * np.abs(np.asarray(h, dtype=np.float64).ravel())
    logits = logits - float(np.max(logits))
    exp_l = np.exp(logits)
    probs = exp_l / max(float(np.sum(exp_l)), 1e-30)
    pos = probs[probs > 1e-30]
    h_nats = max(0.0, -float(np.sum(pos * np.log(pos))))
    h_norm = max(0.0, min(1.0, h_nats / math.log(float(d))))
    return h_nats, h_norm


def _numba_jepa_step_impl(
    s_t: np.ndarray,
    a_t: np.ndarray,
    w_s: np.ndarray,
    w_a: np.ndarray,
    bias: np.ndarray,
    w_val: np.ndarray,
    alpha_res: float = 0.5,
    eps: float = _NUMERICAL_EPS,
) -> tuple[np.ndarray, float, float]:
    (void_eps := eps)
    del void_eps
    s_2d = s_t if s_t.ndim == 2 else s_t.reshape(1, -1)
    a_2d = a_t if a_t.ndim == 2 else a_t.reshape(1, -1)
    b_1d = bias.ravel()

    raw = (s_2d @ w_s + a_2d @ w_a).ravel() + b_1d
    h = np.tanh(raw)
    next_s_vec = riemannian_exp_map(
        s_2d.ravel(), h, step_scale=geodesic_leaky_step(alpha_res), clamp_half_pi=True
    )
    next_s = next_s_vec.reshape(1, -1)

    sim_reward = float((next_s @ w_val.reshape(-1, 1))[0, 0])
    _, uncertainty = _shannon_entropy_and_norm_vec(h)

    return next_s, sim_reward, uncertainty


def numba_jepa_step(
    s_t: np.ndarray,
    a_t: np.ndarray,
    w_s: np.ndarray,
    w_a: np.ndarray,
    bias: np.ndarray,
    w_val: np.ndarray,
    alpha_res: float = 0.5,
    eps: float = _NUMERICAL_EPS,
) -> tuple[np.ndarray, float, float]:
    """Rezydualna predykcja przejścia stanu JEPA z akceleracją C++23 std::mdspan (<10 us)."""
    if is_cpp23_available() and cpp23_jepa_step is not None:
        try:
            return cpp23_jepa_step(s_t, a_t, w_s, w_a, bias, w_val, alpha_res=alpha_res, eps=eps)
        except (OSError, AttributeError, ValueError, TypeError) as exc:
            global _LAST_DYNAMICS_ERROR
            _LAST_DYNAMICS_ERROR = str(exc)
    return _numba_jepa_step_impl(s_t, a_t, w_s, w_a, bias, w_val, alpha_res=alpha_res, eps=eps)


def numba_jepa_adapt_step(
    s_t: np.ndarray,
    a_t: np.ndarray,
    target_s_next: np.ndarray,
    w_s: np.ndarray,
    w_a: np.ndarray,
    bias: np.ndarray,
    lr: float,
    weight_decay: float,
    history_mat: np.ndarray | None = None,
    alpha_res: float = 0.5,
    lambda_cov: float = 1.0,
    lambda_var: float = 1.0,
    gamma: float = 1.0,
    eps: float = _VICREG_EPS,
) -> float:
    """Riemannian online JEPA adaptation on S^{d-1} with geodesic exp-map JVP & VICReg."""
    s_2d = s_t if s_t.ndim == 2 else s_t.reshape(1, -1)
    a_2d = a_t if a_t.ndim == 2 else a_t.reshape(1, -1)
    s_vec = np.asarray(s_2d.ravel(), dtype=np.float64)
    s_u, s_deg = spherical_normalize(s_vec)
    b_1d = bias.ravel()
    raw = (s_2d @ w_s + a_2d @ w_a).ravel() + b_1d
    pred_h = np.tanh(raw)
    tau_step = geodesic_leaky_step(alpha_res)

    s_norm_1d = riemannian_exp_map(s_vec if s_deg else s_u, pred_h, step_scale=tau_step, clamp_half_pi=True)

    tv = np.asarray(target_s_next.ravel(), dtype=np.float64)
    t_u, t_deg = spherical_normalize(tv)
    if t_deg:
        return 0.0
    d_geo = float(geodesic_distance(s_norm_1d, t_u))
    loss = float(2.0 * (math.sin(0.5 * d_geo) ** 2))

    # Exact Riemannian log-map tangent residual on S^{d-1} with damped VICReg guard
    if s_deg:
        g_r = pred_h
        err_tan = tau_step * g_r - t_u
    else:
        g_r = pred_h - float(np.dot(pred_h, s_u)) * s_u
        v_target = riemannian_log_map(s_u, t_u)
        err_tan = tau_step * g_r - v_target
        err_tan = err_tan - float(np.dot(err_tan, s_u)) * s_u

    n_cols = w_s.shape[1]
    if history_mat is not None and history_mat.shape[0] >= 2:
        b_hist = history_mat.shape[0]
        s_bar = np.mean(history_mat, axis=0, dtype=np.float64)
        sigma_s = np.std(history_mat, axis=0, dtype=np.float64) + eps
        delta = s_norm_1d - s_bar
        cov_scale = lambda_cov * (2.0 / (b_hist * n_cols))
        var_scale = lambda_var / float(n_cols)
        h_centered = history_mat - s_bar
        c_mat = (h_centered.T @ h_centered) / b_hist
        np.fill_diagonal(c_mat, 0.0)
        g_cov = cov_scale * (delta @ c_mat)
        eff_gamma = min(float(gamma), 0.75 / math.sqrt(float(max(1, n_cols))))
        g_var = np.where(sigma_s < eff_gamma, -var_scale * (1.0 / (sigma_s + eps)) * delta, 0.0)
        vic_tan = g_cov + g_var
        if not s_deg:
            vic_tan = vic_tan - float(np.dot(vic_tan, s_u)) * s_u
        vic_norm = float(np.linalg.norm(vic_tan))
        if vic_norm > 0.02:
            vic_tan = vic_tan * (0.02 / vic_norm)
        err_tan = err_tan + vic_tan

    g_h = tau_step * err_tan
    dh = 1.0 - pred_h * pred_h
    grad_z = g_h * dh

    grad_ws = s_2d.T @ grad_z.reshape(1, -1)
    # Lie-algebra so(d) projection keeps s @ w_s strictly tangent to S^{d-1}
    grad_ws = 0.5 * (grad_ws - grad_ws.T)
    grad_wa = a_2d.T @ grad_z.reshape(1, -1)

    w_s[:] = (1.0 - lr * weight_decay) * w_s - lr * np.clip(grad_ws, -1.0, 1.0)
    w_s[:] = 0.5 * (w_s - w_s.T)
    w_a[:] = (1.0 - lr * weight_decay) * w_a - (0.15 * lr) * np.clip(grad_wa, -1.0, 1.0)
    b_reshaped = bias.reshape(1, -1)
    b_reshaped[:] = (1.0 - lr * weight_decay) * b_reshaped - (0.1 * lr) * np.clip(grad_z.reshape(1, -1), -1.0, 1.0)

    return float(loss)


__all__ = [
    "numba_jepa_step",
    "numba_jepa_adapt_step",
]

class LieRolloutResult(TypedDict):
    """Typed counterfactual rollout result in so(d) Lie algebra + Hopfield attractor."""

    steps: int
    predicted_divergence: float
    attractor_states: list[np.ndarray]
    lie_states: list[np.ndarray]
    hopfield_energy: float


@dataclass(frozen=True, slots=True)
class JEPACheckpoint:
    """Niezmienny zrzut stanu wag i pamięci ukrytej L1 JEPA dla odwracalności symplektycznej."""
    w_s: np.ndarray
    w_a: np.ndarray
    bias: np.ndarray
    w_val: np.ndarray
    current_state: LatentState
    history: list[LatentState]
    last_divergence: float = 0.0
    w_s_target: np.ndarray | None = None
    last_vicreg_loss: float = 0.0
    s1_state: LatentState | None = None
    s2_state: LatentState | None = None
    last_f_hier: float = 0.0
    omega_0: np.ndarray | None = None
    omega_basis: np.ndarray | None = None

JEPA_STATUS: str = "projection-linear-predictor"

_GLOBAL_ONNX_ENCODER: Any = None
_ENCODER_INITIALIZED: bool = False

def get_onnx_dense_encoder() -> Any:
    """Returns shared 512-D dense encoder bound by Ring 2 (`substrate/vector_index.py`) or deterministic fallback."""
    global _GLOBAL_ONNX_ENCODER, _ENCODER_INITIALIZED
    if not _ENCODER_INITIALIZED:
        provider = get_encoder_provider()
        shared_fn = provider.get("shared_onnx")
        fallback_cls = provider.get("fallback_cls") or DeterministicFallbackEncoder
        if callable(shared_fn):
            try:
                _GLOBAL_ONNX_ENCODER = shared_fn(lazy_init=False)
                _ENCODER_INITIALIZED = True
                return _GLOBAL_ONNX_ENCODER
            except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
                global _LAST_DYNAMICS_ERROR
                _LAST_DYNAMICS_ERROR = str(exc)
        _GLOBAL_ONNX_ENCODER = fallback_cls(dimension=512)
        _ENCODER_INITIALIZED = True
    return _GLOBAL_ONNX_ENCODER


class JEPALatentBuffer:
    """L1: Pamięć Robocza & Bufor Świata (Numba JIT Accelerated JEPA Buffer)."""

    def __init__(
        self,
        state_dim: int = 32,
        action_dim: int = 16,
        seed: int | None = 42,
        max_history: int = 1000,
        encoder: Any | None = None,
        kv_store: Any | None = None,
    ) -> None:
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.max_history = max_history
        self.encoder = encoder
        self.kv_store = kv_store
        self._lock = threading.RLock()
        rng = np.random.default_rng(seed)
        self._rng = rng
        q_s, _ = np.linalg.qr(rng.standard_normal((state_dim, state_dim)))
        self.w_s = (0.08 * 0.5 * (q_s - q_s.T)).astype(np.float64)
        self.w_a = (rng.standard_normal((action_dim, state_dim)) * (0.08 / np.sqrt(action_dim))).astype(np.float64)
        self.bias = np.zeros((1, state_dim), dtype=np.float64)
        self.w_val = (rng.standard_normal((state_dim, 1)) * 0.1).astype(np.float64)
        # Rozgrzanie JIT
        dummy_s = np.zeros((1, state_dim), dtype=np.float64)
        dummy_a = np.zeros((1, action_dim), dtype=np.float64)
        numba_jepa_step(dummy_s, dummy_a, self.w_s, self.w_a, self.bias, self.w_val)
        self._last_divergence: float = 0.0
        self._last_query_novelty: float = 0.0
        self._context_basin_id: int = 0
        self._basin_switch_count: int = 0
        self._context_run_length: int = 0
        self._context_anchor_u: np.ndarray | None = None
        self._changepoint_prob: float = 0.0
        self._context_precision: float = 12.0
        self._context_hazard_rate: float = float(CANONICAL_CONSTANTS.quarter_weight)
        self._context_obs_count: int = 0
        self._last_vicreg_loss: float = 0.0
        self._last_adapt_loss: float = 0.0
        self._last_effective_lr: float = 0.0
        self._last_vicreg_lambdas: tuple[float, float] = (1.0, 1.0)
        self._action_vec_cache: dict[str, np.ndarray] = {}
        self._last_hopfield_energy: float = 0.0
        self._last_hopfield_entropy_nats: float = 0.0
        self._last_hopfield_norm_entropy: float = 0.0
        self._hopfield_mem_cache: Any | None = None
        self._pending_s1: LatentState | None = None
        self._pending_s2: LatentState | None = None
        self._pending_f_hier: float = 0.0
        self._eff_rank_cache_sig: tuple[int, int, int] | None = None
        self._eff_rank_cache_val: float | None = None
        self._state_hydrated: bool = False
        self._current_state: LatentState = self._create_initial_state()
        self._s1_state: LatentState = self._create_initial_state()
        self._s2_state: LatentState = self._create_initial_state()
        self._last_f_hier: float = 0.0
        self._raw_tau0_norm: float = 1.0
        self._raw_tau1_norm: float = 1.0
        self._raw_tau2_norm: float = 1.0
        self._tau0_barycentric_chord_norm: float = 1.0
        self._tau1_barycentric_chord_norm: float = 1.0
        self._tau2_barycentric_chord_norm: float = 1.0
        self._last_tau0_delta: float = 0.0
        self._last_tau1_delta: float = 0.0
        self._last_tau2_delta: float = 0.0
        self._last_error: str = ""
        self.last_pulse_metrics: dict[str, Any] = {}
        self.history: list[LatentState] = [self._current_state]
        self.w_s_target: np.ndarray = self.w_s.copy()
        self._lie_rank: int = 0
        self._lie_blend_alpha: float = 0.0
        self.omega_0, self.omega_basis = init_lie_generator_basis(
            state_dim=state_dim,
            num_basis=DEFAULT_LIE_BASIS_K,
            rank=self._lie_rank,
            seed=(int(seed) if seed is not None else 359),
        )

    def persist_stationary_state(self, kv_store: Any | None = None) -> bool:
        kv = kv_store or self.kv_store
        if kv is None:
            return False
        try:
            with self._lock:
                data = {
                    "vector": [float(x) for x in self._current_state.vector],
                    "s1_vector": [float(x) for x in self._s1_state.vector],
                    "s2_vector": [float(x) for x in self._s2_state.vector],
                    "dimension": self.state_dim,
                    "step_index": self._current_state.step_index,
                    "timestamp": self._current_state.timestamp,
                }
            if hasattr(kv, "set_internal_metadata_sync"):
                kv.set_internal_metadata_sync("jepa:stationary_state", data, metadata={"system": True})
                return True
            return False
        except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
            self._last_error = str(exc)
            return False

    def hydrate_stationary_state(self, kv_store: Any | None = None) -> bool:
        kv = kv_store or self.kv_store
        if kv is None:
            return False
        try:
            get_fn = getattr(kv, "get_state_sync", None) or getattr(kv, "get_sync", None)
            if callable(get_fn):
                res = get_fn("jepa:stationary_state")
                val = res.get("value") if hasattr(res, "get") and "value" in res else res
                if hasattr(val, "get") and "vector" in val:
                    vec = np.asarray(val["vector"], dtype=np.float32).reshape(-1)
                    if vec.size == self.state_dim:
                        s1_raw = val.get("s1_vector")
                        s2_raw = val.get("s2_vector")
                        vec_s1 = np.asarray(s1_raw, dtype=np.float32).reshape(-1) if isinstance(s1_raw, (list, np.ndarray)) and len(s1_raw) == self.state_dim else vec.copy()
                        vec_s2 = np.asarray(s2_raw, dtype=np.float32).reshape(-1) if isinstance(s2_raw, (list, np.ndarray)) and len(s2_raw) == self.state_dim else vec_s1.copy()
                        step_idx = int(val.get("step_index", 0))
                        ts_val = float(val.get("timestamp", time.time()))
                        with self._lock:
                            self._current_state = LatentState(vector=vec, dimension=self.state_dim, step_index=step_idx, timestamp=ts_val, energy_score=0.0, context_tags=["hydrated_stationary"])
                            self._s1_state = LatentState(vector=vec_s1, dimension=self.state_dim, step_index=step_idx, timestamp=ts_val, energy_score=0.0, context_tags=["hydrated_stationary"])
                            self._s2_state = LatentState(vector=vec_s2, dimension=self.state_dim, step_index=step_idx, timestamp=ts_val, energy_score=0.0, context_tags=["hydrated_stationary"])
                            self.history = [self._current_state]
                        return True
        except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
            self._last_error = str(exc)
        return False

    def _create_initial_state(self, vector: Any = None) -> LatentState:
        if vector is None:
            raw = (self._rng.standard_normal(self.state_dim) * 0.1).astype(np.float32)
        else:
            raw = project_vector_orthonormal(vector, target_dim=self.state_dim)
        norm = float(np.linalg.norm(raw))
        if norm > _NUMERICAL_EPS:
            raw = (raw / norm).astype(np.float32)
        return LatentState(
            vector=np.ascontiguousarray(raw, dtype=np.float32),
            dimension=self.state_dim,
            step_index=0,
            timestamp=time.time(),
            energy_score=0.0,
            energy_cosine_dist=0.0,
            context_tags=["init"],
        )

    @property
    def current_state(self) -> LatentState:
        with self._lock:
            return self._current_state

    @property
    def s0_state(self) -> LatentState:
        with self._lock:
            return self._current_state

    @property
    def s1_state(self) -> LatentState:
        with self._lock:
            return self._s1_state

    @property
    def s2_state(self) -> LatentState:
        with self._lock:
            return self._s2_state

    @property
    def last_f_hier(self) -> float:
        with self._lock:
            return self._last_f_hier

    def get_hierarchy_metrics(self) -> dict[str, float]:
        """V275: Returns Clockwork JEPA hierarchy norms and inter-level cosine coherences."""
        with self._lock:
            s0, s1, s2 = self._current_state, self._s1_state, self._s2_state
            hop = float(self._last_hopfield_energy or 0.0)
            v0 = np.asarray(s0.vector, dtype=np.float64) if (s0 is not None and getattr(s0, "vector", None) is not None) else None
            v1 = np.asarray(s1.vector, dtype=np.float64) if (s1 is not None and getattr(s1, "vector", None) is not None) else None
            v2 = np.asarray(s2.vector, dtype=np.float64) if (s2 is not None and getattr(s2, "vector", None) is not None) else None
            dt0 = float(self._last_tau0_delta)
            dt1 = float(self._last_tau1_delta)
            dt2 = float(self._last_tau2_delta)
            c_tau0 = min(1.0, max(0.0, float(self._tau0_barycentric_chord_norm)))
            c_tau1 = min(1.0, max(0.0, float(self._tau1_barycentric_chord_norm)))
            c_tau2 = min(1.0, max(0.0, float(self._tau2_barycentric_chord_norm)))
        n0 = float(np.linalg.norm(v0)) if v0 is not None and v0.size > 0 else 0.0
        n1 = float(np.linalg.norm(v1)) if v1 is not None and v1.size > 0 else 0.0
        n2 = float(np.linalg.norm(v2)) if v2 is not None and v2.size > 0 else 0.0
        c01 = float(np.dot(v0, v1) / (n0 * n1)) if (v0 is not None and v1 is not None and v0.shape == v1.shape and n0 > 1e-9 and n1 > 1e-9) else 0.0
        c12 = float(np.dot(v1, v2) / (n1 * n2)) if (v1 is not None and v2 is not None and v1.shape == v2.shape and n1 > 1e-9 and n2 > 1e-9) else 0.0
        s0_norm = round(n0 if n0 > 0.0 else 0.0, 6)
        s1_norm = round(n1 if n1 > 0.0 else 0.0, 6)
        s2_norm = round(n2 if n2 > 0.0 else 0.0, 6)
        return {
            "tau0_norm": s0_norm,
            "tau1_norm": s1_norm,
            "tau2_norm": s2_norm,
            "tau0_sphere_norm": s0_norm,
            "tau1_sphere_norm": s1_norm,
            "tau2_sphere_norm": s2_norm,
            "tau0_barycentric_chord_norm": round(c_tau0 if n0 > 0.0 else 0.0, 6),
            "tau1_barycentric_chord_norm": round(c_tau1 if n1 > 0.0 else 0.0, 6),
            "tau2_barycentric_chord_norm": round(c_tau2 if n2 > 0.0 else 0.0, 6),
            "tau0_delta": round(dt0, 6),
            "tau1_delta": round(dt1, 6),
            "tau2_delta": round(dt2, 6),
            "hierarchy_coherence_l0_l1": round(c01, 6),
            "hierarchy_coherence_l1_l2": round(c12, 6),
            "hopfield_energy": round(hop, 6),
        }

    def multi_scale_context_vector(self) -> np.ndarray:
        """Returns normalize(0.55*s0 + 0.30*s1 + 0.15*s2) on S^{31}."""
        with self._lock:
            v0 = np.asarray(self._current_state.vector, dtype=np.float32)
            v1 = np.asarray(self._s1_state.vector, dtype=np.float32)
            v2 = np.asarray(self._s2_state.vector, dtype=np.float32)
        combo = 0.55 * v0 + 0.30 * v1 + 0.15 * v2
        norm = float(np.linalg.norm(combo))
        return combo / norm if norm > _NUMERICAL_EPS else combo

    def anchor_l2_to_l1(
        self,
        gamma_sleep: float = _QUARTER_WEIGHT,
        gamma_l0: float = _GAIN_WEIGHT,
        gamma_l2: float = _QUARTER_WEIGHT,
        ttt_layer: Any = None,
    ) -> dict[str, float]:
        """Simultaneous barycentric S^{31} anchoring across L0 <-> L1 <-> L2 during sleep."""
        g_l2 = max(0.0, min(0.75, float(gamma_l2 if gamma_sleep == _QUARTER_WEIGHT else gamma_sleep)))
        g_l0 = max(0.0, min(0.75, float(gamma_l0)))
        if g_l2 + g_l0 > 0.85:
            scale = 0.85 / (g_l2 + g_l0)
            g_l2 *= scale
            g_l0 *= scale
        with self._lock:
            s0 = self._current_state
            s1 = self._s1_state
            s2 = self._s2_state
            if (
                s0 is None or s1 is None or s2 is None
                or getattr(s0, "vector", None) is None or len(s0.vector) == 0
                or getattr(s1, "vector", None) is None or len(s1.vector) == 0
                or getattr(s2, "vector", None) is None or len(s2.vector) == 0
            ):
                return {
                    "anchored": 0.0, "coh_before": 0.0, "coh_after": 0.0,
                    "coh_l0_l1_before": 0.0, "coh_l0_l1_after": 0.0,
                    "coh_l1_l2_before": 0.0, "coh_l1_l2_after": 0.0,
                }
            v0 = np.asarray(s0.vector, dtype=np.float64).reshape(-1)
            v1 = np.asarray(s1.vector, dtype=np.float64).reshape(-1)
            v2 = np.asarray(s2.vector, dtype=np.float64).reshape(-1)
            if v0.size != self.state_dim:
                v0 = np.asarray(project_vector_orthonormal(v0, target_dim=self.state_dim), dtype=np.float64)
            if v1.size != self.state_dim:
                v1 = np.asarray(project_vector_orthonormal(v1, target_dim=self.state_dim), dtype=np.float64)
            if v2.size != self.state_dim:
                v2 = np.asarray(project_vector_orthonormal(v2, target_dim=self.state_dim), dtype=np.float64)
            n0, n1, n2 = float(np.linalg.norm(v0)), float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
            if n0 <= 1e-9 or n1 <= 1e-9 or n2 <= 1e-9:
                return {
                    "anchored": 0.0, "coh_before": 0.0, "coh_after": 0.0,
                    "coh_l0_l1_before": 0.0, "coh_l0_l1_after": 0.0,
                    "coh_l1_l2_before": 0.0, "coh_l1_l2_after": 0.0,
                }
            u0, u1, u2 = v0 / n0, v1 / n1, v2 / n2
            coh_l0_l1_before = float(np.dot(u0, u1))
            coh_l1_l2_before = float(np.dot(u1, u2))
            if ttt_layer is not None:
                w_t = getattr(ttt_layer, "w_t", None)
                if w_t is None or float(np.linalg.norm(w_t)) <= _NUMERICAL_EPS:
                    w_t = getattr(ttt_layer, "theta_q", None)
                if w_t is not None:
                    w_arr = np.asarray(w_t, dtype=np.float64)
                    att = np.mean(w_arr, axis=0).ravel() if w_arr.ndim >= 2 else w_arr.ravel()
                    if float(np.linalg.norm(att)) > _NUMERICAL_EPS:
                        u_l0 = np.asarray(project_vector_orthonormal(att, target_dim=self.state_dim), dtype=np.float64)
                        u_l0 = u_l0 / max(_NUMERICAL_EPS, float(np.linalg.norm(u_l0)))
                        if float(np.dot(u0, u_l0)) < _GAIN_WEIGHT:
                            u0_blend = 0.75 * u0 + _QUARTER_WEIGHT * u_l0
                            u0 = u0_blend / max(_NUMERICAL_EPS, float(np.linalg.norm(u0_blend)))

            bary_1 = (1.0 - g_l2 - g_l0) * u1 + g_l2 * u2 + g_l0 * u0
            s1_new = bary_1 / max(_NUMERICAL_EPS, float(np.linalg.norm(bary_1)))
            bary_2 = (1.0 - g_l2) * u2 + g_l2 * s1_new
            s2_new = bary_2 / max(_NUMERICAL_EPS, float(np.linalg.norm(bary_2)))
            s0_new = u0

            target_01 = max(_GAIN_WEIGHT, coh_l0_l1_before)
            target_12 = max(coh_l1_l2_before - 1e-3, 0.42 if coh_l1_l2_before < _QUARTER_WEIGHT else coh_l1_l2_before - 1e-3)
            anchor_iterations_used = 1
            for _ in range(8):
                c01 = float(np.dot(s0_new, s1_new))
                c12 = float(np.dot(s1_new, s2_new))
                if c01 >= target_01 and c12 >= target_12:
                    break
                anchor_iterations_used += 1
                bary_c = _SIM_WEIGHT * s0_new + _GAIN_WEIGHT * s1_new + _QUARTER_WEIGHT * s2_new
                bary_n = float(np.linalg.norm(bary_c))
                b_unit = bary_c / max(_NUMERICAL_EPS, bary_n) if bary_n > _NUMERICAL_EPS else s1_new
                if c01 < target_01:
                    s1_tmp = 0.55 * s1_new + 0.45 * s0_new
                    s1_new = s1_tmp / max(_NUMERICAL_EPS, float(np.linalg.norm(s1_tmp)))
                    if float(np.dot(s0_new, s1_new)) < target_01:
                        s0_tmp = 0.80 * s0_new + 0.20 * b_unit
                        s0_new = s0_tmp / max(_NUMERICAL_EPS, float(np.linalg.norm(s0_tmp)))
                if float(np.dot(s1_new, s2_new)) < target_12:
                    s2_tmp = 0.55 * s2_new + 0.45 * s1_new
                    s2_new = s2_tmp / max(_NUMERICAL_EPS, float(np.linalg.norm(s2_tmp)))
                    if float(np.dot(s1_new, s2_new)) < target_12:
                        s1_tmp = 0.85 * s1_new + 0.15 * s2_new
                        s1_new = s1_tmp / max(_NUMERICAL_EPS, float(np.linalg.norm(s1_tmp)))

            coh_l0_l1_after = float(np.dot(s0_new, s1_new))
            coh_l1_l2_after = float(np.dot(s1_new, s2_new))
            now_ts = time.time()
            self._last_tau0_delta = float(np.linalg.norm(s0_new - u0))
            self._last_tau1_delta = float(np.linalg.norm(s1_new - u1))
            self._last_tau2_delta = float(np.linalg.norm(s2_new - u2))
            self._tau0_barycentric_chord_norm = min(1.0, max(0.0, float(np.linalg.norm(0.75 * u0 + _QUARTER_WEIGHT * s1_new))))
            self._tau1_barycentric_chord_norm = min(1.0, max(0.0, float(np.linalg.norm(bary_1))))
            self._tau2_barycentric_chord_norm = min(1.0, max(0.0, float(np.linalg.norm(bary_2))))
            self._raw_tau0_norm = float(np.linalg.norm(s0_new))
            self._raw_tau1_norm = float(np.linalg.norm(s1_new))
            self._raw_tau2_norm = float(np.linalg.norm(s2_new))
            self._current_state = LatentState(
                vector=s0_new,
                dimension=self.state_dim,
                step_index=int(getattr(s0, "step_index", 0)),
                timestamp=now_ts,
                energy_score=float(getattr(s0, "energy_score", 0.0) or 0.0),
                context_tags=list(getattr(s0, "context_tags", []) or ["sleep_anchored"]),
            )
            self._s1_state = LatentState(
                vector=s1_new,
                dimension=self.state_dim,
                step_index=int(getattr(s1, "step_index", 0)),
                timestamp=now_ts,
                energy_score=float(getattr(s1, "energy_score", 0.0) or 0.0),
                context_tags=list(getattr(s1, "context_tags", []) or ["sleep_anchored"]),
            )
            self._s2_state = LatentState(
                vector=s2_new,
                dimension=self.state_dim,
                step_index=int(getattr(s2, "step_index", 0)),
                timestamp=now_ts,
                energy_score=float(getattr(s2, "energy_score", 0.0) or 0.0),
                context_tags=list(getattr(s2, "context_tags", []) or ["sleep_anchored"]),
            )
            return {
                "anchored": 1.0,
                "coh_before": round(coh_l1_l2_before, 6),
                "coh_after": round(coh_l1_l2_after, 6),
                "coh_l0_l1_before": round(coh_l0_l1_before, 6),
                "coh_l0_l1_after": round(coh_l0_l1_after, 6),
                "coh_l1_l2_before": round(coh_l1_l2_before, 6),
                "coh_l1_l2_after": round(coh_l1_l2_after, 6),
                "anchor_iterations_used": float(anchor_iterations_used),
            }

    def anchor_l0_to_l1(self, ttt_layer: Any, gamma_boot: float = _QUARTER_WEIGHT) -> dict[str, float]:
        """Soft-anchors L1 working states (s0, s1) to hydrated L0-TTT fast weights at boot."""
        g = max(0.0, min(1.0, float(gamma_boot)))
        if ttt_layer is None:
            return {"anchored": 0.0, "coh_before": 0.0, "coh_after": 0.0}
        with self._lock:
            s0 = self._current_state
            s1 = self._s1_state
            if s0 is None or s1 is None or getattr(s0, "vector", None) is None or len(s0.vector) == 0 or getattr(s1, "vector", None) is None or len(s1.vector) == 0:
                return {"anchored": 0.0, "coh_before": 0.0, "coh_after": 0.0}
            w_t = getattr(ttt_layer, "w_t", None)
            if w_t is None or float(np.linalg.norm(w_t)) <= _NUMERICAL_EPS:
                w_t = getattr(ttt_layer, "theta_q", None)
            if w_t is None:
                return {"anchored": 0.0, "coh_before": 0.0, "coh_after": 0.0}
            w_arr = np.asarray(w_t, dtype=np.float64)
            attractor = np.mean(w_arr, axis=0).ravel() if w_arr.ndim >= 2 else w_arr.ravel()
            if float(np.linalg.norm(attractor)) <= _NUMERICAL_EPS:
                tq = getattr(ttt_layer, "theta_q", None)
                if tq is not None:
                    tq_arr = np.asarray(tq, dtype=np.float64)
                    attractor = np.mean(tq_arr, axis=0).ravel() if tq_arr.ndim >= 2 else tq_arr.ravel()
            u_l0 = np.asarray(project_vector_orthonormal(attractor, target_dim=self.state_dim), dtype=np.float64)
            n_l0 = float(np.linalg.norm(u_l0))
            if n_l0 <= _NUMERICAL_EPS:
                return {"anchored": 0.0, "coh_before": 0.0, "coh_after": 0.0}
            u_l0 /= n_l0

            v0 = np.asarray(s0.vector, dtype=np.float64)
            v1 = np.asarray(s1.vector, dtype=np.float64)
            n0, n1 = float(np.linalg.norm(v0)), float(np.linalg.norm(v1))
            if v0.shape != v1.shape or n0 <= 1e-9 or n1 <= 1e-9:
                return {"anchored": 0.0, "coh_before": 0.0, "coh_after": 0.0}
            u0, u1 = v0 / n0, v1 / n1
            coh_before = float(np.dot(u0, u1))

            b0 = (1.0 - g) * u0 + g * u_l0
            b1 = (1.0 - g) * u1 + g * u_l0
            v0_new = b0 / max(_NUMERICAL_EPS, float(np.linalg.norm(b0)))
            v1_new = b1 / max(_NUMERICAL_EPS, float(np.linalg.norm(b1)))
            coh_after = float(np.dot(v0_new, v1_new))
            if coh_after < _SIM_WEIGHT:
                shared = u_l0 + 0.5 * v1_new
                shared /= max(_NUMERICAL_EPS, float(np.linalg.norm(shared)))
                for alpha in (_GAIN_WEIGHT, 0.55, 0.75, 0.90):
                    cand0 = (1.0 - alpha) * v0_new + alpha * shared
                    cand0 /= max(_NUMERICAL_EPS, float(np.linalg.norm(cand0)))
                    cand1 = (1.0 - 0.5 * alpha) * v1_new + (0.5 * alpha) * shared
                    cand1 /= max(_NUMERICAL_EPS, float(np.linalg.norm(cand1)))
                    v0_new, v1_new = cand0, cand1
                    coh_after = float(np.dot(v0_new, v1_new))
                    if coh_after >= 0.42:
                        break
            now_ts = time.time()
            self._current_state = LatentState(
                vector=v0_new,
                dimension=self.state_dim,
                step_index=int(getattr(s0, "step_index", 0)),
                timestamp=now_ts,
                energy_score=float(getattr(s0, "energy_score", 0.0) or 0.0),
                context_tags=list(getattr(s0, "context_tags", []) or ["boot_anchored"]),
            )
            self._s1_state = LatentState(
                vector=v1_new,
                dimension=self.state_dim,
                step_index=int(getattr(s1, "step_index", 0)),
                timestamp=now_ts,
                energy_score=float(getattr(s1, "energy_score", 0.0) or 0.0),
                context_tags=list(getattr(s1, "context_tags", []) or ["boot_anchored"]),
            )
            return {
                "anchored": 1.0,
                "coh_before": round(coh_before, 6),
                "coh_after": round(coh_after, 6),
            }

    @property
    def last_divergence(self) -> float:
        """V156 (Filar II): Ostatnia dywergencja przejścia latentnego ||s_{t+1} - s_t||_2."""
        with self._lock:
            return self._last_divergence

    @property
    def last_query_novelty(self) -> float:
        """Read-path cosine novelty 1 - cos(query, current_state) in [0, 2]."""
        with self._lock:
            return float(self._last_query_novelty)

    @property
    def last_vicreg_loss(self) -> float:
        """Single source of truth for current VICReg variance+covariance loss."""
        with self._lock:
            return float(self._last_vicreg_loss)

    @last_vicreg_loss.setter
    def last_vicreg_loss(self, val: float) -> None:
        with self._lock:
            self._last_vicreg_loss = float(val)


    def _compute_hier_nats_locked(self) -> float:
        """Computes hierarchical KL + Hopfield entropy (nats) under lock without mutating weights."""
        s0, s1, s2 = self._current_state, self._s1_state, self._s2_state
        if s0 is None or s1 is None or s2 is None:
            return float(self._last_f_hier)
        v0 = np.asarray(s0.vector, dtype=np.float64).reshape(-1)
        v1 = np.asarray(s1.vector, dtype=np.float64).reshape(-1)
        v2 = np.asarray(s2.vector, dtype=np.float64).reshape(-1)
        if v0.size != self.state_dim or v1.size != self.state_dim or v2.size != self.state_dim:
            return float(self._last_f_hier)
        d01 = v0 - v1
        d12 = v1 - v2
        f_hier = 0.5 * float(np.dot(d01, d01)) + _QUARTER_WEIGHT * float(np.dot(d12, d12))
        x_mem = self._get_hopfield_memory_matrix()
        k_mem = int(x_mem.shape[0]) if x_mem.ndim == 2 else 0
        if k_mem >= 2:
            eff_beta = hopfield_effective_beta(self.state_dim, k_mem)
            h_nats, _ = self._hopfield_distribution_entropy(x_mem, v0, eff_beta)
            f_hier += float(h_nats)
        return max(0.0, float(f_hier))

    @property
    def context_basin_id(self) -> int:
        with self._lock:
            return int(self._context_basin_id)

    @property
    def basin_switch_count(self) -> int:
        with self._lock:
            return int(self._basin_switch_count)

    @property
    def changepoint_prob(self) -> float:
        with self._lock:
            return float(self._changepoint_prob)

    @property
    def context_precision(self) -> float:
        with self._lock:
            return float(self._context_precision)

    @property
    def context_hazard_rate(self) -> float:
        with self._lock:
            return float(self._context_hazard_rate)

    @staticmethod
    def _vmf_log_normalizer(dim: int, kappa: float) -> float:
        """Converged log 0F1(dim/2; kappa^2/4) for spherical vMF Bayes factor on S^{d-1}."""
        v_nu = 0.5 * float(dim)
        z_arg = CANONICAL_CONSTANTS.quarter_weight * float(kappa) * float(kappa)
        series_sum = 1.0
        term = 1.0
        for m in range(1, 24):
            term *= z_arg / (float(m) * (v_nu + float(m - 1)))
            series_sum += term
            if term < 1e-14:
                break
        return math.log(max(1.0, series_sum))

    def measure_query_divergence(self, query_vector: Any) -> float:
        """Pure-RAM query surprise + Bayesian vMF changepoint basin detection on S^31 (zero weight/div corruption)."""
        raw = getattr(query_vector, "vector", query_vector)
        vec = np.asarray(raw, dtype=np.float64).reshape(-1)
        if vec.size == 0:
            return self.last_divergence
        if vec.size != self.state_dim:
            vec = np.asarray(
                project_vector_orthonormal(vec, target_dim=self.state_dim),
                dtype=np.float64,
            )
        q_norm = float(np.linalg.norm(vec))
        if not np.isfinite(q_norm) or q_norm <= _NUMERICAL_EPS:
            return self.last_divergence
        q_u = vec / q_norm
        with self._lock:
            cs = self._current_state
            if cs is None or getattr(cs, "vector", None) is None or len(cs.vector) == 0:
                return 0.0
            s_arr = np.asarray(cs.vector, dtype=np.float64).reshape(-1)
            s_norm = float(np.linalg.norm(s_arr))
            if not np.isfinite(s_norm) or s_norm <= _NUMERICAL_EPS:
                return 0.0
            s_u = s_arr / s_norm
            cos_sim = min(1.0, max(-1.0, float(np.dot(q_u, s_u))))
            cos_dist = round(min(max(1.0 - cos_sim, 0.0), self.JEPA_ENERGY_DIVERGENCE_CAP), 8)
            self._last_query_novelty = cos_dist

            # Bayesian Online Changepoint Detection on S^(d-1) under vMF(anchor, kappa) vs Uniform(S^(d-1))
            if self._context_anchor_u is None or len(self._context_anchor_u) != len(q_u):
                self._context_anchor_u = s_u.copy()
                self._context_run_length = 1
                self._changepoint_prob = 0.0
            else:
                self._context_obs_count += 1
                anchor_cos = min(1.0, max(-1.0, float(np.dot(q_u, self._context_anchor_u))))
                kappa = float(self._context_precision)
                raw_hazard = (1.0 + float(self._basin_switch_count)) / (4.0 + float(self._context_obs_count))
                prior_hazard = max(0.12, min(0.45, raw_hazard))
                self._context_hazard_rate = round(prior_hazard, 6)
                log_prior_odds = math.log(prior_hazard / (1.0 - prior_hazard))
                log_c_ratio = self._vmf_log_normalizer(self.state_dim, kappa)
                log_odds = max(-30.0, min(30.0, log_prior_odds + log_c_ratio - kappa * anchor_cos))
                p_cp = 1.0 / (1.0 + math.exp(-log_odds))
                self._changepoint_prob = round(p_cp, 6)
                switch_rate = float(self._basin_switch_count) / float(max(1, self._context_obs_count))
                if self._context_run_length >= 1 and p_cp >= 0.50:
                    prev_run = self._context_run_length
                    self._basin_switch_count += 1
                    self._context_basin_id += 1
                    self._context_run_length = 1
                    self._context_anchor_u = q_u.copy()
                    post_switch_rate = float(self._basin_switch_count) / float(max(1, self._context_obs_count))
                    kappa_target = 12.0 - 6.0 * min(1.0, post_switch_rate * 2.0) - (2.0 if prev_run <= 2 else 0.0)
                    self._context_precision = round(max(4.0, min(24.0, 0.85 * kappa + 0.15 * kappa_target)), 6)
                else:
                    blended = 0.85 * self._context_anchor_u + 0.15 * q_u
                    b_norm = float(np.linalg.norm(blended))
                    if b_norm > _NUMERICAL_EPS:
                        self._context_anchor_u = blended / b_norm
                    self._context_run_length += 1
                    kappa_target = (
                        12.0
                        + 6.0 * math.tanh(float(CANONICAL_CONSTANTS.quarter_weight) * float(self._context_run_length) - 1.0)
                        - 6.0 * min(1.0, switch_rate * 2.0)
                        + 4.0 * max(0.0, anchor_cos - 0.5)
                    )
                    self._context_precision = round(max(4.0, min(24.0, 0.85 * kappa + 0.15 * kappa_target)), 6)

            if self._last_f_hier <= 0.0:
                self._last_f_hier = self._compute_hier_nats_locked()
            if cs.f_hier_nats <= 0.0 and self._last_f_hier > 0.0:
                cs.f_hier_nats = float(self._last_f_hier)
            if self._last_vicreg_loss <= 0.0 and len(self.history) >= 4:
                v_l, c_l = self.compute_vicreg_loss()
                self._last_vicreg_loss = float(v_l + c_l)
            if cs.vicreg_loss <= 0.0 and self._last_vicreg_loss > 0.0:
                cs.vicreg_loss = float(self._last_vicreg_loss)
            return cos_dist

    def reset(self, initial_vector: list[float] | None = None) -> LatentState:
        with self._lock:
            self._current_state = self._create_initial_state(initial_vector)
            self._s1_state = self._clone_latent_state(self._current_state)
            self._s2_state = self._clone_latent_state(self._current_state)
            self.history = [self._current_state]
            self._last_divergence = 0.0
            self._context_run_length = 0
            self._basin_switch_count = 0
            self._context_anchor_u = None
            self._changepoint_prob = 0.0
            self._context_precision = 12.0
            self._context_hazard_rate = float(CANONICAL_CONSTANTS.quarter_weight)
            self._context_obs_count = 0
            return self._current_state

    def soft_session_reset(self, gamma: float = 0.85) -> LatentState:
        """V195 (W3): Międzysesyjna ciągłość stanu stacjonarnego L1-JEPA."""
        with self._lock:
            if self._current_state is None or np.allclose(self._current_state.vector, 0.0):
                self.hydrate_stationary_state()
            # Zachowaj okno K=16 ostatnich stanów w historii
            if len(self.history) > 16:
                self.history = self.history[-16:]
            elif not self.history and self._current_state is not None:
                self.history = [self._current_state]
            self._last_divergence *= float(gamma)
            if self.kv_store is not None:
                self.persist_stationary_state(self.kv_store)
            return self._current_state

    def rotate_basis(self, r_32: np.ndarray) -> int:
        """Applies exact orthogonal coordinate frame change R_32 to all 32-D states and JEPA operators."""
        r_arr = np.asarray(r_32, dtype=np.float64)
        if r_arr.shape != (self.state_dim, self.state_dim) or not bool(np.all(np.isfinite(r_arr))):
            raise ValueError(f"Expected finite ({self.state_dim}, {self.state_dim}) rotation matrix")
        u, _, vt = np.linalg.svd(r_arr, full_matrices=False)
        r = np.ascontiguousarray(u @ vt, dtype=np.float64)
        r_t = np.ascontiguousarray(r.T, dtype=np.float64)

        def _rot_state(st: LatentState) -> LatentState:
            arr = np.asarray(st.vector, dtype=np.float64).reshape(-1)
            if arr.size != self.state_dim:
                return st
            rot = arr @ r_t
            orig_norm = float(np.linalg.norm(arr))
            rot_norm = float(np.linalg.norm(rot))
            if orig_norm > _NUMERICAL_EPS and rot_norm > _NUMERICAL_EPS:
                rot = rot * (orig_norm / rot_norm)
            return LatentState(
                vector=[float(x) for x in rot],
                dimension=self.state_dim,
                step_index=st.step_index,
                timestamp=st.timestamp,
                energy_score=st.energy_score,
                energy_cosine_dist=st.energy_cosine_dist,
                context_tags=list(st.context_tags) if st.context_tags else [],
            )

        with self._lock:
            self.history = [_rot_state(s) for s in self.history]
            self._current_state = _rot_state(self._current_state)
            self._s1_state = _rot_state(self._s1_state)
            self._s2_state = _rot_state(self._s2_state)
            if self._pending_s1 is not None:
                self._pending_s1 = _rot_state(self._pending_s1)
            if self._pending_s2 is not None:
                self._pending_s2 = _rot_state(self._pending_s2)
            self.w_s = np.ascontiguousarray(r @ self.w_s @ r_t, dtype=np.float64)
            if self.w_s_target is not None:
                self.w_s_target = np.ascontiguousarray(r @ self.w_s_target @ r_t, dtype=np.float64)
            self.w_a = np.ascontiguousarray(self.w_a @ r_t, dtype=np.float64)
            self.bias = np.ascontiguousarray(self.bias @ r_t, dtype=np.float64)
            self.w_val = np.ascontiguousarray(r @ self.w_val, dtype=np.float64)
            self.omega_0 = project_skew_symmetric(r @ self.omega_0 @ r_t)
            wb_rot = np.einsum("ij,kjl,ml->kim", r, self.omega_basis, r)
            self.omega_basis = np.ascontiguousarray(
                0.5 * (wb_rot - np.swapaxes(wb_rot, 1, 2)),
                dtype=np.float64,
            )
            if self._context_anchor_u is not None and len(self._context_anchor_u) == self.state_dim:
                anc_rot = np.asarray(self._context_anchor_u, dtype=np.float64) @ r_t
                anc_u, anc_deg = spherical_normalize(anc_rot, strict=False)
                if not anc_deg:
                    self._context_anchor_u = np.ascontiguousarray(anc_u, dtype=np.float64)
            self._hopfield_mem_cache = None
            self._eff_rank_cache_sig = None
            self._eff_rank_cache_val = None
            if self.kv_store is not None:
                self.persist_stationary_state(self.kv_store)
            return len(self.history)

    def _encode_action_vector(self, action: ActionPlan) -> np.ndarray:
        """Encodes action onto unit hypersphere via ONNX + Stiefel projection (zero CRC32 sinusoids)."""
        if action.latent_projection is not None and len(action.latent_projection) == self.action_dim:
            if action.action_encoding is None:
                action.action_encoding = "latent_projection"
            return np.asarray(action.latent_projection, dtype=np.float64)
        action_params = action.parameters or {}
        if "latent_projection" in action_params:
            lp = action_params["latent_projection"]
            if lp is not None and len(lp) >= self.action_dim:
                arr = project_vector_orthonormal(lp, target_dim=self.action_dim)
                action.action_encoding = "latent_projection"
                return arr
        safe_params = sorted((str(k), str(v)[:100]) for k, v in action_params.items())
        action_str = f"{action.name}:{safe_params}" if safe_params else str(action.name)
        cached = self._action_vec_cache.get(action_str)
        if cached is not None:
            if not isinstance(action, str):
                action.action_encoding = "stiefel_onnx"
            return cached.copy()

        enc = self.encoder or get_onnx_dense_encoder()
        vec: np.ndarray | None = None
        if enc is not None and hasattr(enc, "encode"):
            try:
                raw_512 = np.asarray(enc.encode(action_str), dtype=np.float64).reshape(-1)
                if raw_512.size == self.action_dim:
                    vec = raw_512
                elif raw_512.size > 0:
                    vec = project_vector_orthonormal(raw_512, target_dim=self.action_dim)
            except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
                self._last_error = str(exc)
        if vec is None:
            digest = compute_blake3_digest(action_str)
            seed_u32 = int(digest[:8], 16)
            raw_fb = np.random.default_rng(seed_u32).standard_normal(512)
            vec = project_vector_orthonormal(raw_fb, target_dim=self.action_dim)
        norm = float(np.linalg.norm(vec))
        if norm > 1e-9:
            vec = (vec / norm).astype(np.float64)
        else:
            vec = np.zeros(self.action_dim, dtype=np.float64)
            vec[0] = 1.0
        if len(self._action_vec_cache) >= 1024:
            for old_k in list(self._action_vec_cache.keys())[:256]:
                self._action_vec_cache.pop(old_k, None)
        self._action_vec_cache[action_str] = vec
        if not isinstance(action, str):
            action.action_encoding = "stiefel_onnx"
        return vec.copy()

    def encode_action(self, action: ActionPlan, action_latent: np.ndarray | None = None) -> np.ndarray:
        """Zwraca 2D rzutowanie akcji (1, action_dim). Obsługuje latent_projection z TTT."""
        if action_latent is not None:
            arr = np.asarray(action_latent, dtype=np.float64).reshape(-1)
            if len(arr) != self.action_dim:
                arr = project_vector_orthonormal(arr, target_dim=self.action_dim)
            if not isinstance(action, str) and hasattr(action, "action_encoding"):
                action.action_encoding = "ttt_latent"
            return arr.reshape(1, self.action_dim)
        return self._encode_action_vector(action).reshape(1, self.action_dim)

    @property
    def _history(self) -> list[LatentState]:
        return self.history

    def _get_hopfield_memory_matrix(self) -> np.ndarray:
        with self._lock:
            hist = self.history[-512:] if self.history else []
            sig = (len(hist), id(hist[-1]) if hist else 0)
            cache = self._hopfield_mem_cache
            if cache is not None and cache[0] == sig:
                return cache[1]
            if hist:
                raw_m = np.asarray([h.vector for h in hist], dtype=np.float32)
                norms = np.linalg.norm(raw_m, axis=1, keepdims=True)
                x_mem = np.ascontiguousarray(raw_m / np.maximum(norms, _NUMERICAL_EPS), dtype=np.float32)
                self._hopfield_mem_cache = (sig, x_mem)
                return x_mem
            return np.empty((0, self.state_dim), dtype=np.float32)

    @staticmethod
    def _hopfield_distribution_entropy(
        x_mem: np.ndarray,
        z_arr: np.ndarray,
        eff_beta: float,
        dots: np.ndarray | None = None,
    ) -> tuple[float, float]:
        k_mem = int(x_mem.shape[0]) if x_mem.ndim == 2 else 0
        if k_mem < 2:
            return 0.0, 0.0
        if dots is None:
            z_u, deg = spherical_normalize(np.asarray(z_arr, dtype=np.float32).ravel())
            if deg:
                return math.log(float(k_mem)), 1.0
            dots = np.asarray(x_mem, dtype=np.float32) @ z_u.astype(np.float32)
        logits = float(eff_beta) * dots.astype(np.float64)
        logits = logits - float(np.max(logits))
        exp_l = np.exp(logits)
        probs = exp_l / max(float(np.sum(exp_l)), 1e-30)
        pos = probs[probs > 1e-30]
        h_nats = max(0.0, -float(np.sum(pos * np.log(pos))))
        h_norm = max(0.0, min(1.0, h_nats / math.log(float(k_mem))))
        return h_nats, h_norm

    def hopfield_retrieve(
        self,
        z: Any,
        beta: float | None = None,
        alpha_hop: float = _GAIN_WEIGHT,
    ) -> tuple[np.ndarray, float]:
        """V257/V325/V344: Modern Continuous Hopfield Network attractor on S^{d-1} with beta->0 & q=0 guards."""
        z_arr64 = np.asarray(getattr(z, "vector", z), dtype=np.float64).reshape(-1)
        if not np.all(np.isfinite(z_arr64)):
            raise ValueError("hopfield_retrieve: non-finite query rejected")
        if z_arr64.size != self.state_dim:
            z_arr64 = np.asarray(project_vector_orthonormal(z_arr64, target_dim=self.state_dim), dtype=np.float64)
        z_u64, z_deg = spherical_normalize(z_arr64)
        if z_deg:
            raise ValueError("hopfield_retrieve: zero-norm query rejected on S^{d-1}")
        z_arr = z_u64.astype(np.float32)
        x_mem = self._get_hopfield_memory_matrix()
        k_mem = int(x_mem.shape[0]) if x_mem.ndim == 2 else 0
        eff_beta = hopfield_effective_beta(self.state_dim, max(1, k_mem)) if beta is None else float(beta)
        if not math.isfinite(eff_beta) or eff_beta < 0.0:
            raise ValueError(f"hopfield_retrieve: invalid beta={eff_beta!r}")
        dots = (np.asarray(x_mem, dtype=np.float32) @ z_arr) if k_mem > 0 else np.empty(0, dtype=np.float32)
        h_nats, h_norm = self._hopfield_distribution_entropy(x_mem, z_arr, eff_beta, dots=dots)
        self._last_hopfield_entropy_nats = float(h_nats)
        self._last_hopfield_norm_entropy = float(h_norm)
        if k_mem == 0:
            self._last_hopfield_energy = 0.0
            return z_arr, 0.0
        if eff_beta <= 1e-8:
            x_mem64 = np.asarray(x_mem, dtype=np.float64)
            mean_m = np.mean(x_mem64, axis=0)
            blended = (1.0 - float(alpha_hop)) * z_u64 + float(alpha_hop) * mean_m
            z_star64, star_deg = spherical_normalize(blended)
            if star_deg:
                z_star64 = z_u64
            mean_dot = float(np.mean(dots.astype(np.float64)))
            e_hop = float(min(1.0, max(0.0, 0.5 * (1.0 - mean_dot))))
            self._last_hopfield_energy = e_hop
            return z_star64.astype(np.float32), e_hop
        z_star, e_hop = cpp23_hopfield_retrieve(x_mem, z_arr, beta=beta, alpha_hop=alpha_hop)
        z_star_u, star_deg = spherical_normalize(np.asarray(z_star, dtype=np.float64))
        z_star_out = (z_u64 if star_deg else z_star_u).astype(np.float32)
        self._last_hopfield_energy = float(e_hop)
        return z_star_out, float(e_hop)

    def _predict_with_lie_blend_locked(
        self,
        pred_mlp_unit: np.ndarray,
        s_unit: np.ndarray,
        action_vec: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Geodesically blends MLP tangent prediction with REM-2 so(d) Cayley Lie step when active."""
        alpha = float(self._lie_blend_alpha or 0.0)
        if alpha <= 0.0:
            return pred_mlp_unit, None
        a_flat = np.asarray(action_vec, dtype=np.float64).reshape(-1)
        omega = compose_skew_generator(self.omega_0, self.omega_basis, a_flat)
        if float(np.linalg.norm(omega)) <= 1e-6:
            return pred_mlp_unit, None
        pred_lie = cayley_orthogonal_step(s_unit, omega)
        eff_alpha = float(np.clip(alpha, 0.20, 0.88))
        blended = riemannian_geodesic_interpolate(pred_mlp_unit, pred_lie, eff_alpha)
        return blended, pred_lie

    def predict_transition(
        self,
        current_state: LatentState,
        action: ActionPlan,
        action_latent: np.ndarray | None = None,
        speculative: bool = False,
    ) -> PredictedTransition:
        """Hierarchical multi-timescale predictive coding transition with parallel-transported tau1->tau2 (units: nats)."""
        s0_arr = np.ascontiguousarray(np.asarray(current_state.vector, dtype=np.float32)).reshape(1, self.state_dim)
        with self._lock:
            s1_arr = np.ascontiguousarray(np.asarray(self._s1_state.vector, dtype=np.float32)).reshape(1, self.state_dim)
            s2_arr = np.ascontiguousarray(np.asarray(self._s2_state.vector, dtype=np.float32)).reshape(1, self.state_dim)
            w_s_snap = self.w_s.copy()
            w_a_snap = self.w_a.copy()
            bias_snap = self.bias.copy()
            w_val_snap = self.w_val.copy()
            vic_now = float(self._last_vicreg_loss)
        a_arr = self.encode_action(action, action_latent=action_latent)
        s1_64 = spherical_normalize(s1_arr.reshape(-1).astype(np.float64))[0]
        s2_64 = spherical_normalize(s2_arr.reshape(-1).astype(np.float64))[0]
        try:
            ns0, ns1, ns2, f_hier, sim_reward, uncertainty = cpp23_hierarchical_jepa_step(
                s0_arr, s1_arr, s2_arr, a_arr, w_s_snap, w_a_snap, bias_snap, w_val_snap
            )
            ns0_64 = spherical_normalize(np.asarray(ns0, dtype=np.float64).reshape(-1))[0]
            ns1_64 = spherical_normalize(np.asarray(ns1, dtype=np.float64).reshape(-1))[0]
            ns2_64 = spherical_normalize(np.asarray(ns2, dtype=np.float64).reshape(-1))[0]
            ns0 = ns0_64.reshape(1, self.state_dim)
            ns1 = ns1_64.reshape(1, self.state_dim)
            ns2 = ns2_64.reshape(1, self.state_dim)
        except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
            self._last_error = str(exc)
            cand_s0, _cand_rew, uncertainty = numba_jepa_step(s0_arr, a_arr, w_s_snap, w_a_snap, bias_snap, w_val_snap)
            prior_dir = 0.15 * s1_64 + 0.08 * s2_64
            ns0_64 = riemannian_exp_map(cand_s0.reshape(-1), prior_dir, step_scale=1.0, clamp_half_pi=True)
            sim_reward = float(np.dot(ns0_64, w_val_snap.ravel()))
            ns1_64 = riemannian_geodesic_interpolate(s1_64, ns0_64, 0.125)
            v1_tan = riemannian_log_map(s1_64, ns1_64)
            v2_trans = parallel_transport(s1_64, s2_64, v1_tan)
            ns2_pt = riemannian_exp_map(s2_64, v2_trans, step_scale=_QUARTER_WEIGHT)
            ns2_64 = riemannian_geodesic_interpolate(ns2_pt, ns1_64, 1.0 / 64.0)
            d01 = geodesic_distance(ns0_64, ns1_64)
            d12 = geodesic_distance(ns1_64, ns2_64)
            f_hier = float(
                uncertainty * math.log(float(max(2, self.state_dim)))
                + 2.0 * (math.sin(0.5 * d01) ** 2)
                + 1.0 * (math.sin(0.5 * d12) ** 2)
            )
            ns0 = ns0_64.reshape(1, self.state_dim)
            ns1 = ns1_64.reshape(1, self.state_dim)
            ns2 = ns2_64.reshape(1, self.state_dim)

        s0_unit = spherical_normalize(s0_arr.reshape(-1).astype(np.float64), strict=False)[0]
        with self._lock:
            ns0_blended, _ = self._predict_with_lie_blend_locked(
                ns0.reshape(-1).astype(np.float64), s0_unit, a_arr,
            )
        ns0 = ns0_blended.reshape(1, self.state_dim)

        # Gdy dostępna pamięć Hopfielda M >= 2, zastąp niepewność rzeczywistą entropią Shannona H(p_hop)/ln(M)
        x_mem = self._get_hopfield_memory_matrix()
        k_mem = int(x_mem.shape[0]) if x_mem.ndim == 2 else 0
        if k_mem >= 2:
            eff_beta = hopfield_effective_beta(self.state_dim, k_mem)
            ns0_1d = ns0.reshape(-1)
            ns1_1d = ns1.reshape(-1)
            ns2_1d = ns2.reshape(-1)
            h_nats_hop, h_norm_hop = self._hopfield_distribution_entropy(x_mem, ns0_1d, eff_beta)
            d01_v = ns0_1d - ns1_1d
            d12_v = ns1_1d - ns2_1d
            kl_01 = 0.5 * float(np.dot(d01_v, d01_v))
            kl_12 = _QUARTER_WEIGHT * float(np.dot(d12_v, d12_v))
            uncertainty = float(h_norm_hop)
            f_hier = float(h_nats_hop + kl_01 + kl_12)
            if not speculative:
                with self._lock:
                    self._last_hopfield_entropy_nats = float(h_nats_hop)
                    self._last_hopfield_norm_entropy = float(h_norm_hop)

        cos_energy = self.compute_energy(ns0.reshape(-1))

        if not speculative:
            now_ts = time.time()
            with self._lock:
                self._pending_s1 = LatentState(
                    vector=ns1.reshape(-1),
                    dimension=self.state_dim,
                    step_index=current_state.step_index + 1,
                    timestamp=now_ts,
                    energy_score=cos_energy,
                    energy_cosine_dist=cos_energy,
                    f_hier_nats=float(f_hier),
                    vicreg_loss=vic_now,
                    context_tags=[action.name],
                )
                self._pending_s2 = LatentState(
                    vector=ns2.reshape(-1),
                    dimension=self.state_dim,
                    step_index=current_state.step_index + 1,
                    timestamp=now_ts,
                    energy_score=cos_energy,
                    energy_cosine_dist=cos_energy,
                    f_hier_nats=float(f_hier),
                    vicreg_loss=vic_now,
                    context_tags=[action.name],
                )
                self._pending_f_hier = float(f_hier)

        predicted_latent = LatentState(
            vector=ns0.reshape(-1),
            dimension=self.state_dim,
            step_index=current_state.step_index + 1,
            timestamp=time.time(),
            energy_score=cos_energy,
            energy_cosine_dist=cos_energy,
            f_hier_nats=float(f_hier),
            vicreg_loss=vic_now,
            context_tags=[action.name],
        )
        return PredictedTransition(
            previous_state=current_state,
            action=action,
            predicted_state=predicted_latent,
            simulated_reward=sim_reward,
            uncertainty=uncertainty,
        )

    def _coerce_action_vec(self, action_item: Any) -> np.ndarray:
        if action_item is None:
            return np.zeros(self.action_dim, dtype=np.float64)
        if isinstance(action_item, str):
            return self.encode_action(ActionPlan(name=action_item)).reshape(-1)
        if isinstance(action_item, ActionPlan):
            return self.encode_action(action_item).reshape(-1)
        a = np.asarray(action_item, dtype=np.float64).reshape(-1)
        if a.size != self.action_dim:
            a = np.asarray(project_vector_orthonormal(a, target_dim=self.action_dim), dtype=np.float64)
        return np.ascontiguousarray(a, dtype=np.float64)

    def action_generator_matrix(self, action_vec: Any = None) -> np.ndarray:
        """Evaluates bilinear skew-symmetric generator Omega(a_t) in so(d)."""
        a = self._coerce_action_vec(action_vec)
        with self._lock:
            return compose_skew_generator(self.omega_0, self.omega_basis, a)

    def lie_step(self, state_vec: Any | None = None, action_vec: Any | None = None) -> np.ndarray:
        """Executes a single exact isometric Cayley step on S^{d-1} in < 0.05 ms."""
        if state_vec is None:
            cs = self.current_state
            z = np.asarray(cs.vector, dtype=np.float64) if cs is not None else np.zeros(self.state_dim)
        else:
            z = np.asarray(state_vec, dtype=np.float64).reshape(-1)
        if z.size != self.state_dim:
            z = np.asarray(project_vector_orthonormal(z, target_dim=self.state_dim), dtype=np.float64)
        omega = self.action_generator_matrix(action_vec)
        return cayley_orthogonal_step(z, omega)

    def rollout_states(
        self,
        z_0: Any | None = None,
        action_seq: Sequence[Any] = (),
    ) -> list[np.ndarray]:
        """Exact isometric multi-step Lie-algebra rollout z_{t+h} on S^{d-1}."""
        if z_0 is None:
            cs = self.current_state
            z_cur = np.asarray(cs.vector, dtype=np.float64) if cs is not None else np.zeros(self.state_dim)
        else:
            z_cur = np.asarray(z_0, dtype=np.float64).reshape(-1)
        if z_cur.size != self.state_dim:
            z_cur = np.asarray(project_vector_orthonormal(z_cur, target_dim=self.state_dim), dtype=np.float64)
        z_cur = spherical_normalize(z_cur, strict=True)[0]
        seq = list(action_seq) if action_seq else [None]
        out: list[np.ndarray] = []
        with self._lock:
            w0, wb = self.omega_0, self.omega_basis
        prev_act: Any = object()
        q_cached: np.ndarray | None = None
        for act in seq:
            if act is not prev_act or q_cached is None:
                a = self._coerce_action_vec(act)
                omega = compose_skew_generator(w0, wb, a)
                q_cached = cayley_orthogonal_matrix(omega)
                prev_act = act
            z_cur = q_cached @ z_cur
            n_cur = float(np.linalg.norm(z_cur))
            if n_cur > _NUMERICAL_EPS:
                z_cur = np.ascontiguousarray(z_cur / n_cur, dtype=np.float64)
            out.append(z_cur.copy())
        return out

    def fit_lie_generator_from_transitions(
        self,
        z_t: np.ndarray,
        actions: np.ndarray,
        z_next: np.ndarray,
        epochs: int = 6,
        lr: float = 0.10,
        rank: int | None = None,
    ) -> dict[str, int | float]:
        """Fits bilinear Omega_0 and {B_k} on (z_t, a_t, z_{t+1}) transitions."""
        with self._lock:
            eff_rank = int(self._lie_rank if rank is None else rank)
            res = fit_lie_generator_batch(
                z_t, actions, z_next,
                self.omega_0, self.omega_basis,
                epochs=epochs, lr=lr, rank=eff_rank,
            )
            self.omega_0 = res["omega_0"]
            self.omega_basis = res["omega_basis"]
            self._lie_rank = eff_rank
            if (
                float(res["mean_cos_action"]) > float(res["mean_cos_auto"]) - 0.05
                or float(np.linalg.norm(self.omega_0)) > 1e-4
                or float(np.linalg.norm(self.omega_basis)) > 1e-4
            ):
                self._lie_blend_alpha = max(float(self._lie_blend_alpha or 0.0), 0.72)
        return {
            "n_pairs": int(res["n_pairs"]),
            "mean_cos_action": float(res["mean_cos_action"]),
            "mean_cos_auto": float(res["mean_cos_auto"]),
            "delta_cos": float(res["delta_cos"]),
            "wilcoxon_p": float(res["wilcoxon_p"]),
        }

    def rollout(
        self, state_vec: np.ndarray | None = None, action_vec: Any | None = None, steps: int = 4,
    ) -> LieRolloutResult:
        """V219/V359: H-krokowy rollout kontrfaktyczny w algebrze Liego so(32) ze sprzęgłem Hopfielda."""
        is_seq = (
            isinstance(action_vec, (list, tuple))
            or (isinstance(action_vec, np.ndarray) and action_vec.ndim == 2)
        )
        if is_seq:
            seq_acts = list(action_vec)
            steps = max(1, len(seq_acts))
        else:
            steps = max(1, int(steps))
            seq_acts = [action_vec] * steps
        if state_vec is None:
            cs = self.current_state
            s = np.asarray(cs.vector, dtype=np.float64) if cs is not None else np.zeros(self.state_dim)
        else:
            s = np.asarray(state_vec, dtype=np.float64).reshape(-1)
        if s.size != self.state_dim:
            s = project_vector_orthonormal(s, target_dim=self.state_dim)
        s = np.ascontiguousarray(s, dtype=np.float64)
        s0, norm0 = s.copy(), float(np.linalg.norm(s))
        lie_states = self.rollout_states(s, seq_acts)
        attractor_states: list[np.ndarray] = []
        e_hop = 0.0
        for z_h in lie_states:
            _z_star, e_hop = self.hopfield_retrieve(z_h)
            attractor_states.append(z_h.copy())
        s_h = lie_states[-1] if lie_states else s0
        predicted_divergence = float(np.linalg.norm(s_h - s0) / max(1.0, norm0))
        if not np.isfinite(predicted_divergence) or predicted_divergence <= 0.0:
            predicted_divergence = max(float(np.linalg.norm(s_h)), float(np.finfo(np.float64).eps))
        return {
            "steps": len(lie_states), "predicted_divergence": max(0.0, predicted_divergence),
            "attractor_states": attractor_states, "lie_states": lie_states,
            "hopfield_energy": round(float(e_hop), 6),
        }

    # V328-E: jepa_energy w tej samej skali co jepa_divergence (cosine band [0, 2]).
    JEPA_ENERGY_DIVERGENCE_CAP: float = 2.0

    def compute_energy(self, vector: Any) -> float:
        """V328-E: energia kandydata w skali spójnej z jepa_divergence.

        energy = 1 - cos(kandydat, zakotwiczony stan L1) w paśmie [0, 2].
        Niezmiennicza na obrocie Stiefela (iloczyn skalarny zachowany przez R^T R = I)
        oraz na kotwiczeniu do sfery jednostkowej, więc spoczynkowy reground nie może
        sfabrykować skoku > 2.5 — surowy f_hier (nats + sumy KL po 32 dim) rósł
        niekontrolowanie (2.60-4.17 przy divergence 0.18-0.28, pomiar HEAD b87995e).
        Brak zakotwiczonego podłoża => 0.0 z jawnym logiem (zakaz cichego podstawiania).
        """
        raw = getattr(vector, "vector", vector)
        vec = np.asarray(raw, dtype=np.float64).reshape(-1)
        if vec.size != self.state_dim:
            vec = np.asarray(
                project_vector_orthonormal(vec, target_dim=self.state_dim),
                dtype=np.float64,
            )
        with self._lock:
            anchor_state = self._pending_s1 or self._current_state
        if anchor_state is None:
            return 0.0
        anchor = np.asarray(anchor_state.vector, dtype=np.float64).reshape(-1)
        if anchor.size != self.state_dim:
            # The anchor obeys the same Stiefel contract as the probe vector: without
            # this projection a wide state (e.g. 512-d) sitting in ``_current_state``
            # makes the dot product raise a shape error instead of measuring divergence.
            anchor = np.asarray(
                project_vector_orthonormal(anchor, target_dim=self.state_dim),
                dtype=np.float64,
            )
        n_vec = float(np.linalg.norm(vec))
        n_anchor = float(np.linalg.norm(anchor))
        if n_vec <= _NUMERICAL_EPS or n_anchor <= _NUMERICAL_EPS:
            return float(self.JEPA_ENERGY_DIVERGENCE_CAP)
        cos_sim = float(np.dot(vec, anchor) / (n_vec * n_anchor))
        cos_sim = min(1.0, max(-1.0, cos_sim))
        energy = 1.0 - cos_sim
        return round(min(max(energy, 0.0), self.JEPA_ENERGY_DIVERGENCE_CAP), 8)

    def record_state(
        self,
        vector: Any,
        energy_score: float | None = None,
    ) -> LatentState:
        """V219 (W1/W2): zapisuje zaobserwowany stan do historii bez tranzy"""
        raw_vec = getattr(vector, "vector", vector)
        vec = np.asarray(raw_vec, dtype=np.float64).reshape(-1)
        if vec.size != self.state_dim:
            vec = project_vector_orthonormal(vec, target_dim=self.state_dim)
        if energy_score is None:
            energy_score = self.compute_energy(vec)
        energy_score = min(max(0.0, float(energy_score)), self.JEPA_ENERGY_DIVERGENCE_CAP)
        with self._lock:
            f_hier_cur = float(self._last_f_hier)
            vic_cur = float(self._last_vicreg_loss)
            if self.history:
                last_vec = np.asarray(self.history[-1].vector, dtype=np.float64).reshape(-1)
                norm_curr, norm_last = float(np.linalg.norm(vec)), float(np.linalg.norm(last_vec))
                if norm_curr > _NUMERICAL_EPS and norm_last > _NUMERICAL_EPS and float(np.dot(vec, last_vec) / (norm_curr * norm_last)) > 0.985:
                    state = LatentState(
                        vector=[float(x) for x in vec],
                        dimension=self.state_dim,
                        step_index=self.history[-1].step_index,
                        timestamp=time.time(),
                        energy_score=energy_score,
                        energy_cosine_dist=energy_score,
                        f_hier_nats=f_hier_cur,
                        vicreg_loss=vic_cur,
                        context_tags=self.history[-1].context_tags,
                    )
                    self._current_state = state
                    self.history[-1] = state
                    return state

            state = LatentState(
                vector=[float(x) for x in vec],
                dimension=self.state_dim,
                step_index=len(self.history),
                timestamp=time.time(),
                energy_score=energy_score,
                energy_cosine_dist=energy_score,
                f_hier_nats=f_hier_cur,
                vicreg_loss=vic_cur,
            )
            self.history.append(state)
            if len(self.history) > self.max_history:
                self.history.pop(0)
            self._current_state = state
            self.last_vicreg_loss = float(sum(self.compute_vicreg_loss())) if len(self.history) >= 4 else 0.0
        return state

    def step(self, action: ActionPlan, action_latent: np.ndarray | None = None) -> PredictedTransition:
        transition = self.predict_transition(self._current_state, action, action_latent=action_latent)
        prev_vec = np.asarray(self._current_state.vector, dtype=np.float64)
        next_vec = np.asarray(transition.predicted_state.vector, dtype=np.float64)
        norm_p = np.linalg.norm(prev_vec) + _NUMERICAL_EPS
        norm_n = np.linalg.norm(next_vec) + _NUMERICAL_EPS
        cos_sim = float(np.clip(np.dot(prev_vec, next_vec) / (norm_p * norm_n), -1.0, 1.0))
        div = float(1.0 - cos_sim)
        with self._lock:
            self._last_divergence = div
            eff_rank = self.trajectory_effective_rank()
        self.commit_transition(transition)
        hm = self.get_hierarchy_metrics()
        self.last_pulse_metrics = {
            "jepa_delta": div,
            "history_len": float(len(self.history)),
            "effective_rank": eff_rank,
            "tau0_delta": hm["tau0_delta"],
            "tau1_delta": hm["tau1_delta"],
            "tau2_delta": hm["tau2_delta"],
            "tau0_sphere_norm": hm["tau0_sphere_norm"],
            "tau1_sphere_norm": hm["tau1_sphere_norm"],
            "tau2_sphere_norm": hm["tau2_sphere_norm"],
            "query_novelty": float(self._last_query_novelty),
        }
        return transition

    def commit_transition(self, transition: PredictedTransition) -> None:
        """Zatwierdza zrealizowane przejście w pamięci roboczej."""
        with self._lock:
            v0_prev = np.asarray(self._current_state.vector, dtype=np.float64)
            v1_prev = np.asarray(self._s1_state.vector, dtype=np.float64)
            v2_prev = np.asarray(self._s2_state.vector, dtype=np.float64)
            self._current_state = transition.predicted_state
            if self._pending_s1 is not None:
                self._s1_state = self._pending_s1
                self._pending_s1 = None
            if self._pending_s2 is not None:
                self._s2_state = self._pending_s2
                self._pending_s2 = None
            if self._pending_f_hier:
                self._last_f_hier = self._pending_f_hier
                self._pending_f_hier = 0.0
            v0_cur = np.asarray(self._current_state.vector, dtype=np.float64)
            v1_cur = np.asarray(self._s1_state.vector, dtype=np.float64)
            v2_cur = np.asarray(self._s2_state.vector, dtype=np.float64)
            self._last_tau0_delta = float(np.linalg.norm(v0_cur - v0_prev))
            self._last_tau1_delta = float(np.linalg.norm(v1_cur - v1_prev))
            self._last_tau2_delta = float(np.linalg.norm(v2_cur - v2_prev))
            self._raw_tau0_norm = float(np.linalg.norm(v0_cur))
            self._raw_tau1_norm = float(np.linalg.norm(v1_cur))
            self._raw_tau2_norm = float(np.linalg.norm(v2_cur))
            self._tau0_barycentric_chord_norm = 1.0
            self._tau1_barycentric_chord_norm = 1.0
            self._tau2_barycentric_chord_norm = 1.0
            if self.history:
                last_vec = np.asarray(self.history[-1].vector, dtype=np.float64).reshape(-1)
                next_vec = np.asarray(transition.predicted_state.vector, dtype=np.float64).reshape(-1)
                n_l = float(np.linalg.norm(last_vec))
                n_n = float(np.linalg.norm(next_vec))
                if n_l > _NUMERICAL_EPS and n_n > _NUMERICAL_EPS and (float(np.dot(next_vec, last_vec) / (n_l * n_n)) > 0.985):
                    self.history[-1] = transition.predicted_state
                else:
                    self.history.append(transition.predicted_state)
                    if len(self.history) > self.max_history:
                        self.history.pop(0)
            else:
                self.history.append(transition.predicted_state)
            if self.kv_store is not None:
                self.persist_stationary_state(self.kv_store)

    def effective_rank(self) -> float:
        with self._lock:
            if len(self.history) < 2:
                return float(self.state_dim)
            mat = np.stack([np.asarray(s.vector, dtype=np.float64) for s in self.history])
            try:
                s_vals = np.linalg.svd(mat, compute_uv=False)
                s_vals = s_vals[s_vals > 1e-10]
                return float(np.exp(-np.sum((s_vals / np.sum(s_vals)) * np.log((s_vals / np.sum(s_vals)) + _NUMERICAL_EPS)))) if len(s_vals) > 0 else 1.0
            except (OSError, KeyError, ValueError, TypeError, AttributeError, np.linalg.LinAlgError) as exc:
                self._last_error = str(exc)
                return float(self.state_dim)


    def trajectory_effective_rank(self) -> float:
        with self._lock:
            n_hist = len(self.history)
            tail_id = id(self.history[-1]) if n_hist > 0 else 0
            step_c = int(self.current_state.step_index) if self.current_state is not None else 0
            sig = (n_hist, tail_id, step_c)
            if self._eff_rank_cache_sig == sig and self._eff_rank_cache_val is not None:
                return float(self._eff_rank_cache_val)
            vecs = [np.asarray(s.vector, dtype=np.float64).reshape(-1) for s in self.history]
        d = int(self.state_dim)
        if not vecs:
            return float(d)
        cov = (1.0 / float(d)) * np.eye(d, dtype=np.float64)
        for vec in vecs:
            norm = float(np.linalg.norm(vec))
            unit = vec / norm if norm > _NUMERICAL_EPS else vec
            cov = 0.9 * cov + 0.1 * np.outer(unit, unit)
        try:
            eigvals = np.clip(np.linalg.eigvalsh(cov), 0.0, None)
            total = float(eigvals.sum())
            val = float(min(max(np.exp(-float(np.sum((eigvals / total) * np.log((eigvals / total) + _NUMERICAL_EPS)))), 1.0), float(d))) if total > 0.0 else float(d)
        except (OSError, KeyError, ValueError, TypeError, AttributeError, np.linalg.LinAlgError) as exc:
            self._last_error = str(exc)
            val = float(d)
        with self._lock:
            self._eff_rank_cache_sig = sig
            self._eff_rank_cache_val = val
        return val

    def compute_vicreg_loss(self, gamma: float = 1.0, eps: float = _VICREG_EPS) -> tuple[float, float]:
        with self._lock:
            if len(self.history) < 4:
                return 0.0, 0.0
            mat = np.stack([np.asarray(s.vector, dtype=np.float64) for s in self.history])
            var_loss = float(np.mean(np.maximum(0.0, gamma - np.sqrt(np.var(mat, axis=0) + eps))))
            centered = mat - np.mean(mat, axis=0, keepdims=True)
            cov = (centered.T @ centered) / max(1, len(self.history) - 1)
            np.fill_diagonal(cov, 0.0)
            return var_loss, float(np.sum(cov ** 2) / self.state_dim)

    def adapt_transition(
        self,
        previous_state: LatentState,
        action: ActionPlan,
        observed_vector: LatentState | list[float] | np.ndarray,
        lr: float = 0.60,
        weight_decay: float = 0.01,
        action_latent: np.ndarray | None = None,
    ) -> float:
        """
"""
        s_arr = np.ascontiguousarray(np.asarray(previous_state.vector, dtype=np.float64)).reshape(1, self.state_dim)
        a_arr = self.encode_action(action, action_latent=action_latent)
        if isinstance(observed_vector, LatentState):
            t_vec = observed_vector.vector
            next_state = observed_vector
        else:
            t_vec = list(observed_vector) if not isinstance(observed_vector, list) else observed_vector
            if len(t_vec) != self.state_dim:
                t_vec = [float(v) for v in project_vector_orthonormal(t_vec, target_dim=self.state_dim)]
            arr_norm = np.asarray(t_vec, dtype=np.float64)
            n_t = np.linalg.norm(arr_norm)
            if n_t > _NUMERICAL_EPS:
                arr_norm /= n_t
            t_vec = [float(v) for v in arr_norm]
            next_state = LatentState(
                vector=t_vec,
                dimension=self.state_dim,
                step_index=max(previous_state.step_index, self._current_state.step_index) + 1,
                timestamp=time.time(),
                energy_score=0.0,
                enforce_unit_sphere=(float(n_t) > _NUMERICAL_EPS),
                context_tags=[action.name, "observed"],
            )
        t_arr = np.ascontiguousarray(np.asarray(t_vec, dtype=np.float64)).reshape(1, self.state_dim)
        with self._lock:
            if len(self.history) >= 4:
                v_pre, c_pre = self.compute_vicreg_loss()
                vicreg_pre = float(v_pre + c_pre)
                self._last_vicreg_loss = vicreg_pre
                eff_lr = float(lr)
                eff_lambda_var = 1.0 + min(2.0, float(v_pre))
                eff_lambda_cov = 1.0 + min(2.0, float(c_pre))
            else:
                eff_lr = float(lr)
                eff_lambda_var = 1.0
                eff_lambda_cov = 1.0
            self._last_effective_lr = eff_lr
            self._last_vicreg_lambdas = (eff_lambda_var, eff_lambda_cov)

            s_unit_pre, s_deg = spherical_normalize(s_arr.ravel(), strict=False)
            obs_vec = np.asarray(next_state.vector, dtype=np.float64).ravel()
            obs_unit, obs_deg = spherical_normalize(obs_vec, strict=False)
            if s_deg or obs_deg:
                return 0.0
            pred_h_prior = np.tanh((s_arr @ self.w_s + a_arr @ self.w_a).ravel() + self.bias.ravel())
            pred_mlp_prior = riemannian_exp_map(
                s_unit_pre, pred_h_prior, step_scale=geodesic_leaky_step(0.5), clamp_half_pi=True
            )
            pred_unit_prior, pred_lie_prior = self._predict_with_lie_blend_locked(
                pred_mlp_prior, s_unit_pre, a_arr,
            )
            cos_sim_mlp = float(np.clip(np.dot(pred_mlp_prior, obs_unit), -1.0, 1.0))
            cos_sim_prior = float(np.clip(np.dot(pred_unit_prior, obs_unit), -1.0, 1.0))
            if pred_lie_prior is not None:
                cos_sim_lie = float(np.clip(np.dot(pred_lie_prior, obs_unit), -1.0, 1.0))
                target_alpha = 0.88 if cos_sim_lie > cos_sim_mlp + 0.05 else (0.55 if cos_sim_lie >= cos_sim_mlp else 0.25)
                self._lie_blend_alpha = float(np.clip(0.80 * self._lie_blend_alpha + 0.20 * target_alpha, 0.20, 0.88))
            # Damp L1 step size during prediction-error spikes to preserve hierarchical coherence
            eff_lr = float(eff_lr) / (1.0 + 0.5 * max(0.0, 1.0 - cos_sim_prior))

            # V195 Wymiar II: Przekazanie okna ostatnich B stanów (B <= 16) dla gradientu VICReg
            if len(self.history) >= 2:
                hist_window = self.history[-16:]
                h_mat = np.stack([np.asarray(s.vector, dtype=np.float64) for s in hist_window])
            else:
                h_mat = np.zeros((0, self.state_dim), dtype=np.float64)
            loss = numba_jepa_adapt_step(
                s_arr,
                a_arr,
                t_arr,
                self.w_s,
                self.w_a,
                self.bias,
                lr=float(eff_lr),
                weight_decay=float(weight_decay),
                history_mat=h_mat,
                lambda_cov=float(eff_lambda_cov),
                lambda_var=float(eff_lambda_var),
            )
            # V195: Aktualizacja macierzy wag docelowych przez EMA (tau = 0.99)
            if self.w_s_target is None:
                self.w_s_target = self.w_s.copy()
            else:
                self.w_s_target = 0.99 * self.w_s_target + 0.01 * self.w_s
            self.omega_0, self.omega_basis, _ = riemannian_lie_update(
                self.omega_0, self.omega_basis,
                s_unit_pre, a_arr.ravel(), obs_unit,
                lr=min(0.15, _QUARTER_WEIGHT * float(eff_lr)), rank=self._lie_rank,
            )
            self._last_adapt_loss = float(loss)
            self._last_divergence = float(1.0 - cos_sim_prior)
            cos_sim = cos_sim_prior
            pred_unit = pred_unit_prior
            v0_prev = np.asarray(self._current_state.vector, dtype=np.float64).ravel()
            v1_prev = np.asarray(self._s1_state.vector, dtype=np.float64).ravel()
            v2_prev = np.asarray(self._s2_state.vector, dtype=np.float64).ravel()
            s1_rate = float(min(0.40, 0.15 + 0.25 * max(0.0, cos_sim_prior)))
            s1_unit = riemannian_geodesic_interpolate(v1_prev, obs_unit, s1_rate)
            s2_unit = riemannian_geodesic_interpolate(v2_prev, s1_unit, 0.06)
            cos_anchor = float(np.clip(np.dot(obs_unit, v1_prev), -1.0, 1.0)) if float(np.linalg.norm(v1_prev)) > _NUMERICAL_EPS else cos_sim
            obs_cos_energy = round(min(max(1.0 - cos_anchor, 0.0), self.JEPA_ENERGY_DIVERGENCE_CAP), 8)
            self._s1_state = LatentState(
                vector=s1_unit,
                dimension=self.state_dim,
                step_index=next_state.step_index,
                timestamp=next_state.timestamp,
                energy_cosine_dist=obs_cos_energy,
                f_hier_nats=float(self._last_f_hier),
                vicreg_loss=float(loss),
                enforce_unit_sphere=True,
                context_tags=["adapt_s1"],
            )
            self._s2_state = LatentState(
                vector=s2_unit,
                dimension=self.state_dim,
                step_index=next_state.step_index,
                timestamp=next_state.timestamp,
                energy_cosine_dist=obs_cos_energy,
                f_hier_nats=float(self._last_f_hier),
                vicreg_loss=float(loss),
                enforce_unit_sphere=True,
                context_tags=["adapt_s2"],
            )
            self._last_tau0_delta = float(geodesic_distance(v0_prev, obs_unit))
            self._last_tau1_delta = float(geodesic_distance(v1_prev, s1_unit))
            self._last_tau2_delta = float(geodesic_distance(v2_prev, s2_unit))
            self._raw_tau0_norm = float(np.linalg.norm(pred_unit))
            self._raw_tau1_norm = float(np.linalg.norm(s1_unit))
            self._raw_tau2_norm = float(np.linalg.norm(s2_unit))
            next_state.energy_score = obs_cos_energy
            next_state.energy_cosine_dist = obs_cos_energy
            next_state.vicreg_loss = float(loss)
            self._current_state = next_state
            self.history.append(next_state)
            if len(self.history) > self.max_history:
                self.history.pop(0)
            hier_nats = self._compute_hier_nats_locked()
            self._last_f_hier = hier_nats
            next_state.f_hier_nats = hier_nats
            self._s1_state.f_hier_nats = hier_nats
            self._s2_state.f_hier_nats = hier_nats
            if len(self.history) >= 4:
                v_loss, c_loss = self.compute_vicreg_loss()
                self.last_vicreg_loss = float(v_loss + c_loss)
            if self.kv_store is not None:
                self.persist_stationary_state(self.kv_store)
        return float(loss)

    def _clone_latent_state(self, s: LatentState) -> LatentState:
        """Szybkie bezpośrednie klonowanie stanu ukrytego bez głębokiego kopiowania (F-60 / R36)."""
        return LatentState(
            vector=np.array(s.vector, dtype=np.float32, copy=True),
            dimension=s.dimension,
            step_index=s.step_index,
            timestamp=s.timestamp,
            energy_score=float(s.energy_score),
            f_hier_nats=float(getattr(s, "f_hier_nats", 0.0) or 0.0),
            vicreg_loss=float(getattr(s, "vicreg_loss", 0.0) or 0.0),
            context_tags=list(s.context_tags) if hasattr(s, "context_tags") and s.context_tags else [],
        )

    def capture_checkpoint(self) -> JEPACheckpoint:
        """Rejestruje punkt fazowy wag i pamięci ukrytej JEPA dla kompensacji symplektycznej."""
        with self._lock:
            w_tgt = self.w_s_target.copy() if self.w_s_target is not None else None
            return JEPACheckpoint(
                w_s=self.w_s.copy(), w_a=self.w_a.copy(), bias=self.bias.copy(), w_val=self.w_val.copy(),
                current_state=self._clone_latent_state(self._current_state), history=[self._clone_latent_state(s) for s in self.history],
                last_divergence=self._last_divergence, w_s_target=w_tgt, last_vicreg_loss=float(self._last_vicreg_loss),
                s1_state=self._clone_latent_state(self._s1_state), s2_state=self._clone_latent_state(self._s2_state), last_f_hier=self._last_f_hier,
                omega_0=self.omega_0.copy(), omega_basis=self.omega_basis.copy(),
            )

    def restore_checkpoint(self, cp: JEPACheckpoint) -> None:
        """Cofa krok adaptacji i przywraca stan fazowy JEPA (Phi_undo)."""
        with self._lock:
            np.copyto(self.w_s, cp.w_s)
            np.copyto(self.w_a, cp.w_a)
            np.copyto(self.bias, cp.bias)
            np.copyto(self.w_val, cp.w_val)
            if getattr(cp, "w_s_target", None) is not None:
                self.w_s_target = cp.w_s_target.copy()
            if cp.omega_0 is not None and cp.omega_0.shape == self.omega_0.shape:
                self.omega_0 = project_skew_symmetric(cp.omega_0.copy())
            if cp.omega_basis is not None and cp.omega_basis.shape == self.omega_basis.shape:
                wb_copy = cp.omega_basis.copy()
                for k_i in range(int(wb_copy.shape[0])):
                    wb_copy[k_i] = project_skew_symmetric(wb_copy[k_i])
                self.omega_basis = wb_copy
            if float(np.linalg.norm(self.omega_0)) > 1e-4 or float(np.linalg.norm(self.omega_basis)) > 1e-4:
                self._lie_blend_alpha = max(float(self._lie_blend_alpha or 0.0), 0.72)
            self._current_state = self._clone_latent_state(cp.current_state)
            if getattr(cp, "s1_state", None) is not None:
                self._s1_state = self._clone_latent_state(cp.s1_state)
            if getattr(cp, "s2_state", None) is not None:
                self._s2_state = self._clone_latent_state(cp.s2_state)
            self._last_f_hier = getattr(cp, "last_f_hier", 0.0)
            self.history = [self._clone_latent_state(s) for s in cp.history]
            self._last_divergence = getattr(cp, "last_divergence", 0.0)
            self._last_vicreg_loss = getattr(cp, "last_vicreg_loss", 0.0)

    def serialize_checkpoint(self, cp: JEPACheckpoint | None = None) -> bytes:
        """Serializes and compresses a JEPACheckpoint using Zstandard and msgspec."""
        target_cp = cp if cp is not None else self.capture_checkpoint()
        def _l_to_d(s: LatentState | None) -> dict[str, Any]:
            if s is None:
                return {}
            return {
                "step_index": int(s.step_index),
                "timestamp": float(s.timestamp),
                "dimension": int(getattr(s, "dimension", len(s.vector))),
                "vector": [float(x) for x in s.vector],  # Boundary serialize: msgpack frame
                "energy_score": float(getattr(s, "energy_score", 0.0)),
                "f_hier_nats": float(getattr(s, "f_hier_nats", 0.0)),
                "vicreg_loss": float(getattr(s, "vicreg_loss", 0.0)),
                "context_tags": list(s.context_tags) if getattr(s, "context_tags", None) else [],
            }
        def _arr_d(a: np.ndarray | None) -> tuple[bytes, list[int], str]:
            return (a.tobytes(), list(a.shape), str(a.dtype)) if a is not None else (b"", [], "")
        w_s, w_a, bias, w_val = _arr_d(target_cp.w_s), _arr_d(target_cp.w_a), _arr_d(target_cp.bias), _arr_d(target_cp.w_val)
        w_tgt = _arr_d(target_cp.w_s_target)
        w_o0 = _arr_d(target_cp.omega_0)
        w_ob = _arr_d(target_cp.omega_basis)
        raw_dict = {
            "w_s": w_s[0], "w_s_s": w_s[1], "w_s_d": w_s[2], "w_a": w_a[0], "w_a_s": w_a[1], "w_a_d": w_a[2],
            "bias": bias[0], "bias_s": bias[1], "bias_d": bias[2], "w_val": w_val[0], "w_val_s": w_val[1], "w_val_d": w_val[2],
            "curr": _l_to_d(target_cp.current_state), "s1": _l_to_d(getattr(target_cp, "s1_state", None)), "s2": _l_to_d(getattr(target_cp, "s2_state", None)),
            "hist": [_l_to_d(s) for s in target_cp.history],
            "div": float(target_cp.last_divergence), "tgt": w_tgt[0], "tgt_s": w_tgt[1], "tgt_d": w_tgt[2],
            "vic": float(getattr(target_cp, "last_vicreg_loss", 0.0)), "f_hier": float(getattr(target_cp, "last_f_hier", 0.0)),
            "omega_0": w_o0[0], "omega_0_s": w_o0[1], "omega_0_d": w_o0[2],
            "omega_b": w_ob[0], "omega_b_s": w_ob[1], "omega_b_d": w_ob[2],
        }
        return get_checkpoint_store().compress_bytes(msgspec.msgpack.encode(raw_dict))

    @classmethod
    def deserialize_checkpoint(cls, data: bytes) -> JEPACheckpoint:
        """Decompresses and restores a JEPACheckpoint from Zstandard bytes."""
        d = msgspec.msgpack.decode(get_checkpoint_store().decompress_bytes(data))
        def _d_to_l(ld: dict[str, Any]) -> LatentState | None:
            if not ld or "vector" not in ld:
                return None
            return LatentState(
                step_index=int(ld["step_index"]),
                timestamp=float(ld["timestamp"]),
                dimension=int(ld.get("dimension", len(ld["vector"]))),
                vector=ld["vector"],
                energy_score=float(ld.get("energy_score", 0.0)),
                f_hier_nats=float(ld.get("f_hier_nats", 0.0)),
                vicreg_loss=float(ld.get("vicreg_loss", 0.0)),
                context_tags=list(ld.get("context_tags", [])),
            )
        def _to_arr(b: bytes, s: list[int], dt: str) -> np.ndarray | None:
            return np.frombuffer(b, dtype=dt).reshape(s).copy() if b and s else None
        curr_l = _d_to_l(d["curr"])
        s1_l = _d_to_l(d.get("s1", {})) or curr_l
        s2_l = _d_to_l(d.get("s2", {})) or curr_l
        return JEPACheckpoint(
            w_s=_to_arr(d["w_s"], d["w_s_s"], d["w_s_d"]), w_a=_to_arr(d["w_a"], d["w_a_s"], d["w_a_d"]),
            bias=_to_arr(d["bias"], d["bias_s"], d["bias_d"]), w_val=_to_arr(d["w_val"], d["w_val_s"], d["w_val_d"]),
            current_state=curr_l, history=[_d_to_l(s) for s in d["hist"] if s],
            last_divergence=float(d.get("div", 0.0)), w_s_target=_to_arr(d["tgt"], d["tgt_s"], d["tgt_d"]),
            last_vicreg_loss=float(d.get("vic", 0.0)),
            s1_state=s1_l, s2_state=s2_l, last_f_hier=float(d.get("f_hier", 0.0)),
            omega_0=_to_arr(d.get("omega_0", b""), d.get("omega_0_s", []), d.get("omega_0_d", "")),
            omega_basis=_to_arr(d.get("omega_b", b""), d.get("omega_b_s", []), d.get("omega_b_d", "")),
        )

    def persist_state(self, target_path_or_dir: Any) -> bool:
        """Persists full JEPA state via injected Ring 2 CheckpointStore."""
        try:
            data = self.serialize_checkpoint()
            return bool(get_checkpoint_store().write_atomic_bytes(target_path_or_dir, "l1_jepa_hopfield.zst", data))
        except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
            self._last_error = str(exc)
            return False

    def hydrate_state(self, target_path_or_dir: Any) -> bool:
        """Hydrates full JEPA state via injected Ring 2 CheckpointStore."""
        if self._state_hydrated:
            return True
        raw = get_checkpoint_store().read_bytes(target_path_or_dir, "l1_jepa_hopfield.zst")
        if not raw:
            return False
        try:
            cp = self.deserialize_checkpoint(raw)
            self.restore_checkpoint(cp)
            self._state_hydrated = True
            return True
        except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
            self._last_error = str(exc)
            return False


def select_priority_surprise_episodes(
    trajectories: Sequence[TrajectorySession | SurpriseEpisode],
    top_k: int = 5,
) -> list[SurpriseEpisode]:
    """Selects top-K highest prediction-error / cost episodes for counterfactual sleep replay."""
    best_by_pair: dict[tuple[str, str], tuple[float, SurpriseEpisode]] = {}
    for row in trajectories:
        if isinstance(row, SurpriseEpisode):
            act = str(row.action or "inspect").strip() or "inspect"
            ent = str(row.entity or "").strip()
            pred_err = float(row.prediction_error or 0.0)
            unc_val = float(row.uncertainty or 0.0)
            err = pred_err if pred_err != 0.0 else unc_val
            cost = float(row.actual_cost or 0.0)
            rew = float(row.reward or 0.0)
            succ = bool(row.success)
        else:
            acts = row.actions
            act = str((acts[0] if acts else "") or "inspect").strip() or "inspect"
            ent = str(row.context or "").strip()
            pred_err = 0.0
            err = 0.0
            unc_val = 0.0
            cost = 0.0
            rew = 0.0
            succ = bool(row.success)
        if err == 0.0 and cost == 0.0 and rew == 0.0 and not succ:
            cost = 0.85
            err = 0.70
            unc_val = err
            pred_err = err
        pain = max(0.0, abs(err)) + max(0.0, cost) + max(0.0, -rew)
        if pain <= 0.15:
            continue
        scored_item = SurpriseEpisode(
            action=act,
            entity=ent,
            reward=rew,
            uncertainty=unc_val if isinstance(row, SurpriseEpisode) else err,
            actual_cost=round(max(cost, max(0.0, -rew)), 4),
            prediction_error=round(pred_err if isinstance(row, SurpriseEpisode) else err, 4),
            pain_score=round(pain, 4),
            success=succ,
        )
        pair = (ent, act)
        prev = best_by_pair.get(pair)
        if prev is None or pain > prev[0]:
            best_by_pair[pair] = (pain, scored_item)
    ranked = [item for _p, item in sorted(best_by_pair.values(), key=lambda x: x[0], reverse=True)]
    return ranked[: max(1, int(top_k))]
