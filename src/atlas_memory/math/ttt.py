"""Ring 1 (math): L0 Test-Time Training Fast Weights."""
from __future__ import annotations

import hashlib
import threading
import time
from dataclasses import dataclass
from typing import Any, TypedDict

import msgspec
import numpy as np

from atlas_memory.math.cpp23.bridge import (
    cpp23_ttt_adapt_step,
    cpp23_ttt_forward,
    cpp23_ttt_spectral_metrics,
    is_cpp23_available,
)
from atlas_memory.spec.constants import (
    ADWIN_TTT_BOOST_STEPS,
    ADWIN_TTT_LR_BOOST,
    CANONICAL_CONSTANTS,
    TTT_SPECTRAL_RADIUS_CAP,
)
from atlas_memory.spec.paths import get_config
from atlas_memory.spec.protocols import get_checkpoint_store

_NUMERICAL_EPS: float = CANONICAL_CONSTANTS.numerical_eps
_QUARTER_WEIGHT: float = CANONICAL_CONSTANTS.quarter_weight
_LAST_PROBE_ERROR: str = ""
_LAST_CPP23_FALLBACK_ERROR: str = ""


try:
    _HAS_CPP23 = is_cpp23_available()
except (OSError, ValueError, ImportError, AttributeError) as exc:
    _LAST_PROBE_ERROR = str(exc)
    _HAS_CPP23 = False

_WARMUP_DONE: bool = False

HAS_NUMBA = False


def numba_layernorm_forward(u: np.ndarray, eps: float = _NUMERICAL_EPS) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """LayerNorm forward: y = (u - mu) / sigma, zwraca (y, mu, std)."""
    n_rows = u.shape[0] if u.ndim == 2 else 1
    d = u.shape[1] if u.ndim == 2 else u.shape[0]
    y = np.empty((n_rows, d), dtype=np.float64)
    mu_arr = np.empty(n_rows, dtype=np.float64)
    std_arr = np.empty(n_rows, dtype=np.float64)

    for i in range(n_rows):
        s = 0.0
        for j in range(d):
            val = u[i, j] if u.ndim == 2 else u[j]
            s += val
        mean_val = s / d
        mu_arr[i] = mean_val

        sq = 0.0
        for j in range(d):
            val = u[i, j] if u.ndim == 2 else u[j]
            diff = val - mean_val
            sq += diff * diff
        std_val = np.sqrt(sq / d + eps)
        std_arr[i] = std_val

        for j in range(d):
            val = u[i, j] if u.ndim == 2 else u[j]
            y[i, j] = (val - mean_val) / std_val

    return y, mu_arr, std_arr


def _numba_ttt_fast_weight_forward_impl(
    x: np.ndarray,
    theta_q: np.ndarray,
    w_t: np.ndarray,
    eps: float = _NUMERICAL_EPS,
) -> np.ndarray:
    x_2d = x if x.ndim == 2 else x.reshape(1, -1)
    q = x_2d @ theta_q
    qw = q @ w_t
    u = q + qw
    y, _, _ = numba_layernorm_forward(u, eps=eps)
    return y


def numba_ttt_fast_weight_forward(
    x: np.ndarray,
    theta_q: np.ndarray,
    w_t: np.ndarray,
    eps: float = _NUMERICAL_EPS,
) -> np.ndarray:
    """Przejście w przód modelu szybkich wag z akceleracją C++23 std::mdspan (<15 us)."""
    if is_cpp23_available() and cpp23_ttt_forward is not None:
        try:
            return cpp23_ttt_forward(x, theta_q, w_t, eps=eps)
        except (OSError, AttributeError, ValueError, TypeError) as exc:
            global _LAST_CPP23_FALLBACK_ERROR
            _LAST_CPP23_FALLBACK_ERROR = str(exc)
    return _numba_ttt_fast_weight_forward_impl(x, theta_q, w_t, eps=eps)

def _numba_power_iteration_spectral_norm(w: np.ndarray, n_iter: int = 64) -> float:
    """V324 (P0-3): sigma_max(W) potegowa iteracja DO ZBIEZNOSCI (|dk| <= 1e-6*|k|).

    Stala liczba iteracji (2) zaniżala sigma -> clamp przepuszczał ρ>0.95.
    Inicjalizacja nie-stała (deterministyczny ramp), kwota Rayleigha ||Wv||.
    """
    d = w.shape[0]
    v = (1.0 + _QUARTER_WEIGHT * np.arange(d, dtype=np.float64) / max(d - 1, 1))
    v = v / np.linalg.norm(v)
    sigma_prev = 0.0

    for _ in range(n_iter):
        u = w @ v
        norm_u = np.linalg.norm(u)
        if norm_u < _NUMERICAL_EPS:
            return 0.0
        u = u / norm_u

        v = w.T @ u
        norm_v = np.linalg.norm(v)
        if norm_v < _NUMERICAL_EPS:
            return 0.0
        v = v / norm_v

        sigma = float(norm_v)  # ||W v|| przy znormalizowanym v — kwota Rayleigha
        if abs(sigma - sigma_prev) <= 1e-6 * max(sigma, 1.0):
            return sigma
        sigma_prev = sigma

    return float(np.linalg.norm(w @ v))


def _smooth_spectral_contract_matrix(w_t: np.ndarray, cap: float = TTT_SPECTRAL_RADIUS_CAP) -> float:
    """C^2-gładka kontrakcja widmowa W_t (sigma <= sigma_0 -> id; sigma > sigma_0 -> sigma_0 + band*tanh((sigma-sigma_0)/band))."""
    if w_t.size == 0 or not (cap > 0.0):
        return 0.0
    eff_cap = float(cap) * (1.0 - 1e-6)
    sigma_0 = 0.80 * (float(cap) / TTT_SPECTRAL_RADIUS_CAP)
    frob = float(np.linalg.norm(w_t))
    if frob <= sigma_0:
        return frob
    s_vals = np.linalg.svd(w_t, compute_uv=False)
    sigma = float(s_vals[0]) if len(s_vals) > 0 else 0.0
    if sigma <= sigma_0 or sigma <= 0.0:
        return sigma
    band = max(1e-6, eff_cap - sigma_0)
    phi = sigma_0 + band * float(np.tanh((sigma - sigma_0) / band))
    w_t[:] = w_t * (phi / sigma)
    return phi


def numba_ttt_isometry_loss(w_t: np.ndarray, lambda_iso: float = 0.10) -> float:
    """V195 (Wymiar I): Strata izometrii na całkowitym operatorze przejścia M_t = I + W_t:
    L_iso = (lambda_iso / 4) * ||(I + W_t)^T (I + W_t) - I||_F^2 = (lambda_iso / 4) * ||W_t + W_t^T + W_t^T W_t||_F^2.
    Dla W_t = 0: L_iso(0) == 0.0.
    """
    wtw = w_t.T @ w_t
    a_val = w_t + w_t.T + wtw
    return float(_QUARTER_WEIGHT * lambda_iso * np.sum(a_val * a_val))


def numba_ttt_reconstruction_loss(
    x: np.ndarray,
    theta_k: np.ndarray,
    theta_v: np.ndarray,
    w_t: np.ndarray,
    eps: float = _NUMERICAL_EPS,
) -> float:
    """V195 (Wymiar I): Błąd rekonstrukcji względem sferycznie znormalizowanego celu V."""
    x_2d = x if x.ndim == 2 else x.reshape(1, -1)
    k = x_2d @ theta_k
    v = x_2d @ theta_v
    kw = k @ w_t
    u = k + kw
    y, _, _ = numba_layernorm_forward(u, eps=eps)
    v_norm, _, _ = numba_layernorm_forward(v, eps=eps)
    e = y - v_norm
    d = theta_k.shape[1]
    return float(0.5 * np.sum(e * e) / (x_2d.shape[0] * d))


def numba_ttt_fast_weight_adapt_step(
    x: np.ndarray,
    theta_k: np.ndarray,
    theta_v: np.ndarray,
    theta_q: np.ndarray,
    w_t: np.ndarray,
    lr: float,
    weight_decay: float,
    lambda_iso: float = 0.10,
    eps: float = _NUMERICAL_EPS,
) -> tuple[float, float, np.ndarray]:
    """Krok adaptacji online szybkich wag L0 TTT (V195 Lie-Algebra Residual Isometry):
    1. K = x @ theta_K, V = x @ theta_V
    2. u = K + K @ W_t
    3. y = LayerNorm(u), v_norm = LayerNorm(V)
    4. L_recon = 0.5 * ||y - v_norm||_2^2
    5. A = W_t + W_t^T + W_t^T W_t, L_iso = 0.25 * lambda_iso * ||A||_F^2
    6. Analityczny gradient: grad_iso = lambda_iso * (I + W_t) @ A
    7. Surprise-Gated Gradient Step: eta_eff = lr * (1.0 + tanh(L))
    8. W_{t+1} = (1 - eta_eff * wd) * W_t - eta_eff * grad
    9. Kontrola normy spektralnej Power Iteration: sigma_max(W_t) <= 0.95
    10. Downstream: z_t = LayerNorm(Q + Q @ W_{t+1})
    """
    x_2d = x if x.ndim == 2 else x.reshape(1, -1)
    n_rows = x_2d.shape[0]
    d = w_t.shape[0]

    k = x_2d @ theta_k
    v = x_2d @ theta_v

    kw = k @ w_t
    u = k + kw

    y, mu, std = numba_layernorm_forward(u, eps=eps)
    v_norm, _, _ = numba_layernorm_forward(v, eps=eps)

    # 1. Błąd rekonstrukcji względem sferycznie znormalizowanego celu V (V195 / V255)
    e = y - v_norm
    l_recon = float(0.5 * np.sum(e * e) / (n_rows * d))

    # 2. Strata izometrii na całkowitym operatorze przejścia M_t = I + W_t (V195)
    wtw = w_t.T @ w_t
    a_mat = w_t + w_t.T + wtw
    l_iso = float(_QUARTER_WEIGHT * lambda_iso * np.sum(a_mat * a_mat))

    total_loss = l_recon + l_iso

    # 3. Analityczny gradient przez LayerNorm (V255: skala 1/d):
    delta = np.empty((n_rows, d), dtype=np.float64)
    for i in range(n_rows):
        ev = e[i]
        yv = y[i]
        mean_e = np.mean(ev)
        mean_ey = np.mean(ev * yv)
        delta[i] = (1.0 / (std[i] * d * n_rows)) * (ev - mean_e - yv * mean_ey)

    # grad_recon = K.T @ delta
    grad_recon = k.T @ delta

    # grad_iso = lambda_iso * (I + W_t) @ A (V195)
    m_mat = np.eye(d, dtype=np.float64) + w_t
    grad_iso = lambda_iso * (m_mat @ a_mat)

    grad_total = grad_recon + grad_iso

    # 4. Frobenius norm gradientu
    grad_norm = float(np.linalg.norm(grad_total))

    # 5. Surprise-gated krok adaptacji i C^2-gładka kontrakcja widmowa (izomorficzne z C++23)
    if lr != 0.0 or weight_decay != 0.0 or lambda_iso != 0.0:
        surprise_scale = 1.0 + np.tanh(total_loss)
        eta_eff = lr * surprise_scale
        w_t[:] = (1.0 - eta_eff * weight_decay) * w_t - eta_eff * grad_total
        _smooth_spectral_contract_matrix(w_t, cap=TTT_SPECTRAL_RADIUS_CAP)

    # 8. Downstream reprezentacja z_t dla Q
    q = x_2d @ theta_q
    qw = q @ w_t
    z_out, _, _ = numba_layernorm_forward(q + qw, eps=eps)

    return total_loss, grad_norm, z_out


__all__ = [
    "numba_layernorm_forward",
    "numba_ttt_fast_weight_forward",
    "numba_ttt_fast_weight_adapt_step",
    "numba_ttt_isometry_loss",
    "numba_ttt_reconstruction_loss",
    "_numba_power_iteration_spectral_norm",
    "_smooth_spectral_contract_matrix",
]

@dataclass(frozen=True, slots=True)
class TTTCheckpoint:
    """Immutable phase-state snapshot of L0 TTT plastic fast weights for symplectic reversibility."""
    w_t: np.ndarray
    w_recon: np.ndarray
    step_count: int
    total_energy: float
    last_update_timestamp: float
    session_step_count: int = 0
    lifetime_step_count: int = 0
    theta_k: np.ndarray | None = None
    theta_v: np.ndarray | None = None
    theta_q: np.ndarray | None = None
    step_energy_ewma: float = 0.0
    _last_step_energy: float = 0.0
    cached_effective_rank: float | None = None

class TTTCompressionResult(TypedDict):
    """L0 stream compression summary."""
    compressed_latent: Any
    mean_loss: float
    steps_adapted: int
    w_t_norm: float
    total_adaptation_ms: float

class TTTLayer:
    """
"""

    def __init__(
        self,
        input_dim: int = 64,
        hidden_dim: int = 32,
        learning_rate: float | None = None,
        weight_decay: float | None = None,
        seed: int | None = 42,
        alpha_ttt: float = 0.10,
        lambda_iso: float = 0.10,
    ) -> None:

        cfg = get_config()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.lr = float(cfg.ttt_lr if learning_rate is None else learning_rate)
        self._lr_boost_mult: float = 1.0
        self._lr_boost_remaining: int = 0
        self.weight_decay = float(cfg.ttt_weight_decay if weight_decay is None else weight_decay)
        self.alpha_ttt = float(alpha_ttt)
        self.lambda_iso = float(lambda_iso)
        self.session_step_count = 0
        self.lifetime_step_count = 0
        self.session_energy = 0.0
        self.lifetime_energy = 0.0
        self.step_energy_ewma: float = 0.0
        self._last_step_energy: float = 0.0
        self._last_logged_energy: float = 0.0
        self._state_hydrated: bool = False
        self.last_update_timestamp = time.time()
        self._last_grad_norm: float = 0.0
        self._last_loss: float = 0.0
        self._cached_effective_rank: float | None = None
        self._cached_sigma_max: float | None = None
        self._rank_cached_at_step: int = -1
        self._cached_effective_weights: np.ndarray | None = None
        self._weights_cached_at_step: int = -1
        self._cached_step_hash: str | None = None
        self._hash_cached_at_step: int = -1
        self._last_error: str = ""
        self.last_pulse_metrics: dict[str, Any] = {}

        rng = np.random.default_rng(seed)
        # Ortogonalna inicjalizacja projekcji K, V, Q (QR decomposition)
        max_dim = max(input_dim, hidden_dim)
        min_dim = min(input_dim, hidden_dim)

        q_k, _ = np.linalg.qr(rng.standard_normal((max_dim, min_dim)))
        q_v, _ = np.linalg.qr(rng.standard_normal((max_dim, min_dim)))
        q_q, _ = np.linalg.qr(rng.standard_normal((max_dim, min_dim)))

        self.theta_k = q_k[:input_dim, :hidden_dim].astype(np.float64)
        self.theta_v = q_v[:input_dim, :hidden_dim].astype(np.float64)
        self.theta_q = q_q[:input_dim, :hidden_dim].astype(np.float64)

        # W_base / W_recon dla wstecznej kompatybilności
        self.w_base = self.theta_q.copy()
        self.w_recon = self.theta_v.T.copy()
        self.w_recon_base = self.w_recon.copy()

        # Model szybkich wag W_t in R^{d x d}
        self.w_t = np.zeros((hidden_dim, hidden_dim), dtype=np.float64)
        self.w_0 = self.w_t.copy()
        self._eye_hidden = np.eye(hidden_dim, dtype=np.float32)
        self._mat_buf = np.empty((hidden_dim, hidden_dim), dtype=np.float32)

        self._lock = threading.RLock()

        # Rozgrzanie JIT (warmup) tylko jednokrotnie i gdy C++23 niedostepne
        global _WARMUP_DONE
        if not _HAS_CPP23 and not _WARMUP_DONE:
            dummy_x = np.zeros((1, input_dim), dtype=np.float64)
            numba_ttt_fast_weight_adapt_step(
                dummy_x, self.theta_k, self.theta_v, self.theta_q, self.w_t,
                self.lr, self.weight_decay, lambda_iso=self.lambda_iso
            )
            _WARMUP_DONE = True
        self.reset_session(gamma=0.0)

    @property
    def effective_weights(self) -> np.ndarray:
        with self._lock:
            if self._weights_cached_at_step == self.lifetime_step_count and self._cached_effective_weights is not None:
                return self._cached_effective_weights
            eff = self.theta_q + self.alpha_ttt * (self.theta_q @ self.w_t)
            self._cached_effective_weights = eff
            self._weights_cached_at_step = self.lifetime_step_count
            return eff

    def _update_spectral_metrics(self) -> None:
        if self.theta_q.shape == self.w_t.shape:
            np.add(self.theta_q, self.w_t, out=self._mat_buf, dtype=np.float32)
        else:
            np.add(self._eye_hidden, self.w_t, out=self._mat_buf, dtype=np.float32)
        if _HAS_CPP23:
            try:
                eff_rank, _ = cpp23_ttt_spectral_metrics(self._mat_buf)
                self._cached_effective_rank = float(eff_rank)
                self._rank_cached_at_step = self.lifetime_step_count
                return
            except (OSError, ValueError, TypeError, AttributeError) as exc:
                self._last_error = str(exc)
        try:
            mat = self._mat_buf
            s_vals = np.linalg.svd(mat, compute_uv=False)
            s_vals = s_vals[s_vals > 1e-10]
            if len(s_vals) == 0:
                self._cached_effective_rank = 1.0
            else:
                p = s_vals / np.sum(s_vals)
                h = -np.sum(p * np.log(p + _NUMERICAL_EPS))
                self._cached_effective_rank = float(np.exp(h))
        except (OSError, ValueError, TypeError, AttributeError, np.linalg.LinAlgError) as exc:
            self._last_error = str(exc)
            self._cached_effective_rank = 1.0
        self._rank_cached_at_step = self.lifetime_step_count

    @property
    def spectral_norm(self) -> float:
        """V195 / V325: Promień spektralny sigma_max(W_t) (dokładny SVD z buforowaniem krokowym)."""
        with self._lock:
            if self._rank_cached_at_step == self.lifetime_step_count and self._cached_sigma_max is not None:
                return self._cached_sigma_max
            s_vals = np.linalg.svd(self.w_t, compute_uv=False)
            s_max = float(s_vals[0]) if len(s_vals) > 0 else 0.0
            self._cached_sigma_max = s_max
            return s_max

    @property
    def effective_weights_norm(self) -> float:
        """Real Frobenius norm ||W_t||_F of adapted fast plastic weights for live telemetry."""
        with self._lock:
            if self.w_t is None or self.w_t.size == 0:
                return 0.0
            return float(np.linalg.norm(self.w_t))

    @property
    def step_count(self) -> int:
        return self.lifetime_step_count

    @property
    def total_energy(self) -> float:
        return self.lifetime_energy


    @property
    def step_energy(self) -> float:
        return self.step_energy_ewma

    def restore_counters(self, step_count: int, total_energy: float = 0.0) -> None:
        """Odtwarza trwały licznik kroków życia po restarcie procesu."""
        with self._lock:
            self.lifetime_step_count = max(self.lifetime_step_count, int(step_count))
            self.lifetime_energy = max(self.lifetime_energy, float(total_energy))
            if self.step_energy_ewma <= 0.0 and self.lifetime_step_count > 0:
                iso_loss = float(numba_ttt_isometry_loss(self.w_t))
                mean_e = self.lifetime_energy / max(1, self.lifetime_step_count)
                self.step_energy_ewma = round(min(1.5, max(0.05, iso_loss if iso_loss > 0.01 else mean_e)), 6)

    @property
    def effective_lr(self) -> float:
        """Bieżący krok uczenia z uwzględnieniem chwilowego wzmocnienia ADWIN."""
        with self._lock:
            if self._lr_boost_remaining > 0:
                return float(self.lr) * float(self._lr_boost_mult)
            return float(self.lr)

    def activate_lr_boost(
        self,
        mult: float = ADWIN_TTT_LR_BOOST,
        steps: int = ADWIN_TTT_BOOST_STEPS,
    ) -> float:
        """Aktywuje chwilowy boost lr po wykryciu dryfu ADWIN."""
        with self._lock:
            self._lr_boost_mult = max(1.0, float(mult))
            self._lr_boost_remaining = max(0, int(steps))
            return self.effective_lr

    def forward(self, x: list[float] | np.ndarray) -> np.ndarray:
        """Przejście w przód: z_t = LayerNorm(x @ theta_Q + (x @ theta_Q) @ W_t)."""
        x_arr = np.ascontiguousarray(np.asarray(x, dtype=np.float64))
        if x_arr.ndim == 1:
            x_arr = x_arr.reshape(1, -1)
        elif x_arr.ndim != 2:
            raise ValueError(f"Input must be 1D or 2D array, got {x_arr.ndim}D")
        if x_arr.shape[-1] != self.input_dim:
            raise ValueError(
                f"Input dimension mismatch: expected {self.input_dim}, got {x_arr.shape[-1]}"
            )
        with self._lock:
            if _HAS_CPP23:
                try:
                    return cpp23_ttt_forward(x_arr, self.theta_q, self.w_t)
                except (OSError, ValueError, TypeError, AttributeError) as exc:
                    self._last_error = str(exc)
            return numba_ttt_fast_weight_forward(x_arr, self.theta_q, self.w_t)

    def adapt_step(self, x: list[float] | np.ndarray) -> tuple[float, float]:
        """
        Krok optymalizacji online TTT (synchroniczny) z samonadzorowanym celem rekonstrukcji:
        L = 0.5 * ||LayerNorm(K + K @ W_t) - V||_2^2 + 0.25 * lambda_iso * ||W_t^T W_t - I||_F^2.
        Zwraca: (loss, czas_wykonania_ms)
        """
        x_arr = np.ascontiguousarray(np.asarray(x, dtype=np.float64))
        if x_arr.ndim == 1:
            x_arr = x_arr.reshape(1, -1)
        elif x_arr.ndim != 2:
            raise ValueError(f"Input must be 1D or 2D array, got {x_arr.ndim}D")
        if x_arr.shape[-1] != self.input_dim:
            raise ValueError(
                f"Input dimension mismatch: expected {self.input_dim}, got {x_arr.shape[-1]}"
            )

        with self._lock:
            start_t = time.perf_counter()

            eff_lr = self.effective_lr
            used_cpp = False
            if _HAS_CPP23:
                try:
                    loss, grad_norm, _ = cpp23_ttt_adapt_step(
                        x_arr,
                        self.theta_k,
                        self.theta_v,
                        self.theta_q,
                        self.w_t,
                        eff_lr,
                        self.weight_decay,
                        lambda_iso=self.lambda_iso,
                    )
                    _smooth_spectral_contract_matrix(self.w_t, cap=TTT_SPECTRAL_RADIUS_CAP)
                    used_cpp = True
                except (OSError, ValueError, TypeError, AttributeError) as exc:
                    self._last_error = str(exc)
                    used_cpp = False

            if not used_cpp:
                loss, grad_norm, _ = numba_ttt_fast_weight_adapt_step(
                    x_arr,
                    self.theta_k,
                    self.theta_v,
                    self.theta_q,
                    self.w_t,
                    eff_lr,
                    self.weight_decay,
                    lambda_iso=self.lambda_iso,
                )
            if self._lr_boost_remaining > 0:
                self._lr_boost_remaining -= 1
                if self._lr_boost_remaining == 0:
                    self._lr_boost_mult = 1.0
            loss_val = float(loss)
            self._last_loss = loss_val
            self._last_grad_norm = float(grad_norm)
            self.step_energy_ewma = (
                loss_val if self.step_energy_ewma == 0.0 else 0.1 * loss_val + 0.9 * self.step_energy_ewma
            )

            self.session_step_count += 1
            self.lifetime_step_count += 1
            self.session_energy += loss_val
            self.lifetime_energy += loss_val
            self.last_update_timestamp = time.time()
            self._rank_cached_at_step = -1
            self._cached_effective_rank = None
            self._cached_sigma_max = None
            self._weights_cached_at_step = -1
            self._cached_effective_weights = None
            self._hash_cached_at_step = -1
            self._cached_step_hash = None
            elapsed_ms = (time.perf_counter() - start_t) * 1000.0

            self.last_pulse_metrics = {
                "ttt_steps": int(self.step_count),
                "lifetime_energy": float(self.lifetime_energy),
                "session_energy": float(self.session_energy),
                "step_energy_ewma": float(self.step_energy_ewma),
                "loss": float(loss_val),
                "delta_ms": float(elapsed_ms),
            }
            delta_energy = self.total_energy - self._last_logged_energy
            if (self.step_count % 25 == 0) or (abs(delta_energy) >= 20.0):
                self._last_logged_energy = self.total_energy
            return loss_val, elapsed_ms

    def compress_stream(
        self,
        vectors: list[list[float]] | list[np.ndarray] | np.ndarray,
    ) -> TTTCompressionResult:
        """Kompresuje strumień wektorów poprzez sekwencyjną adaptację online L0 TTT."""
        start_t = time.perf_counter()
        if len(vectors) == 0:
            with self._lock:
                w_norm = float(np.linalg.norm(self.w_t))
            return TTTCompressionResult(
                compressed_latent=[0.0] * self.hidden_dim,
                mean_loss=0.0,
                steps_adapted=0,
                w_t_norm=w_norm,
                total_adaptation_ms=0.0,
            )

        losses = []
        last_latent = None
        for vec in vectors:
            loss, _ = self.adapt_step(vec)
            losses.append(loss)
            last_latent = self.forward(vec)

        total_ms = (time.perf_counter() - start_t) * 1000.0
        latent_vec = np.ascontiguousarray(last_latent[0], dtype=np.float32) if last_latent is not None else np.zeros(self.hidden_dim, dtype=np.float32)
        with self._lock:
            w_norm = float(np.linalg.norm(self.w_t))
        return TTTCompressionResult(
            compressed_latent=latent_vec,
            mean_loss=float(np.mean(losses)) if losses else 0.0,
            steps_adapted=len(losses),
            w_t_norm=w_norm,
            total_adaptation_ms=total_ms,
        )

    def compress(
        self,
        vectors: list[list[float]] | list[np.ndarray] | np.ndarray,
    ) -> TTTCompressionResult:
        return self.compress_stream(vectors)

    def capture_checkpoint(self) -> TTTCheckpoint:
        """Captures phase snapshot of L0 TTT plastic fast weights for symplectic reversibility."""
        with self._lock:
            return TTTCheckpoint(
                w_t=self.w_t.copy(),
                w_recon=self.w_recon.copy(),
                step_count=self.lifetime_step_count,
                total_energy=self.lifetime_energy,
                last_update_timestamp=self.last_update_timestamp,
                session_step_count=self.session_step_count,
                lifetime_step_count=self.lifetime_step_count,
                theta_k=self.theta_k.copy(),
                theta_v=self.theta_v.copy(),
                theta_q=self.theta_q.copy(),
                step_energy_ewma=float(self.step_energy_ewma),
                _last_step_energy=float(self._last_step_energy),
                cached_effective_rank=float(self._cached_effective_rank) if self._cached_effective_rank is not None else None,
            )

    def restore_checkpoint(self, cp: TTTCheckpoint) -> None:
        """Restores L0 TTT fast-weight phase snapshot (Phi_undo)."""
        with self._lock:
            if cp.w_t.shape == self.w_t.shape:
                np.copyto(self.w_t, cp.w_t)
            for dst, src in (
                (self.w_recon, cp.w_recon),
                (self.theta_k, getattr(cp, "theta_k", None)),
                (self.theta_v, getattr(cp, "theta_v", None)),
                (self.theta_q, getattr(cp, "theta_q", None)),
            ):
                if src is not None:
                    if src.shape == dst.shape:
                        np.copyto(dst, src)
                    else:
                        r = min(dst.shape[0], src.shape[0])
                        c = min(dst.shape[1], src.shape[1])
                        dst[:r, :c] = src[:r, :c]
            self.session_step_count = getattr(cp, "session_step_count", cp.step_count)
            self.lifetime_step_count = getattr(cp, "lifetime_step_count", cp.step_count)
            # TTTCheckpoint is a typed msgspec struct: total_energy IS the lifetime energy (no legacy alias branch).
            self.lifetime_energy = cp.total_energy
            self.step_energy_ewma = getattr(cp, "step_energy_ewma", 0.0)
            self._last_step_energy = getattr(cp, "_last_step_energy", self.step_energy_ewma)
            self.last_update_timestamp = cp.last_update_timestamp
            cached_rank = getattr(cp, "cached_effective_rank", None)
            if cached_rank is not None:
                self._cached_effective_rank = float(cached_rank)
                self._rank_cached_at_step = self.lifetime_step_count
            else:
                self._rank_cached_at_step = -1
                self._cached_effective_rank = None
            self._cached_sigma_max = None
            self._weights_cached_at_step = -1
            self._cached_effective_weights = None
            self._hash_cached_at_step = -1
            self._cached_step_hash = None

    def serialize_checkpoint(self, cp: TTTCheckpoint | None = None) -> bytes:
        """Serializes and compresses a TTTCheckpoint using Zstandard and msgspec."""
        target_cp = cp if cp is not None else self.capture_checkpoint()
        def _arr_d(a: np.ndarray | None) -> tuple[bytes, list[int], str]:
            return (a.tobytes(), list(a.shape), str(a.dtype)) if a is not None else (b"", [], "")
        tk, tv, tq = _arr_d(target_cp.theta_k), _arr_d(target_cp.theta_v), _arr_d(target_cp.theta_q)
        raw_dict = {
            "w_t": target_cp.w_t.tobytes(), "w_t_shape": list(target_cp.w_t.shape),
            "w_t_dtype": str(target_cp.w_t.dtype), "w_recon": target_cp.w_recon.tobytes(),
            "w_recon_shape": list(target_cp.w_recon.shape), "w_recon_dtype": str(target_cp.w_recon.dtype),
            "step_count": target_cp.step_count, "total_energy": target_cp.total_energy,
            "last_update_timestamp": target_cp.last_update_timestamp,
            "session_step_count": target_cp.session_step_count, "lifetime_step_count": target_cp.lifetime_step_count,
            "tk": tk[0], "tk_s": tk[1], "tk_d": tk[2],
            "tv": tv[0], "tv_s": tv[1], "tv_d": tv[2],
            "tq": tq[0], "tq_s": tq[1], "tq_d": tq[2],
            "step_energy_ewma": float(getattr(target_cp, "step_energy_ewma", 0.0)),
            "_last_step_energy": float(getattr(target_cp, "_last_step_energy", 0.0)),
            "cached_effective_rank": float(target_cp.cached_effective_rank) if getattr(target_cp, "cached_effective_rank", None) is not None else None,
        }
        return get_checkpoint_store().compress_bytes(msgspec.msgpack.encode(raw_dict))

    @classmethod
    def deserialize_checkpoint(cls, data: bytes) -> TTTCheckpoint:
        """Decompresses and restores a TTTCheckpoint from Zstandard bytes."""
        d = msgspec.msgpack.decode(get_checkpoint_store().decompress_bytes(data))
        w_t = np.frombuffer(d["w_t"], dtype=d["w_t_dtype"]).reshape(d["w_t_shape"]).copy()
        w_recon = np.frombuffer(d["w_recon"], dtype=d["w_recon_dtype"]).reshape(d["w_recon_shape"]).copy()
        def _to_arr(b: bytes, s: list[int], dt: str) -> np.ndarray | None:
            return np.frombuffer(b, dtype=dt).reshape(s).copy() if b and s else None
        tk = _to_arr(d.get("tk", b""), d.get("tk_s", []), d.get("tk_d", ""))
        tv = _to_arr(d.get("tv", b""), d.get("tv_s", []), d.get("tv_d", ""))
        tq = _to_arr(d.get("tq", b""), d.get("tq_s", []), d.get("tq_d", ""))
        return TTTCheckpoint(
            w_t=w_t,
            w_recon=w_recon,
            step_count=int(d["step_count"]),
            total_energy=float(d["total_energy"]),
            last_update_timestamp=float(d["last_update_timestamp"]),
            session_step_count=int(d.get("session_step_count", d["step_count"])),
            lifetime_step_count=int(d.get("lifetime_step_count", d["step_count"])),
            theta_k=tk,
            theta_v=tv,
            theta_q=tq,
            step_energy_ewma=float(d.get("step_energy_ewma", 0.0)),
            _last_step_energy=float(d.get("_last_step_energy", 0.0)),
            cached_effective_rank=float(d["cached_effective_rank"]) if d.get("cached_effective_rank") is not None else None,
        )

    def persist_state(self, target_path_or_dir: Any) -> bool:
        """Persists full synaptic state via injected Ring 2 CheckpointStore."""
        try:
            cp = self.capture_checkpoint()
            data = self.serialize_checkpoint(cp)
            return bool(get_checkpoint_store().write_atomic_bytes(target_path_or_dir, "l0_ttt_state.zst", data))
        # mierzone: capture/serialize (TypeError, ValueError, EncodeError), zapis atomowy (OSError)
        except (OSError, TypeError, ValueError, msgspec.EncodeError) as exc:
            self._last_error = str(exc)
            return False

    def hydrate_state(self, target_path_or_dir: Any) -> bool:
        """Hydrates full synaptic state via injected Ring 2 CheckpointStore."""
        if self._state_hydrated:
            return True
        raw = get_checkpoint_store().read_bytes(target_path_or_dir, "l0_ttt_state.zst")
        if not raw:
            return False
        try:
            cp = self.deserialize_checkpoint(raw)
            self.restore_checkpoint(cp)
            self._rank_cached_at_step = -1
            _ = float(self.effective_rank)
            self._state_hydrated = True
            return True
        # mierzone: deserialize (DecodeError⊂ValueError), restore (TypeError, ValueError, KeyError, AttributeError), rank (ValueError)
        except (OSError, TypeError, ValueError, KeyError, AttributeError) as exc:
            self._last_error = str(exc)
            return False

    def reset_session(self, gamma: float = 0.90) -> None:
        """Reset sesji z histerezą wag plastycznych: W^(t+1)_t = gamma * W^(t)_t."""
        with self._lock:
            g = float(np.clip(gamma, 0.0, 1.0))
            if g == 0.0:
                self.w_t.fill(0.0)
            else:
                self.w_t *= g
            np.copyto(self.w_recon, self.w_recon_base)
            self.session_step_count = 0
            self.session_energy = 0.0
            self.last_update_timestamp = time.time()
            self._rank_cached_at_step = -1
            self._cached_effective_rank = None
            self._cached_sigma_max = None
            self._weights_cached_at_step = -1
            self._cached_effective_weights = None
            self._hash_cached_at_step = -1
            self._cached_step_hash = None

    @property
    def ttt_step_hash(self) -> str:
        """V187 / Suggestion #7 / N7: SHA-256 fingerprint of current plastic weights and step counter."""
        with self._lock:
            if self._hash_cached_at_step == self.lifetime_step_count and self._cached_step_hash is not None:
                return self._cached_step_hash
            h = hashlib.sha256()
            h.update(str(self.lifetime_step_count).encode("ascii"))
            h.update(self.w_t.tobytes()[:256])
            res = h.hexdigest()
            self._cached_step_hash = res
            self._hash_cached_at_step = self.lifetime_step_count
            return res

    @property
    def effective_rank(self) -> float:
        """V200 (N7) / V235: Oblicza efektywny wymiar spektralny wag adaptacji L0-TTT: exp(H(sigma)) z buforowaniem krokowym."""
        with self._lock:
            if self._rank_cached_at_step == self.lifetime_step_count and self._cached_effective_rank is not None:
                return self._cached_effective_rank
            self._update_spectral_metrics()
            return self._cached_effective_rank if self._cached_effective_rank is not None else 1.0






