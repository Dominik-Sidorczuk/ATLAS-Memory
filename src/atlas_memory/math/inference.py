"""Ring 1 (math): Bayesian Precision, Epistemic Optimizer & PAVA Isotonic Calibration."""
from __future__ import annotations

import hashlib
import math
import threading
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, TypedDict

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.mixture import GaussianMixture

from atlas_memory.spec import text as native_json
from atlas_memory.spec.constants import (
    CANONICAL_CONSTANTS,
    CONTRADICTION_ESCALATE_FLOOR_NATS,
    EPISTEMIC_ABSTAIN_THRESHOLD_NATS,
    SOURCE_TRUST_CORROB_WEIGHT,
    SOURCE_TRUST_FALSIFY_WEIGHT,
    SOURCE_TRUST_LOGIT_EPS,
    SOURCE_TRUST_PRIOR_ALPHA,
    SOURCE_TRUST_PRIOR_BETA,
    VOC_CONTRA_WEIGHT,
    VOC_SIMS_CEIL,
    VOC_SIMS_FLOOR,
    VOC_U_MIN_NATS,
)
from atlas_memory.spec.contracts import CalibrationPairEnvelope, EpistemicInquiryEnvelope
from atlas_memory.spec.errors import InvariantViolation
from atlas_memory.spec.models import EpistemicSource, clamp_conf, resolve_score
from atlas_memory.spec.protocols import (
    get_calibration_source,
    get_checkpoint_store,
)

PRECISION_STATE_KEY = "atlas:precision_tensor:state"


class BayesianPrecisionTensor:
    """Bayesowski Tensor Precyzji Informacyjnej Fristona (Active Inference).

    Estymuje precyzję kanałów poznawczych za pomocą modelu sprzężonego Gamma-Bayes:
    Pi_c = alpha_c / beta_c
    Po zaobserwowaniu błędu predykcji delta in [0, 1]:
    alpha_c <- gamma * alpha_c + (1 - delta)
    beta_c  <- gamma * beta_c + delta

    Arbitracja konfliktu opiera się na potencjale precyzji:
    Lambda = Pi_channel * confidence
    """

    DEFAULT_ALPHAS: dict[str, float] = {
        EpistemicSource.USER_EXPLICIT.value: 25.0,
        EpistemicSource.TOOL_OUTPUT.value: 18.0,
        EpistemicSource.EXTERNAL_DOC.value: 12.0,
        EpistemicSource.AGENT_INFERENCE.value: 7.0,
    }

    DEFAULT_BETAS: dict[str, float] = {
        EpistemicSource.USER_EXPLICIT.value: 10.0,
        EpistemicSource.TOOL_OUTPUT.value: 10.0,
        EpistemicSource.EXTERNAL_DOC.value: 10.0,
        EpistemicSource.AGENT_INFERENCE.value: 10.0,
    }

    DEFAULT_PRECISIONS: dict[str, float] = {
        EpistemicSource.USER_EXPLICIT.value: 2.5,
        EpistemicSource.TOOL_OUTPUT.value: 1.8,
        EpistemicSource.EXTERNAL_DOC.value: 1.2,
        EpistemicSource.AGENT_INFERENCE.value: 0.7,
    }

    def __init__(
        self,
        alpha: float = 0.85,
        sigma_0_sq: float = 0.04,
        precisions: dict[str, float] | None = None,
        gamma: float = 0.95,
        kv_store: Any | None = None,
        write_path: Any | None = None,
    ) -> None:
        self.alpha = float(alpha)
        self.sigma_0_sq = float(sigma_0_sq)
        self.gamma = float(gamma)
        self.kv_store = kv_store
        self.write_path = write_path
        self._lock = threading.RLock()

        self._alphas: dict[str, float] = dict(self.DEFAULT_ALPHAS)
        self._betas: dict[str, float] = dict(self.DEFAULT_BETAS)
        self._precisions: dict[str, float] = dict(self.DEFAULT_PRECISIONS)
        self._last_error: str = ""
        self.last_pulse_metrics: dict[str, Any] = {}

        if precisions:
            for k, p in precisions.items():
                ch = self._normalize_channel(k)
                self._precisions[ch] = float(p)
                self._alphas[ch] = float(p) * 10.0
                self._betas[ch] = 10.0

        if self.kv_store is not None:
            self.hydrate_state(self.kv_store)

    @staticmethod
    def _normalize_channel(channel: EpistemicSource | str) -> str:
        if hasattr(channel, "value"):
            return str(channel.value)
        return str(channel).strip().lower()

    def get_precision(self, channel: EpistemicSource | str) -> float:
        ch = self._normalize_channel(channel)
        with self._lock:
            return self._precisions.get(ch, 1.0)


    def record_prediction_error(
        self,
        channel: EpistemicSource | str,
        error_delta: float = 0.0,
        kv_store: Any | None = None,
        *,
        discrepancy: float | None = None,
    ) -> float:
        """Dynamiczna aktualizacja tensora precyzji Bayesa-Gamma z błędu predykcji delta in [0, 1]."""
        ch = self._normalize_channel(channel)
        raw_delta = discrepancy if discrepancy is not None else error_delta
        delta = max(0.0, min(1.0, float(raw_delta)))
        with self._lock:
            if ch not in self._alphas:
                self._alphas[ch] = 10.0
                self._betas[ch] = 10.0

            a = max(0.5, self.gamma * self._alphas[ch] + (1.0 - delta))
            b = max(0.5, self.gamma * self._betas[ch] + delta)

            self._alphas[ch] = a
            self._betas[ch] = b
            new_pi = round(max(0.1, min(10.0, a / b)), 4)
            self._precisions[ch] = new_pi

            target_kv = kv_store or self.kv_store
            if target_kv is not None or self.write_path is not None:
                self.persist_state(target_kv)

            self.last_pulse_metrics = {
                "channel": ch,
                "delta": delta,
                "alpha": a,
                "beta": b,
                "pi": new_pi,
            }
            return new_pi

    def record_sensory_observation(
        self,
        channel: EpistemicSource | str,
        error_magnitude: float,
    ) -> float:
        """Zgodność wsteczna: aktualizacja precyzji po obserwacji sensorycznej."""
        return self.record_prediction_error(
            channel=channel,
            error_delta=min(1.0, max(0.0, float(error_magnitude))),
            kv_store=self.kv_store,
        )

    def compute_lambda(self, channel: EpistemicSource | str, confidence: float) -> float:
        """Oblicza iloczyn precyzji kanału i pewności: Lambda = Pi * confidence."""
        pi = self.get_precision(channel)
        return float(pi * clamp_conf(confidence))

    def persist_state(self, kv_store: Any | None = None, write_path: Any | None = None) -> bool:
        """Utrwala stan tensora precyzji w bazie KV pod kluczem atlas:precision_tensor:state."""
        wp = write_path or self.write_path
        kv = kv_store or self.kv_store
        setter = None
        if wp is not None and hasattr(wp, "set_internal_metadata_sync"):
            setter = wp.set_internal_metadata_sync
        elif kv is not None and hasattr(kv, "set_internal_metadata_sync"):
            setter = kv.set_internal_metadata_sync
        if setter is None:
            return False
        with self._lock:
            payload = {
                "alphas": dict(self._alphas),
                "betas": dict(self._betas),
                "precisions": dict(self._precisions),
                "updated_at": time.time(),
            }
            encoded = native_json.dumps_str(payload, ensure_ascii=False)
        try:
            setter(
                PRECISION_STATE_KEY,
                encoded,
                reason="precision_tensor:update",
            )
            return True
        except (TypeError, ValueError, InvariantViolation, OSError) as exc:
            self._last_error = str(exc)
            return False

    def hydrate_state(self, kv_store: Any | None = None) -> bool:
        """Wczytuje utrwalony stan tensora precyzji z bazy KV."""
        kv = kv_store or self.kv_store
        if kv is None or not hasattr(kv, "get_sync"):
            return False
        try:
            row = kv.get_sync(PRECISION_STATE_KEY)
            if not row:
                return False
            val = row.get("value") if hasattr(row, "get") else row
            if isinstance(val, str):
                data = native_json.loads(val)
                if isinstance(data, dict):
                    with self._lock:
                        self._alphas.update(data.get("alphas", {}))
                        self._betas.update(data.get("betas", {}))
                        self._precisions.update(data.get("precisions", {}))
                    return True
        except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
            self._last_error = str(exc)
        return False



"""V339-AGI-OPT: First-Principles Uncertainty, Adaptive Gibbs Entropy & VoC Allocation.

Implements three information-theoretic primitives on pure NumPy without domain heuristics:
1. Calibrated Gibbs temperature selection (beta*) breaking flat-softmax 5.97/6.00-bit entropy saturation.
2. Orthogonal uncertainty decomposition in nats: U_total = U_alea + U_epist + U_contra with selective abstention.
3. Russell-Wefald Value-of-Computation (VoC) allocation & split-conformal selective thresholding.
"""




_LN2: float = math.log(2.0)
_DEFAULT_CONF_PROB_FLOOR: float = 1e-4


@dataclass(frozen=True, slots=True)
class GibbsCalibrationResult:
    """Result of adaptive Gibbs temperature calibration over a retrieval score pool."""

    probs: np.ndarray
    beta_star: float
    n_eff: float
    shannon_entropy_bits: float
    entropy_nats: float
    snr_ratio: float
    has_discriminative_signal: bool


@dataclass(frozen=True, slots=True)
class UncertaintyDecomposition:
    """Orthogonal retrieval uncertainty decomposition in natural units (nats)."""

    u_alea_nats: float
    u_epist_nats: float
    u_contra_nats: float
    u_total_nats: float
    n_eff: float
    beta_star: float
    shannon_entropy_bits: float
    snr_ratio: float
    decision_state: str
    abstain_reason: str


@dataclass(frozen=True, slots=True)
class VoCComputeBudget:
    """Dynamic System-2 compute budget selected via Value-of-Computation (VoC)."""

    mcts_simulations: int
    mcts_depth: int
    token_budget: int
    regime_label: str
    expected_voc_nats: float
    skip_mcts: bool
    reason: str


def _gibbs_stats(shifted: np.ndarray, beta: float, num_eps: float) -> tuple[np.ndarray, float, float]:
    scaled = beta * shifted
    exp_u = np.exp(scaled)
    sum_exp = float(np.sum(exp_u))
    n = len(shifted)
    probs = (exp_u / sum_exp) if sum_exp > num_eps else (np.ones(n, dtype=np.float64) / max(1, n))
    h_nats = max(0.0, float(-np.sum(probs * np.log(probs + num_eps))))
    n_eff = float(math.exp(h_nats)) if n > 1 else 1.0
    return probs, h_nats, n_eff


def calibrate_gibbs_distribution(
    u_arr: np.ndarray,
    *,
    beta_min: float = 1.0,
    beta_max: float = 24.0,
    target_n_eff_min: float = 4.5,
    target_n_eff_max: float = 16.0,
) -> GibbsCalibrationResult:
    """Calibrates Gibbs inverse temperature beta* to escape near-uniform softmax saturation.

    On pools carrying genuine signal (score separation above background noise), beta* is found
    via bisection so effective perplexity N_eff = exp(H(p*)) targets [4.5, 10.0], placing Shannon
    entropy cleanly in ~[2.17, 3.32] bits for multi-candidate pools. On flat/OOD pools without
    discriminative signal, beta* stays at beta_min so N_eff -> N acts as an epistemic uncertainty signal.
    """
    arr = np.asarray(u_arr, dtype=np.float64).reshape(-1)
    n = len(arr)
    num_eps = CANONICAL_CONSTANTS.numerical_eps
    if n == 0:
        return GibbsCalibrationResult(
            probs=np.empty(0, dtype=np.float64),
            beta_star=beta_min,
            n_eff=0.0,
            shannon_entropy_bits=0.0,
            entropy_nats=0.0,
            snr_ratio=0.0,
            has_discriminative_signal=False,
        )
    if n == 1:
        u_val = float(arr[0])
        return GibbsCalibrationResult(
            probs=np.ones(1, dtype=np.float64),
            beta_star=beta_min,
            n_eff=1.0,
            shannon_entropy_bits=0.0,
            entropy_nats=0.0,
            snr_ratio=min(100.0, max(0.0, u_val / 1e-2)),
            has_discriminative_signal=u_val >= 0.12,
        )

    u_max = float(np.max(arr))
    u_med = float(np.median(arr))
    u_std = float(np.std(arr))
    sig_gap = u_max - u_med
    shifted = arr - u_max

    non_winners = arr[arr < max(CANONICAL_CONSTANTS.epistemic_gain_trigger, u_max * 0.65)]
    med_score = float(np.median(non_winners)) if len(non_winners) > 0 else float(np.min(arr))
    noise_std = float(np.std(non_winners)) if len(non_winners) > 1 else 0.0
    noise_floor = max(med_score, noise_std, 1e-2)
    snr_ratio = min(100.0, max(0.0, float(u_max / noise_floor)))

    has_signal = bool(u_max >= 0.12 and (sig_gap >= 0.04 or u_std >= 0.025))
    probs_base, h_nats_base, n_eff_base = _gibbs_stats(shifted, beta_min, num_eps)
    beta_star = float(beta_min)
    probs, h_nats, n_eff = probs_base, h_nats_base, n_eff_base

    if has_signal:
        target_eff = min(0.85 * float(n), max(target_n_eff_min, min(target_n_eff_max, 0.35 * float(n))))
        if n_eff_base > target_eff:
            lo, hi = float(beta_min), float(beta_max)
            for _ in range(20):
                mid = 0.5 * (lo + hi)
                _, _, mid_eff = _gibbs_stats(shifted, mid, num_eps)
                if mid_eff > target_eff:
                    lo = mid
                else:
                    hi = mid
            beta_star = hi
            probs, h_nats, n_eff = _gibbs_stats(shifted, beta_star, num_eps)

    # V362-H (v339 entropy regression, 0706acc): shannon_bits musi odpowiadać
    # ZKALIBROWANEMU rozkładowi (beta*) — tej samej parze co probs/n_eff/entropy_nats.
    # `h_nats_base` (beta=1.0) przywracał 5.97-bitową ścianę i omijał adaptacyjną
    # kalibrację Gibbsa (zmierzono: regime4 5.9812 bits ∉ [2.0, 4.2]).
    shannon_bits = max(0.0, h_nats / _LN2)
    return GibbsCalibrationResult(
        probs=probs,
        beta_star=round(float(beta_star), 4),
        n_eff=round(float(n_eff), 4),
        shannon_entropy_bits=round(float(shannon_bits), 4),
        entropy_nats=round(float(h_nats), 6),
        snr_ratio=round(float(snr_ratio), 4),
        has_discriminative_signal=has_signal,
    )


def select_epistemic_decision(
    *,
    max_score: float,
    gate_threshold: float,
    u_epist_nats: float,
    u_contra_nats: float,
    conflict_count: int,
    has_discriminative_signal: bool,
    pool_size: int,
    is_symbolic: bool = False,
    has_strong_graph: bool = False,
) -> tuple[str, str]:
    """Selects ADMIT / ABSTAIN_UNKNOWN / CONFLICT_ESCALATE from orthogonal uncertainty budgets."""
    if conflict_count > 0 or float(u_contra_nats) > CONTRADICTION_ESCALATE_FLOOR_NATS:
        return "CONFLICT_ESCALATE", "direct_claim_contradiction"
    if pool_size == 0:
        return "ABSTAIN_UNKNOWN", "empty_pool"
    if float(u_epist_nats) >= EPISTEMIC_ABSTAIN_THRESHOLD_NATS:
        return "ABSTAIN_UNKNOWN", "high_epistemic_ood_uncertainty"
    if not has_discriminative_signal and pool_size >= 4 and max_score < float(gate_threshold):
        return "ABSTAIN_UNKNOWN", "flat_noise_floor_ood"
    if max_score < float(gate_threshold) - CANONICAL_CONSTANTS.numerical_eps:
        return "ABSTAIN_UNKNOWN", "below_selective_threshold"
    return "ADMIT", "calibrated_evidence_admitted"


def decompose_retrieval_uncertainty(
    scores: np.ndarray,
    *,
    max_score: float,
    lemma_cov: float,
    jepa_query_novelty: float = 0.0,
    conflict_count: int = 0,
    conflict_strength: float = 0.0,
    gate_threshold: float = 0.40,
    is_symbolic: bool = False,
    has_strong_graph: bool = False,
) -> UncertaintyDecomposition:
    """Decomposes retrieval uncertainty into orthogonal aleatoric, epistemic, and contradiction nats."""
    arr = np.asarray(scores, dtype=np.float64).reshape(-1)
    calib = calibrate_gibbs_distribution(arr)
    n = len(arr)

    u_alea = float(calib.entropy_nats) if n > 1 else 0.0
    n_eff_ratio = max(0.0, min(1.0, (calib.n_eff - 1.0) / float(n - 1))) if n > 1 else 0.0
    eff_cov = 1.0 if (is_symbolic or has_strong_graph) else max(0.0, min(1.0, float(lemma_cov)))
    cov_evidence = -math.expm1(-3.0 * eff_cov) if eff_cov > 0.0 else 0.0
    cov_factor = eff_cov if (is_symbolic or has_strong_graph) else max(_DEFAULT_CONF_PROB_FLOOR, cov_evidence)
    novelty_clamped = max(0.0, min(2.0, float(jepa_query_novelty)))
    novelty_rate = 0.20 if (is_symbolic and calib.has_discriminative_signal) else 0.35
    novelty_factor = math.exp(-novelty_rate * novelty_clamped)
    score_clamped = max(_DEFAULT_CONF_PROB_FLOOR, min(1.0, float(max_score)))
    grounding_prob = max(
        _DEFAULT_CONF_PROB_FLOOR,
        score_clamped * (1.0 - CANONICAL_CONSTANTS.epistemic_gain_trigger * n_eff_ratio) * cov_factor * novelty_factor,
    )
    u_epist = max(0.0, float(-math.log(grounding_prob)))

    if conflict_count > 0:
        c_str = max(0.01, min(2.0, float(conflict_strength)))
        # Continuous conflict divergence over competing claim strength + cardinality
        u_contra = max(0.0, math.log1p(float(conflict_count)) + math.log1p(1.5 * c_str))
    else:
        u_contra = 0.0

    u_total = u_alea + u_epist + u_contra
    decision_state, abstain_reason = select_epistemic_decision(
        max_score=float(max_score),
        gate_threshold=float(gate_threshold),
        u_epist_nats=u_epist,
        u_contra_nats=u_contra,
        conflict_count=int(conflict_count),
        has_discriminative_signal=calib.has_discriminative_signal,
        pool_size=n,
        is_symbolic=is_symbolic,
        has_strong_graph=has_strong_graph,
    )
    return UncertaintyDecomposition(
        u_alea_nats=round(u_alea, 6),
        u_epist_nats=round(u_epist, 6),
        u_contra_nats=round(u_contra, 6),
        u_total_nats=round(u_total, 6),
        n_eff=calib.n_eff,
        beta_star=calib.beta_star,
        shannon_entropy_bits=calib.shannon_entropy_bits,
        snr_ratio=calib.snr_ratio,
        decision_state=decision_state,
        abstain_reason=abstain_reason,
    )


def allocate_compute_voc(
    *,
    max_cpof_severity: float,
    is_causal_or_mod: bool,
    decision_state: str,
    u_epist_nats: float,
    u_contra_nats: float,
    u_alea_nats: float,
    base_token_budget: int,
    configured_mcts_sims: int = 128,
) -> VoCComputeBudget:
    """Allocates System-2 MCTS simulations, depth, and token budget continuously via information-theoretic VoC & hazard log-barrier."""
    _ = (u_alea_nats, configured_mcts_sims)
    sev = max(0.0, min(1.0, float(max_cpof_severity)))
    ue = max(0.0, float(u_epist_nats))
    uc = max(0.0, float(u_contra_nats))
    u_voc = ue + float(VOC_CONTRA_WEIGHT) * uc
    psi_hazard = -math.log(max(CANONICAL_CONSTANTS.numerical_eps, 1.0 - sev))
    expected_voc = round(u_voc + psi_hazard, 4)

    if (
        u_voc <= 0.22
        and sev <= 0.05
        and not is_causal_or_mod
        and decision_state != "CONFLICT_ESCALATE"
    ):
        compact_budget = max(384, min(int(base_token_budget), int(round(float(base_token_budget) * 0.65))))
        return VoCComputeBudget(
            mcts_simulations=0,
            mcts_depth=0,
            token_budget=int(compact_budget),
            regime_label="ROUTINE_FAST",
            expected_voc_nats=expected_voc,
            skip_mcts=True,
            reason="low_risk_crystallized_fast_path",
        )

    # Smooth monotonic VoC response over operational [0.22, 1.40]+ nats uncertainty range
    u_mid = 0.65 if float(VOC_U_MIN_NATS) > 0.70 else float(VOC_U_MIN_NATS)
    sig = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, 2.8 * (u_voc - u_mid)))))
    raw_sims = float(VOC_SIMS_FLOOR) + float(VOC_SIMS_CEIL - VOC_SIMS_FLOOR) * sig + min(24.0, 12.0 * psi_hazard)
    if is_causal_or_mod:
        raw_sims += 8.0
    sims = max(VOC_SIMS_FLOOR, min(VOC_SIMS_CEIL, int(math.floor(raw_sims))))

    if uc >= 1.0:
        sims = VOC_SIMS_CEIL

    depth = 4 if sims >= 160 else (3 if sims >= 80 else 2)
    is_deep = (
        sev >= 0.55
        or uc >= 0.50
        or decision_state == "CONFLICT_ESCALATE"
        or (is_causal_or_mod and u_voc >= 1.50)
    )
    regime_label = "DEEP_COUNTERFACTUAL" if is_deep else "MODERATE_SEARCH"
    budget = (
        min(4096, max(int(base_token_budget), int(round(base_token_budget * 1.25))))
        if is_deep
        else int(base_token_budget)
    )
    reason = (
        "high_hazard_or_conflict_requires_deep_rollout"
        if is_deep
        else "moderate_uncertainty_or_causal_verification"
    )
    return VoCComputeBudget(
        mcts_simulations=int(sims),
        mcts_depth=int(depth),
        token_budget=int(budget),
        regime_label=regime_label,
        expected_voc_nats=expected_voc,
        skip_mcts=False,
        reason=reason,
    )


def conformal_selective_threshold(
    *,
    base_threshold: float,
    adverse_rate: float,
    u_epist_nats: float = 0.0,
    u_contra_nats: float = 0.0,
    jepa_divergence: float = 0.0,
    low_band: float | None = None,
    high_band: float | None = None,
) -> tuple[float, float]:
    """Split-conformal selective threshold replacing fixed additive explore/noise shifts."""
    lo = CANONICAL_CONSTANTS.homeo_band_min if low_band is None else float(low_band)
    hi = CANONICAL_CONSTANTS.homeo_band_max if high_band is None else float(high_band)
    adv = max(0.0, min(1.0, float(adverse_rate)))
    j_div = max(0.0, min(2.0, float(jepa_divergence)))
    epist = max(0.0, min(4.0, float(u_epist_nats)))
    contra = max(0.0, min(4.0, float(u_contra_nats)))

    # Tightening quantile under high contradiction / adverse error; controlled widening only on benign surprise.
    nonconformity_tighten = 0.055 * adv + 0.025 * math.tanh(contra) + 0.015 * math.tanh(max(0.0, epist - 1.5))
    surprise_relax = 0.035 * math.tanh(j_div) * max(0.0, 1.0 - 1.5 * adv)
    margin = round(nonconformity_tighten - surprise_relax, 6)
    calibrated = round(max(lo, min(hi, float(base_threshold) + margin)), 4)
    return calibrated, margin

"""Self-Calibrating Retrieval Engine (PAVA isotonic calibration — V205).

Delegates `IsotonicCalibrator` and statistical metrics to `isotonic_calibrator.py`
while providing `CalibrationEngine` and drift protection management.
"""





DRIFT_REPORT_KEY = "atlas:calibration:drift_report"
QUERY_RING_BUFFER_KEY = "atlas:calibration:query_ring_buffer"

def is_symbolic_or_identifier(q: str) -> bool:
    """Classifies query as symbolic/identifier vs natural prose (V72.8 - B1 / V109.6 AGI Guard)."""
    if not q:
        return False
    q_clean = q.strip()
    if q_clean.startswith(("[IMPORTANT:", "[SYSTEM", "<system", "<SYSTEM", "[Message] timestamp=")):
        return False
    if " " not in q_clean:
        return len(q_clean) > 3 or any(ch in q_clean for ch in (":", "_", "-"))
    tokens = q_clean.split()
    first_tok = tokens[0]
    if any(ch in first_tok for ch in (":", "_", "-")) and not first_tok.endswith(":"):
        return True
    if any("__" in tok or (":" in tok and not tok.endswith(":") and not tok.startswith(("http:", "https:"))) for tok in tokens):
        return True
    if len(tokens) <= 3 and not q_clean.endswith("?") and any(ch in q_clean for ch in (":", "_", "-")):
        return True
    return False

def pava(y: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    """Isotonic regression via scikit-learn IsotonicRegression(out_of_bounds='clip')."""
    y_arr = np.asarray(y, dtype=np.float64)
    if len(y_arr) <= 1:
        return y_arr
    w_arr = np.ones(len(y_arr), dtype=np.float64) if w is None else np.asarray(w, dtype=np.float64)
    x_idx = np.arange(len(y_arr), dtype=np.float64)
    iso = IsotonicRegression(increasing=True, out_of_bounds="clip")
    return np.asarray(iso.fit_transform(x_idx, y_arr, sample_weight=w_arr), dtype=np.float64)

def brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Calculates Brier score: mean squared error of predicted probabilities."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_prob, dtype=np.float64)
    return float(np.mean((yp - yt) ** 2))

def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Calculates Expected Calibration Error (ECE) across uniform probability bins via np.histogram."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_prob, dtype=np.float64)
    n = len(yt)
    if n == 0:
        return 0.0
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    counts, _ = np.histogram(yp, bins=bin_edges)
    conf_sums, _ = np.histogram(yp, bins=bin_edges, weights=yp)
    acc_sums, _ = np.histogram(yp, bins=bin_edges, weights=yt)
    mask = counts > 0
    confs = conf_sums[mask] / counts[mask]
    accs = acc_sums[mask] / counts[mask]
    return float(np.sum((counts[mask] / n) * np.abs(accs - confs)))

def roc_auc_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Area Under the ROC Curve via Wilcoxon-Mann-Whitney rank sum test in pure numpy."""
    yt = np.asarray(y_true, dtype=np.int32)
    ys = np.asarray(y_score, dtype=np.float64)
    pos = ys[yt == 1]
    neg = ys[yt == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 1.0
    neg_sorted = np.sort(neg)
    left = np.searchsorted(neg_sorted, pos, side="left")
    right = np.searchsorted(neg_sorted, pos, side="right")
    count = float(np.sum(left + 0.5 * (right - left)))
    return float(count / (len(pos) * len(neg)))


class KSResult(float):
    """Two-sample Kolmogorov-Smirnov test result."""

    statistic: float
    pvalue: float

    def __new__(cls, statistic: float, pvalue: float):
        obj = super().__new__(cls, statistic)
        obj.statistic = float(statistic)
        obj.pvalue = float(pvalue)
        return obj

    def __iter__(self):
        yield self.statistic
        yield self.pvalue

    def __repr__(self) -> str:
        return f"KSResult(statistic={self.statistic:.4f}, pvalue={self.pvalue:.4e})"


@dataclass(slots=True)
class IsotonicCalibrator:
    """Piecewise-linear isotonic curve and scale-invariant acceptance rule."""

    knots_x: list[float] = field(default_factory=list)
    knots_y: list[float] = field(default_factory=list)
    reference_scores_sample: list[float] = field(default_factory=list)
    optimal_threshold: float | None = None
    optimal_margin: float | None = None
    threshold_selection_reason: str | None = None
    margin_selection_reason: str | None = None
    min_precision_target: float = 0.50
    cost_fp: float = 1.0
    cost_fn: float = 1.0
    version_id: str = "pava"
    created_at: float = field(default_factory=time.time)
    metrics: dict[str, Any] = field(default_factory=dict)
    by_type: dict[str, dict[str, Any]] = field(default_factory=dict)
    multivariate_prior: dict[str, Any] | None = None
    sha256: str = ""
    n_samples: int = 0
    active_sensing: Any = None

    def __post_init__(self) -> None:
        if self.threshold_selection_reason is None:
            self.threshold_selection_reason = "learned" if self.optimal_threshold is not None else "no_candidate_fallback"
        if self.margin_selection_reason is None:
            self.margin_selection_reason = "learned" if self.optimal_margin is not None else "no_candidate_fallback"

    def get_threshold(self, query_type: str | None = None, default: float | None = None) -> float:
        """Returns calibrated threshold for query_type if published, else unified structural prior."""
        fallback = float(default) if default is not None else resolve_score(self.optimal_threshold, default=0.50)

        if query_type and query_type in self.by_type:
            type_cfg = self.by_type[query_type]
            if (
                type_cfg.get("is_published")
                and type_cfg.get("optimal_threshold") is not None
                and type_cfg.get("threshold_selection_reason") == "learned"
            ):
                return float(type_cfg["optimal_threshold"])
            return fallback

        if (
            self.optimal_threshold is not None
            and self.optimal_threshold > 0.0
            and self.threshold_selection_reason == "learned"
        ):
            return self.optimal_threshold
        return fallback

    def fit(
        self,
        scores: np.ndarray,
        labels: np.ndarray,
        margins: np.ndarray | None = None,
        sample_weight: np.ndarray | None = None,
        n_bins: int = 12,
        seed: int = 42,
    ) -> dict[str, float | None]:
        """Fits regularized PAVA curve on training scores and labels."""
        scores_arr = np.asarray(scores, dtype=np.float64)
        labels_arr = np.asarray(labels, dtype=np.float64)
        margins_arr = np.asarray(margins, dtype=np.float64) if margins is not None else np.zeros_like(scores_arr)
        weights_arr = np.asarray(sample_weight, dtype=np.float64) if sample_weight is not None else None

        q_edges = np.unique(np.quantile(scores_arr, np.linspace(0.0, 1.0, n_bins + 1)))
        bin_x: list[float] = []
        bin_y: list[float] = []
        bin_w: list[float] = []

        for i in range(len(q_edges) - 1):
            low, high = q_edges[i], q_edges[i + 1]
            mask = (scores_arr >= low) & (scores_arr <= high if i == len(q_edges) - 2 else scores_arr < high)
            if np.any(mask):
                bin_x.append(float(np.mean(scores_arr[mask])))
                if weights_arr is not None:
                    w_sub = weights_arr[mask]
                    if np.sum(w_sub) > 0:
                        bin_y.append(float(np.average(labels_arr[mask], weights=w_sub)))
                        bin_w.append(float(np.sum(w_sub)))
                    else:
                        bin_y.append(float(np.mean(labels_arr[mask])))
                        bin_w.append(float(np.sum(mask)))
                else:
                    bin_y.append(float(np.mean(labels_arr[mask])))
                    bin_w.append(float(np.sum(mask)))

        knots_x_arr = np.array(bin_x, dtype=np.float64)
        bin_w_arr = np.array(bin_w, dtype=np.float64)
        knots_y_arr = pava(np.array(bin_y, dtype=np.float64), bin_w_arr)

        # Deduplicate knots that collide at 4-decimal rounding precision so knots_x is strictly increasing.
        merged_x: list[float] = []
        merged_y_num: list[float] = []
        merged_w: list[float] = []
        for raw_x, raw_y, raw_w in zip(knots_x_arr, knots_y_arr, bin_w_arr, strict=True):
            rx = round(float(raw_x), 4)
            w_val = max(1e-9, float(raw_w))
            if merged_x and rx <= merged_x[-1]:
                merged_y_num[-1] += float(raw_y) * w_val
                merged_w[-1] += w_val
            else:
                merged_x.append(rx)
                merged_y_num.append(float(raw_y) * w_val)
                merged_w.append(w_val)
        if merged_x:
            avg_y = np.array([num / w_tot for num, w_tot in zip(merged_y_num, merged_w, strict=True)], dtype=np.float64)
            mono_y = pava(avg_y, np.array(merged_w, dtype=np.float64))
            self.knots_x = merged_x
            self.knots_y = [round(float(y), 4) for y in mono_y]
        else:
            self.knots_x = []
            self.knots_y = []

        # Vectorized optimal threshold selection
        pos_mask = (labels_arr >= 0.5)[:, None]
        thresh_grid = np.round(np.arange(0.05, 1.105, 0.01), 2)
        acc_mat = scores_arr[:, None] >= thresh_grid[None, :]
        tp_arr = np.sum(acc_mat & pos_mask, axis=0)
        fp_arr = np.sum(acc_mat & (~pos_mask), axis=0)
        fn_arr = np.sum((~acc_mat) & pos_mask, axis=0)
        tot_arr = tp_arr + fp_arr
        safe_tot = np.where(tot_arr > 0, tot_arr, 1)
        prec_arr = np.where(tot_arr > 0, tp_arr / safe_tot, 0.0)
        rec_arr = tp_arr / np.maximum(1, tp_arr + fn_arr)
        cost_arr = fp_arr * self.cost_fp + fn_arr * self.cost_fn

        valid_idx = np.where((tp_arr > 0) & (prec_arr > self.min_precision_target))[0]
        if len(valid_idx) > 0:
            costs = cost_arr[valid_idx]
            recs = rec_arr[valid_idx]
            best_i = valid_idx[np.lexsort((-recs, costs))[0]]
            self.optimal_threshold = float(thresh_grid[best_i])
        else:
            self.optimal_threshold = None
        self.threshold_selection_reason = "learned" if self.optimal_threshold is not None else "no_candidate_fallback"

        # Vectorized optimal margin selection
        cand_margins = np.round(np.arange(0.01, 0.25, 0.01), 4)
        m_mat = margins_arr[:, None] >= cand_margins[None, :]
        m_tp = np.sum(m_mat & pos_mask, axis=0)
        m_fp = np.sum(m_mat & (~pos_mask), axis=0)
        m_fn = np.sum((~m_mat) & pos_mask, axis=0)
        m_tot = m_tp + m_fp
        safe_m_tot = np.where(m_tot > 0, m_tot, 1)
        m_prec = np.where(m_tot > 0, m_tp / safe_m_tot, 0.0)
        m_rec = m_tp / np.maximum(1, m_tp + m_fn)
        m_denom = m_prec + m_rec
        m_f1 = np.divide(2.0 * m_prec * m_rec, m_denom, out=np.zeros_like(m_denom), where=m_denom > 1e-6)

        valid_m_idx = np.where((m_tp > 0) & (m_prec > self.min_precision_target))[0]
        if len(valid_m_idx) > 0:
            best_m_i = valid_m_idx[np.argmax(m_f1[valid_m_idx])]
            if m_f1[best_m_i] > 0.0:
                self.optimal_margin = float(cand_margins[best_m_i])
            else:
                self.optimal_margin = None
        else:
            self.optimal_margin = None
        self.margin_selection_reason = "learned" if self.optimal_margin is not None else "no_candidate_fallback"
        self.version_id = f"pava_{int(time.time())}"
        self.reference_scores_sample = [round(float(s), 4) for s in np.quantile(scores_arr, np.linspace(0.0, 1.0, 50))]

        p_train = self.predict_proba(scores_arr)
        labels_eval = (labels_arr >= 0.5).astype(np.int32)
        self.metrics = {
            "n_train": len(scores_arr),
            "brier_raw": round(brier_score(labels_eval, scores_arr), 4),
            "brier_calibrated": round(brier_score(labels_eval, p_train), 4),
            "ece_raw": round(expected_calibration_error(labels_eval, scores_arr), 4),
            "ece_calibrated": round(expected_calibration_error(labels_eval, p_train), 4),
            "auc_raw": round(roc_auc_score(labels_eval, scores_arr), 4),
            "auc_calibrated": round(roc_auc_score(labels_eval, p_train), 4),
            "optimal_threshold": self.optimal_threshold, "optimal_margin": self.optimal_margin,
        }
        self._update_digest()
        return self.metrics

    def predict_proba(
        self,
        scores: np.ndarray | float | list[float],
        query_type: str | None = None,
        x_multivariate: np.ndarray | list[float] | None = None,
    ) -> np.ndarray | float:
        """Maps cosine similarity scores to calibrated hit probabilities via native np.interp."""
        if query_type and self.by_type and query_type in self.by_type:
            type_cfg = self.by_type[query_type]
            if hasattr(type_cfg, "get"):
                knots_x = type_cfg.get("knots_x") or self.knots_x
                knots_y = type_cfg.get("knots_y") or self.knots_y
            elif hasattr(type_cfg, "predict_proba"):
                return type_cfg.predict_proba(scores, x_multivariate=x_multivariate)
            else:
                knots_x, knots_y = self.knots_x, self.knots_y
        elif self.by_type and (not self.knots_x or not self.knots_y):
            fallback_type = "prose" if "prose" in self.by_type else next(iter(self.by_type), None)
            type_cfg = self.by_type.get(fallback_type) if fallback_type is not None else None
            if type_cfg is None:
                knots_x, knots_y = self.knots_x, self.knots_y
            elif hasattr(type_cfg, "get"):
                knots_x = type_cfg.get("knots_x") or self.knots_x
                knots_y = type_cfg.get("knots_y") or self.knots_y
            elif hasattr(type_cfg, "predict_proba"):
                return type_cfg.predict_proba(scores, x_multivariate=x_multivariate)
            else:
                knots_x, knots_y = self.knots_x, self.knots_y
        else:
            knots_x, knots_y = self.knots_x, self.knots_y

        is_scalar = isinstance(scores, (int, float)) or np.isscalar(scores)
        arr = np.asarray(scores, dtype=np.float64)
        if not knots_x or not knots_y:
            p_iso = np.clip(arr, 0.0, 1.0)
        else:
            p_iso = np.clip(np.interp(arr, knots_x, knots_y, left=knots_y[0], right=knots_y[-1]), 0.0, 1.0)
        if is_scalar:
            p_iso = float(p_iso)

        if x_multivariate is not None and self.multivariate_prior:
            alpha = float(self.multivariate_prior.get("alpha", 0.70))
            if "weights" in self.multivariate_prior:
                weights = np.asarray(self.multivariate_prior.get("weights", []), dtype=np.float64)
                bias = float(self.multivariate_prior.get("bias", 0.0))
            else:
                weights = np.asarray(
                    [
                        self.multivariate_prior.get("w_dense", 0.0),
                        self.multivariate_prior.get("w_sparse", 0.0),
                        self.multivariate_prior.get("w_margin", 0.0),
                        self.multivariate_prior.get("w_len", 0.0),
                    ],
                    dtype=np.float64,
                )
                bias = float(self.multivariate_prior.get("b", self.multivariate_prior.get("bias", 0.0)))
            x_arr = np.asarray(x_multivariate, dtype=np.float64)
            if len(weights) == (x_arr.shape[-1] if x_arr.ndim > 0 else len(x_arr)):
                z = np.clip(np.dot(x_arr, weights) + bias, -30.0, 30.0)
                p_multi = 1.0 / (1.0 + np.exp(-z))
                res = np.clip(alpha * p_iso + (1.0 - alpha) * p_multi, 0.0, 1.0)
                return float(res) if is_scalar else res
        return p_iso

    transform_probability = predict_proba


    def _update_digest(self) -> None:
        raw = native_json.dumps_str(
            {
                "knots_x": self.knots_x, "knots_y": self.knots_y,
                "optimal_threshold": self.optimal_threshold, "optimal_margin": self.optimal_margin,
                "threshold_selection_reason": self.threshold_selection_reason,
                "margin_selection_reason": self.margin_selection_reason, "by_type": self.by_type,
                "multivariate_prior": self.multivariate_prior, "version_id": self.version_id,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        self.sha256 = hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:  # Boundary I/O: calibration JSON artifact export
        return asdict(self)  # Boundary serialize: calibration artifact JSON export

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> IsotonicCalibrator:  # Boundary I/O: calibration JSON artifact import
        raw_thresh = data.get("optimal_threshold")
        raw_margin = data.get("optimal_margin")
        thresh_reason = data.get("threshold_selection_reason")
        margin_reason = data.get("margin_selection_reason")

        if raw_thresh is None:
            opt_thresh = None
            if thresh_reason not in ("learned", "no_candidate_fallback"):
                thresh_reason = "no_candidate_fallback"
        elif thresh_reason == "learned":
            opt_thresh = float(raw_thresh)
        else:
            opt_thresh = None
            thresh_reason = "no_candidate_fallback"

        if raw_margin is None:
            opt_margin = None
            if margin_reason not in ("learned", "no_candidate_fallback"):
                margin_reason = "no_candidate_fallback"
        elif margin_reason == "learned":
            opt_margin = float(raw_margin)
        else:
            opt_margin = None
            margin_reason = "no_candidate_fallback"

        by_type_data = dict(data.get("by_type", {}))
        for _q_type, type_cfg in by_type_data.items():
            if hasattr(type_cfg, "get"):
                t_reason = type_cfg.get("threshold_selection_reason")
                if t_reason not in ("learned", "no_candidate_fallback"):
                    type_cfg["threshold_selection_reason"] = "no_candidate_fallback"
                if type_cfg.get("optimal_threshold") is not None and type_cfg.get("threshold_selection_reason") != "learned":
                    type_cfg["optimal_threshold"] = None
                m_reason = type_cfg.get("margin_selection_reason")
                if m_reason not in ("learned", "no_candidate_fallback"):
                    type_cfg["margin_selection_reason"] = "no_candidate_fallback"
                if type_cfg.get("optimal_margin") is not None and type_cfg.get("margin_selection_reason") != "learned":
                    type_cfg["optimal_margin"] = None
        return cls(
            knots_x=data.get("knots_x", []),
            knots_y=data.get("knots_y", []),
            reference_scores_sample=data.get("reference_scores_sample", []),
            optimal_threshold=opt_thresh,
            optimal_margin=opt_margin,
            threshold_selection_reason=thresh_reason,
            margin_selection_reason=margin_reason,
            min_precision_target=float(data.get("min_precision_target", 0.50)),
            cost_fp=float(data.get("cost_fp", 1.0)),
            cost_fn=float(data.get("cost_fn", 1.0)),
            version_id=str(data.get("version_id", "pava_loaded")),
            created_at=float(data.get("created_at", time.time())),
            metrics=dict(data.get("metrics", {})),
            by_type=by_type_data,
            multivariate_prior=data.get("multivariate_prior"),
            sha256=str(data.get("sha256", "")),
            n_samples=int(data.get("n_samples") or 0),
        )

    def save_artifact(self, path: Any, extra_fields: dict[str, Any] | None = None) -> Any:  # Boundary I/O: JSON artifact write
        self._update_digest()
        payload_dict = self.to_dict()  # Boundary serialize: JSON artifact write
        if extra_fields:
            payload_dict.update(extra_fields)
        return get_checkpoint_store().save_json_atomic(path, payload_dict)

    @classmethod
    def load_artifact(cls, path: Any) -> IsotonicCalibrator:
        raw = get_checkpoint_store().load_json_dict(path)
        if raw is None:
            raise FileNotFoundError(f"Calibration artifact unreadable: {path}")
        return cls.from_dict(raw)


class CalibrationEngine:
    """Cognitive Calibration and Drift Protection Manager (V72.8/V93/V205)."""

    # V330-C F-09: twardy kontrakt przedziałów progów (min/max per typ query).
    # Refit NIGDY nie może opublikować progów spoza tych przedziałów (zakaz
    # degeneracji [0, 100%] admission); walidacja działa na LOAD (bounds guard)
    # i na każdym commicie refitu (commit_refit). Klucz "_global" = próg ogólny.
    HARD_THRESHOLD_BOUNDS: dict[str, tuple[float, float]] = {
        "prose": (0.10, 0.85),
        "symbolic": (0.15, 0.92),
        "_global": (0.10, 0.90),
    }
    BOUNDS_MIN_WIDTH: float = 0.05

    def __init__(
        self,
        artifact_path: Any | None = None,
        enabled: bool = False,
        ks_drift_threshold: float = 0.15,
        min_brier_improvement: float = 0.01,
    ):
        self.enabled = enabled
        self.ks_drift_threshold = ks_drift_threshold
        self.min_brier_improvement = min_brier_improvement
        self.artifact_path: Any | None = artifact_path
        self.calibrator: IsotonicCalibrator | None = None
        self._last_error: str = ""

        if artifact_path is not None:
            art = artifact_path
            if get_checkpoint_store().path_is_file(art):
                try:
                    self.calibrator = self.load_validated_artifact(art)
                except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
                    self._last_error = str(exc)

    @classmethod
    def bounds_guard(cls, payload: dict[str, Any]) -> list[str]:  # Boundary I/O: calibration JSON artifact validator
        """Twarda bramka kontraktu kalibracji (V330-C F-09). Zwraca listę naruszeń.

        Odmawia: degenerujących przedziałów [0, 100%], opublikowanych progów poza
        przedziałem typu, niezadeklarowanych typów, brakującej wersji/szy/
        licznika próbek oraz nie-monotonicznych / pozaskalowych węzłów PAVA.
        """
        violations: list[str] = []
        bounds = dict(cls.HARD_THRESHOLD_BOUNDS)
        declared: dict[Any, Any] = {}
        if hasattr(payload.get("threshold_bounds"), "items"):
            declared = dict(payload["threshold_bounds"])
        for q_type, val in declared.items():
            if isinstance(val, (list, tuple)) and len(val) == 2:
                bounds[str(q_type)] = (float(val[0]), float(val[1]))
        for q_type, (low, high) in bounds.items():
            if not (np.isfinite(low) and np.isfinite(high)):
                violations.append(f"non_finite_bounds:{q_type}")
            elif low <= 0.0 or high >= 1.0 or (high - low) < cls.BOUNDS_MIN_WIDTH:
                violations.append(f"degenerate_declared_bounds:{q_type}")
        if not (payload.get("version") or payload.get("version_id")):
            violations.append("missing_version")
        if not str(payload.get("sha256") or ""):
            violations.append("missing_sha256")
        n_samples = payload.get("n_samples")
        if not isinstance(n_samples, (int, float)) or isinstance(n_samples, bool) or n_samples < 0:
            violations.append("invalid_n_samples")
        knots_x = list(payload.get("knots_x") or [])
        knots_y = list(payload.get("knots_y") or [])
        if knots_x or knots_y:
            if len(knots_x) != len(knots_y) or not knots_x:
                violations.append("knots_shape_mismatch")
            else:
                xs = np.asarray(knots_x, dtype=float)
                ys = np.asarray(knots_y, dtype=float)
                if not (bool(np.all(np.isfinite(xs))) and bool(np.all(np.isfinite(ys)))):
                    violations.append("knots_non_finite")
                else:
                    if len(xs) > 1 and bool(np.any(np.diff(xs) <= 0.0)):
                        violations.append("knots_not_strictly_increasing")
                    if float(ys.min()) < -1e-9 or float(ys.max()) > 1.0 + 1e-9:
                        violations.append("knots_out_of_unit_interval")
        global_thr = payload.get("optimal_threshold")
        if global_thr is not None and payload.get("threshold_selection_reason") == "learned":
            low, high = bounds.get("_global", (0.10, 0.90))
            if not (low - 1e-9 <= float(global_thr) <= high + 1e-9):
                violations.append(f"global_threshold_out_of_bounds:{float(global_thr):.4f}")
        by_type: dict[Any, Any] = {}
        if hasattr(payload.get("by_type"), "items"):
            by_type = dict(payload["by_type"])
        for q_type, type_cfg in by_type.items():
            if not hasattr(type_cfg, "get"):
                violations.append(f"malformed_type_cfg:{q_type}")
                continue
            if q_type not in cls.HARD_THRESHOLD_BOUNDS:
                violations.append(f"undeclared_query_type:{q_type}")
            if not (type_cfg.get("is_published") and type_cfg.get("threshold_selection_reason") == "learned"):
                continue
            thr = type_cfg.get("optimal_threshold")
            if thr is None:
                violations.append(f"published_without_threshold:{q_type}")
                continue
            thr = float(thr)
            low, high = bounds.get(q_type, (0.10, 0.90))
            if not np.isfinite(thr):
                violations.append(f"threshold_non_finite:{q_type}")
            elif not (low - 1e-9 <= thr <= high + 1e-9):
                violations.append(f"threshold_out_of_bounds:{q_type}:{thr:.4f}")
        return violations

    @classmethod
    def validate_artifact(cls, path: Any) -> tuple[bool, list[str]]:
        """Czyta artefakt z dysku i przepuszcza go przez `bounds_guard`."""
        try:
            raw = get_checkpoint_store().load_json_dict(path)
            if raw is None:
                raise FileNotFoundError(str(path))
        except (OSError, ValueError, TypeError) as exc:
            return False, [f"unreadable_artifact:{exc}"]
        violations = cls.bounds_guard(raw)
        return (not violations), violations

    @classmethod
    def load_validated_artifact(cls, path: Any) -> IsotonicCalibrator | None:
        """Load pod kontrolą bramki bounds: wada = jawny zwrot None i stan dormant."""
        ok, _violations = cls.validate_artifact(path)
        if not ok:
            return None
        return IsotonicCalibrator.load_artifact(path)

    def commit_refit(self, calibrator: IsotonicCalibrator, artifact_path: Any, extra_fields: dict[str, Any] | None = None) -> Any:  # Boundary I/O: JSON artifact commit
        """Refit zapisuje TYLKO pod kontrolą bramki (V330-C F-09); odrzucenie = ValueError."""
        payload = calibrator.to_dict()  # Boundary serialize: calibration bounds check dict
        if extra_fields:
            payload.update(extra_fields)
        violations = self.bounds_guard(payload)
        if violations:
            raise ValueError("calibration refit rejected by bounds guard: " + "; ".join(violations))
        target = calibrator.save_artifact(artifact_path, extra_fields)
        self.calibrator = calibrator
        self.enabled = True
        self.artifact_path = target
        return target

    def get_threshold(self, query_type: str | None = None, default: float | None = None) -> float:
        """Returns active retrieval threshold (calibrated if enabled & valid, else type-calibrated base prior)."""
        base_prior = 0.20 if str(query_type or "").lower() == "symbolic" else 0.12
        fallback = base_prior if default is None else float(default)
        if not self.enabled or self.calibrator is None:
            return fallback
        return self.calibrator.get_threshold(query_type=query_type, default=fallback)


    def predict_proba(
        self,
        score: float | np.ndarray,
        query_type: str | None = None,
        x_multivariate: list[float] | np.ndarray | None = None,
    ) -> float | np.ndarray:
        """Calculates calibrated hit probability using PAVA knots and multivariate logistic prior."""
        if not self.enabled or self.calibrator is None:
            return score
        return self.calibrator.predict_proba(score, query_type=query_type, x_multivariate=x_multivariate)



"""Inkrementalny producent kalibracji bramek prefetch (V330-C F-09 / V356 Arrow-only).

Zamyka pętlę: telemetria lakehouse (UnifiedArrowRing Parquet/WAL) -> pary
(score, akceptacja, typ zapytania) -> refit PAVA -> zapis artefaktu WYŁĄCZNIE
przez bramkę bounds (`CalibrationEngine.commit_refit`). Warunki NOOP dają
czysty stan bazowy bez dryfu: za mało próbek, przekroczony budżet czasu,
brak danych z obu klas. Każda ścieżka błędu loguje JAWNIE (WARNING + stan) —
zero cichego swallow (doktryna, filar III).

Proweniencja próbek score (uczciwość danych, nie dekoracja):
  * ``exact``          - rzeczywisty top fused score bramki (`gate_top_score`),
                         logowany od V330-C w ścieżce admit/skip;
  * ``censored_lower`` - admit historyczny: score >= użyty próg (dolne ograniczenie);
  * ``censored_upper`` - skip merytoryczny: score < użyty próg (górne ograniczenie).
Progi per typ są opublikowane TYLKO gdy typ ma >= MIN_TYPED_SAMPLES par ``exact``
z obiema klasami — cenzura nigdy nie udaje nauczonego progu.
"""





MIN_CALIB_SAMPLES = 50          # cała pętla: poniżej = NOOP, stan bazowy bez dryfu
MIN_TYPED_SAMPLES = 20          # publikacja progu per typquery: minimalna liczba par exact
REFIT_BUDGET_MS = 250.0         # twardy budżet czasu jednej iteracji hooka
TAIL_BYTES = 8 * 1024 * 1024    # bounded tail - nigdy pełny plik
WINDOW_S = 30.0 * 24 * 3600.0   # okno czasowe próbek kalibracyjnych
ARTIFACT_VERSION = "pava-v330c"

_NON_DECISION_REASONS = frozenset({
    "system_notification", "casual_greeting", "empty_query", "empty_query_hot",
    "continuation_prompt", "policy_skip", "structural_skip", "empty_pool",
})

_SAFE = (OSError, KeyError, ValueError, TypeError, AttributeError)


class CalibrationRefitResult(TypedDict, total=False):
    """Typed output of calibration refit and artifact bootstrap operations."""

    status: str
    action: str
    n_samples: int
    published_types: list[str]
    elapsed_ms: float
    violations: list[str]
    artifact_path: str
    sha256: str
    telemetry_stats: dict[str, int]
    data_quality: dict[str, int]
    error: str


def artifact_schema_fields(  # Boundary I/O: JSON calibration artifact schema payload
    calibrator: IsotonicCalibrator,
    pairs: Sequence[CalibrationPairEnvelope],
) -> dict[str, Any]:
    """Uzupełnia mapę `to_dict()` o pola kontraktu artefaktu F-09 (version/timestamp/n_samples/bounds)."""
    exact = sum(1 for p in pairs if p.provenance == "exact")
    return {
        "version": ARTIFACT_VERSION,
        "timestamp": float(time.time()),
        "n_samples": int(len(pairs)),
        "threshold_bounds": {k: [float(v[0]), float(v[1])] for k, v in CalibrationEngine.HARD_THRESHOLD_BOUNDS.items()},
        "data_quality": {
            "n_pairs_total": int(len(pairs)),
            "n_pairs_exact": int(exact),
            "n_pairs_censored": int(len(pairs) - exact),
            "provenance": "UnifiedArrowRing telemetry lakehouse",
        },
    }


def read_calibration_pairs(
    metrics_path: str | None = None,
    *,
    window_s: float = WINDOW_S,
    tail_bytes: int = TAIL_BYTES,
    max_records: int = 50_000,
) -> tuple[list[CalibrationPairEnvelope], dict[str, int]]:
    """Delegates calibration pair collection to injected Ring 4 `CalibrationSource` (0 cross-ring import)."""
    source = get_calibration_source()
    if source is None:
        return [], {"records": 0, "used": 0, "dropped": 0, "bad_lines": 0, "missing": 0}
    return source.read_calibration_pairs(metrics_path, window_s=window_s, tail_bytes=tail_bytes, max_records=max_records)


def _fit_group(rows: Sequence[CalibrationPairEnvelope], calibrator: IsotonicCalibrator | None = None) -> IsotonicCalibrator | None:
    """Run PAVA fit on one group; None when the group lacks both classes."""
    if not rows:
        return None
    labels = np.asarray([r.label for r in rows], dtype=float)
    if labels.min() >= labels.max():
        return None
    cal = calibrator or IsotonicCalibrator()
    scores = np.asarray([r.score for r in rows], dtype=float)
    cal.fit(scores, labels)
    return cal


def refit_calibration_engine(
    engine: CalibrationEngine | None,
    artifact_path: Any | None = None,
    *,
    metrics_path: str | None = None,
    min_samples: int = MIN_CALIB_SAMPLES,
    min_typed_samples: int = MIN_TYPED_SAMPLES,
    budget_ms: float = REFIT_BUDGET_MS,
) -> CalibrationRefitResult:
    """Jedna inkrementalna iteracja refitu po konsolidacji (hook `sleep.py`).

    Zwraca jawny rezultat: ``status`` w {committed, noop_insufficient_samples,
    noop_budget_exceeded, rejected_bounds, failed}; nigdy cichy wyjątek.
    """
    t0 = time.perf_counter()
    target = artifact_path if artifact_path is not None else canonical_artifact_path()
    res: dict[str, Any] = {
        "status": "unknown", "action": "noop", "n_samples": 0, "published_types": [],
        "elapsed_ms": 0.0, "violations": [], "artifact_path": str(target), "sha256": "",
    }
    try:
        pairs, stats = read_calibration_pairs(metrics_path)
        res["n_samples"] = len(pairs)
        res["telemetry_stats"] = stats
        elapsed_collect_ms = (time.perf_counter() - t0) * 1000.0
        if len(pairs) < int(min_samples):
            res["status"] = "noop_insufficient_samples"
            res["action"] = "noop"
            res["elapsed_ms"] = (time.perf_counter() - t0) * 1000.0
            return res
        if elapsed_collect_ms >= float(budget_ms):
            res["status"] = "noop_budget_exceeded"
            res["action"] = "noop"
            return res

        base = engine.calibrator if isinstance(engine, CalibrationEngine) and engine.calibrator is not None else IsotonicCalibrator()
        cal = IsotonicCalibrator.from_dict(base.to_dict())  # Boundary serialize: clone calibrator config
        global_rows = [p for p in pairs if p.provenance == "exact"] or pairs
        fitted = _fit_group(global_rows, cal)
        if fitted is None:
            res["status"] = "noop_insufficient_samples"
            res["action"] = "noop"
            return res
        cal = fitted
        if cal.optimal_threshold is not None and cal.threshold_selection_reason == "learned":
            g_low, g_high = CalibrationEngine.HARD_THRESHOLD_BOUNDS["_global"]
            cal.optimal_threshold = round(min(g_high, max(g_low, float(cal.optimal_threshold))), 6)
            cal.metrics["optimal_threshold"] = cal.optimal_threshold
        cal.n_samples = int(len(pairs))
        published: list[str] = []
        for q_type in sorted({p.query_type for p in pairs if p.query_type}):
            rows = [p for p in pairs if p.query_type == q_type and p.provenance == "exact"]
            if len(rows) < int(min_typed_samples):
                cal.by_type[q_type] = {
                    "is_published": False,
                    "optimal_threshold": None,
                    "threshold_selection_reason": "no_candidate_fallback",
                    "optimal_margin": None,
                    "margin_selection_reason": "no_candidate_fallback",
                    "n_samples": len(rows),
                    "hard_bounds": [
                        list(v) for k, v in CalibrationEngine.HARD_THRESHOLD_BOUNDS.items() if k == q_type
                    ][0] if q_type in CalibrationEngine.HARD_THRESHOLD_BOUNDS else None,
                }
                continue
            type_cal = _fit_group(rows)
            thr = type_cal.optimal_threshold if type_cal is not None else None
            margin = type_cal.optimal_margin if type_cal is not None else None
            low, high = CalibrationEngine.HARD_THRESHOLD_BOUNDS.get(q_type, (0.10, 0.90))
            if thr is None:
                cal.by_type[q_type] = {
                    "is_published": False, "optimal_threshold": None,
                    "threshold_selection_reason": "no_candidate_fallback",
                    "optimal_margin": margin,
                    "margin_selection_reason": "learned" if margin is not None else "no_candidate_fallback",
                    "n_samples": len(rows),
                }
                continue
            cal.by_type[q_type] = {
                "is_published": True,
                "optimal_threshold": round(min(high, max(low, float(thr))), 6),
                "threshold_selection_reason": "learned",
                "optimal_margin": (round(float(margin), 6) if margin is not None else None),
                "margin_selection_reason": "learned" if margin is not None else "no_candidate_fallback",
                "n_samples": len(rows),
            }
            published.append(q_type)

        cal.version_id = ARTIFACT_VERSION
        cal.created_at = time.time()
        cal.metrics["n_samples"] = int(len(pairs))
        cal.metrics["calibration_pair_provenance"] = {
            p: sum(1 for q in pairs if q.provenance == p) for p in ("exact", "censored_lower", "censored_upper")
        }
        cal.metrics["refit_source"] = "sleep_post_consolidation"
        cal._update_digest()

        if (time.perf_counter() - t0) * 1000.0 >= float(budget_ms):
            res["status"] = "noop_budget_exceeded"
            res["action"] = "noop"
            return res

        eng = engine if isinstance(engine, CalibrationEngine) else CalibrationEngine(enabled=True)
        _committed = eng.commit_refit(cal, target, artifact_schema_fields(cal, pairs))
        res["status"] = "committed"
        res["action"] = "commit"
        res["published_types"] = published
        res["sha256"] = cal.sha256
        res["optimal_threshold"] = cal.optimal_threshold
        res["elapsed_ms"] = (time.perf_counter() - t0) * 1000.0
        return res
    except ValueError as guard_exc:
        res["status"] = "rejected_bounds"
        res["action"] = "noop"
        res["violations"] = [str(guard_exc)]
        res["elapsed_ms"] = (time.perf_counter() - t0) * 1000.0
        return res
    except _SAFE as exc:
        res["status"] = "failed"
        res["action"] = "noop"
        res["error"] = repr(exc)
        res["elapsed_ms"] = (time.perf_counter() - t0) * 1000.0
        return res


def canonical_artifact_path() -> Any:
    """Delegates canonical artifact path resolution to Ring 2 CheckpointStore."""
    return get_checkpoint_store().canonical_calibration_path()


def bootstrap_base_artifact(
    artifact_path: Any | None = None,
    *,
    metrics_path: str | None = None,
    reason: str = "",
) -> CalibrationRefitResult:
    """Artefakt stanu bazowego (V330-C F-09) gdy telemetria nie daje jeszcze podłoża pod próg.

    Fizyka danych decyduje: pary jednostronne (same akceptacje) nie określają progu,
    więc publikacja jest włączona (`is_published=False`) i prefetch zostaje na
    defaultach strukturalnych — ZERO dryfu, ZERO wymyślonych liczb. `n_samples`,
    `data_quality` i `threshold_bounds` oddają realny pomiar z lakehouse.
    """
    target = artifact_path if artifact_path is not None else canonical_artifact_path()
    pairs, stats = read_calibration_pairs(metrics_path)
    provenance = {p: sum(1 for q in pairs if q.provenance == p) for p in ("exact", "censored_lower", "censored_upper")}
    positives = sum(1 for p in pairs if p.label > 0.5)
    cal = IsotonicCalibrator(version_id=ARTIFACT_VERSION, created_at=time.time())
    cal.n_samples = int(len(pairs))
    cal.threshold_selection_reason = "no_candidate_fallback"
    cal.margin_selection_reason = "no_candidate_fallback"
    for q_type in sorted({p.query_type for p in pairs if p.query_type} or {"prose", "symbolic"}):
        cal.by_type[q_type] = {
            "is_published": False,
            "optimal_threshold": None,
            "threshold_selection_reason": "no_candidate_fallback",
            "optimal_margin": None,
            "margin_selection_reason": "no_candidate_fallback",
            "n_samples": sum(1 for p in pairs if p.query_type == q_type),
        }
    cal.metrics = {
        "n_samples": int(len(pairs)),
        "calibration_pair_provenance": provenance,
        "class_balance": {"accepted": positives, "rejected": int(len(pairs) - positives)},
        "telemetry_stats": stats,
        "bootstrap_reason": reason or "single_class_telemetry",
        "refit_source": "v330c_base_state_bootstrap",
    }
    cal._update_digest()
    eng = CalibrationEngine(enabled=True)
    committed = eng.commit_refit(cal, target, artifact_schema_fields(cal, pairs))
    return {
        "status": "committed_base_state", "action": "bootstrap",
        "n_samples": int(len(pairs)), "published_types": [],
        "artifact_path": str(committed), "sha256": cal.sha256,
        "data_quality": cal.metrics["calibration_pair_provenance"],
    }


def build_initial_artifact(
    artifact_path: Any | None = None,
    *,
    min_samples: int = MIN_CALIB_SAMPLES,
    budget_ms: float = REFIT_BUDGET_MS,
) -> CalibrationRefitResult:
    """Bootstrap artefaktu inicjalnego z REALNEJ telemetrii (bez wymyślonych liczb).

    Próba pełnego refitu; jeśli dane nie wystarczą (za mało par / jedna klasa),
    uczciwy fallback = artefakt stanu bazowego bez opublikowanych progów.
    """
    target = artifact_path if artifact_path is not None else canonical_artifact_path()
    eng = CalibrationEngine(artifact_path=target if get_checkpoint_store().path_is_file(target) else None, enabled=True)
    res = refit_calibration_engine(eng, target, min_samples=min_samples, budget_ms=budget_ms)
    st = res["status"] if "status" in res else "unknown"
    if st in ("committed", "rejected_bounds", "failed", "noop_budget_exceeded"):
        return res
    out = dict(res)
    out["fallback"] = bootstrap_base_artifact(target, reason=str(st or "unknown"))
    return out  # type: ignore[return-value]


def compute_prediction_calibration_error(
    predicted_hazard: float,
    success: bool,
    actual_cost: float,
    predicted_latent: Sequence[float] | None = None,
    observed_latent: Sequence[float] | None = None,
) -> tuple[float, float, float, float]:
    """Computes proper scoring rules (brier_loss, log_loss, geodesic_rad, log_loss_nats) on [0, 1] x S^{d-1}."""
    p_hat = min(1.0 - 1e-6, max(1e-6, float(predicted_hazard)))
    y_bin = 0.0 if success else 1.0
    brier = float((p_hat - y_bin) ** 2)
    log_loss = float(-(y_bin * math.log(p_hat) + (1.0 - y_bin) * math.log(1.0 - p_hat)))

    geodesic_rad = 0.0
    if predicted_latent is not None and observed_latent is not None and len(predicted_latent) > 0 and len(observed_latent) > 0:
        u = np.asarray(predicted_latent, dtype=np.float64).reshape(-1)
        v = np.asarray(observed_latent, dtype=np.float64).reshape(-1)
        n = min(u.size, v.size)
        u, v = u[:n], v[:n]
        nu = float(np.linalg.norm(u))
        nv = float(np.linalg.norm(v))
        if nu > 1e-9 and nv > 1e-9:
            cos_sim = float(np.clip(np.dot(u / nu, v / nv), -1.0, 1.0))
            geodesic_rad = float(math.acos(cos_sim))
    else:
        geodesic_rad = min(math.pi, abs(float(actual_cost) - p_hat) * math.pi * 0.5)

    return round(brier, 6), round(log_loss, 6), round(geodesic_rad, 6), round(log_loss, 6)


def build_epistemic_inquiry(
    *,
    query: str,
    decision_state: str,
    u_epist_nats: float,
    u_contra_nats: float,
    entities: Sequence[str] = (),
    stale_entities: Sequence[str] = (),
    hypothesis_probs: Sequence[float] = (),
) -> EpistemicInquiryEnvelope | None:
    """Builds a structured EpistemicInquiryEnvelope on gaps, conflicts, or stale dependencies."""
    is_stale = len(stale_entities) > 0
    is_conflict = decision_state == "CONFLICT_ESCALATE" or float(u_contra_nats) >= CONTRADICTION_ESCALATE_FLOOR_NATS
    is_gap = decision_state == "ABSTAIN_UNKNOWN"
    if not (is_stale or is_conflict or is_gap):
        return None

    if is_conflict:
        u_type = "CAUSAL_CONFLICT"
    elif is_stale:
        u_type = "STALE_DEPENDENCY"
    else:
        u_type = "EPISTEMIC_GAP"

    tokens = [t.strip() for t in entities if str(t).strip()]
    if not tokens:
        q_toks = [w for w in str(query or "").split() if len(w.strip("?.,:;!()[]")) >= 3]
        tokens = q_toks[:4] if q_toks else [str(query or "unknown_entity")[:48]]
    focus_entities = tuple(dict.fromkeys([*(str(s) for s in stale_entities if str(s).strip()), *tokens]))[:6]

    eig_nats = 0.0
    if hypothesis_probs:
        probs = np.asarray([max(0.0, float(p)) for p in hypothesis_probs], dtype=np.float64)
        total = float(probs.sum())
        if total > 1e-12:
            probs = probs / total
            pos = probs[probs > 1e-12]
            eig_nats = float(-np.sum(pos * np.log(pos)))
    if eig_nats <= 0.0:
        eig_nats = max(0.0, float(u_contra_nats) if is_conflict else float(u_epist_nats))
    eig_nats = round(min(4.0, max(0.0, eig_nats)), 4)

    focus_str = ", ".join(focus_entities[:3])
    if u_type == "CAUSAL_CONFLICT":
        probe = f"Verify authoritative ground truth and resolve competing hypotheses for: {focus_str}."
    elif u_type == "STALE_DEPENDENCY":
        probe = f"Re-verify dependent assertions whose causal ancestor changed/falsified: {focus_str}."
    else:
        probe = f"Provide observed state or specification covering missing entity/slot: {focus_str}."

    inq_digest = hashlib.blake2s(
        f"{u_type}|{'|'.join(focus_entities)}|{str(query or '')[:96]}".encode("utf-8"),
        digest_size=8,
    ).hexdigest()
    return EpistemicInquiryEnvelope(
        inquiry_id=f"inq_{inq_digest}",
        uncertainty_type=u_type,
        missing_or_conflicting_entities=focus_entities,
        expected_info_gain_nats=eig_nats,
        disambiguating_probe=probe,
        query=str(query or "")[:256],
        status="OPEN",
        created_at=time.time(),
    )


def beta_source_trust_stats(alpha: float, beta: float) -> tuple[float, float]:
    """Computes exact float64 Beta(alpha, beta) posterior mean and variance."""
    a = float(alpha)
    b = float(beta)
    if not (math.isfinite(a) and a > 0.0 and math.isfinite(b) and b > 0.0):
        raise ValueError(f"beta_source_trust_stats requires finite alpha, beta > 0; got alpha={a}, beta={b}")
    total = a + b
    mean = a / total
    var = (a * b) / (total * total * (total + 1.0))
    return float(mean), float(var)


def update_source_trust_beta(
    alpha: float,
    beta: float,
    *,
    outcome: str,
    weight: float | None = None,
) -> tuple[float, float]:
    """Beta-conjugate source trust update with Popperian falsification asymmetry."""
    a = float(alpha)
    b = float(beta)
    if not (math.isfinite(a) and a > 0.0 and math.isfinite(b) and b > 0.0):
        raise ValueError(f"update_source_trust_beta requires finite alpha, beta > 0; got alpha={a}, beta={b}")
    norm_outcome = str(outcome or "").strip().lower()
    if norm_outcome == "corroboration":
        w = float(SOURCE_TRUST_CORROB_WEIGHT if weight is None else weight)
        if not (math.isfinite(w) and w > 0.0):
            raise ValueError(f"weight must be finite > 0, got {w}")
        return float(a + w), float(b)
    if norm_outcome == "falsification":
        w = float(SOURCE_TRUST_FALSIFY_WEIGHT if weight is None else weight)
        if not (math.isfinite(w) and w > 0.0):
            raise ValueError(f"weight must be finite > 0, got {w}")
        return float(a), float(b + w)
    raise ValueError(f"Unknown Beta trust outcome: {outcome!r} (expected 'corroboration' or 'falsification')")


def calibrate_claim_confidence_log_odds(
    raw_confidence: float,
    alpha: float,
    beta: float,
    prior_alpha: float = SOURCE_TRUST_PRIOR_ALPHA,
    prior_beta: float = SOURCE_TRUST_PRIOR_BETA,
) -> float:
    """Calibrates raw claim confidence via log-odds shift wrt neutral Beta prior in nats."""
    c_raw = float(raw_confidence)
    if not math.isfinite(c_raw):
        raise ValueError(f"raw_confidence must be finite, got {raw_confidence!r}")
    eps = SOURCE_TRUST_LOGIT_EPS
    c_clamped = min(1.0 - eps, max(eps, c_raw))
    mu_s, _ = beta_source_trust_stats(alpha, beta)
    mu_0, _ = beta_source_trust_stats(prior_alpha, prior_beta)
    if abs(mu_s - mu_0) <= 1e-12:
        return float(min(1.0, max(0.0, c_raw)))
    mu_s_c = min(1.0 - eps, max(eps, mu_s))
    mu_0_c = min(1.0 - eps, max(eps, mu_0))
    logit_raw = math.log(c_clamped / (1.0 - c_clamped))
    llr_trust = math.log((mu_s_c / (1.0 - mu_s_c)) / (mu_0_c / (1.0 - mu_0_c)))
    logit_cal = max(-30.0, min(30.0, logit_raw + llr_trust))
    return float(1.0 / (1.0 + math.exp(-logit_cal)))


def fit_regime_boundaries_gmm_bic(features: np.ndarray) -> dict[str, int | float]:
    """Discovers empirical regime thresholds via BIC-selected GaussianMixture (k=1..3)."""
    arr = np.asarray(features, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2 or arr.shape[0] < 6 or arr.shape[1] < 1:
        return {
            "best_k": 1,
            "bic": 0.0,
            "low_threshold": 0.20,
            "high_threshold": 0.65,
            "n_samples": int(arr.shape[0]) if arr.ndim == 2 else 0,
        }
    finite_mask = np.all(np.isfinite(arr), axis=1)
    arr = arr[finite_mask]
    n_samples = int(arr.shape[0])
    if n_samples < 6 or float(np.std(arr[:, 0])) < 1e-6:
        return {
            "best_k": 1,
            "bic": 0.0,
            "low_threshold": 0.20,
            "high_threshold": 0.65,
            "n_samples": n_samples,
        }

    best_bic = float("inf")
    best_model: GaussianMixture | None = None
    best_k = 1
    max_k = min(3, max(1, n_samples // 3))
    for k in range(1, max_k + 1):
        gm = GaussianMixture(n_components=k, covariance_type="full", random_state=42, reg_covar=1e-5)
        gm.fit(arr)
        bic = float(gm.bic(arr))
        if math.isfinite(bic) and bic < best_bic:
            best_bic = bic
            best_model = gm
            best_k = k

    if best_model is None or best_k == 1:
        q25 = float(np.quantile(arr[:, 0], 0.30))
        q75 = float(np.quantile(arr[:, 0], 0.80))
        low_t = min(0.55, max(0.10, q25))
        high_t = min(0.85, max(low_t + 0.15, q75))
    elif best_k == 2:
        means = sorted(float(m) for m in best_model.means_[:, 0])
        mid = 0.5 * (means[0] + means[1])
        low_t = min(0.55, max(0.10, 0.5 * (means[0] + mid)))
        high_t = min(0.85, max(low_t + 0.15, 0.5 * (mid + means[1])))
    else:
        means = sorted(float(m) for m in best_model.means_[:, 0])
        low_t = min(0.55, max(0.10, 0.5 * (means[0] + means[1])))
        high_t = min(0.85, max(low_t + 0.15, 0.5 * (means[1] + means[2])))

    return {
        "best_k": int(best_k),
        "bic": round(float(best_bic), 4) if math.isfinite(best_bic) else 0.0,
        "low_threshold": round(float(low_t), 4),
        "high_threshold": round(float(high_t), 4),
        "n_samples": n_samples,
    }


class ConformalPIDController:
    """Distribution-free online Conformal PID threshold controller maintaining coverage 1 - alpha.

    Uses conditional-integration + back-calculation anti-windup (bounded integral [-1.5, 1.5])
    and maintains independent quantile state for ``prose`` and ``symbolic`` query types.
    """

    def __init__(
        self,
        *,
        alpha: float = 0.10,
        kp: float = 0.20,
        ki: float = 0.08,
        kd: float = 0.02,
        init_q: float = 0.50,
        q_min: float = 0.05,
        q_max: float = 0.98,
    ) -> None:
        self.alpha = float(alpha)
        self.kp = float(kp)
        self.ki = float(ki)
        self.kd = float(kd)
        self.q_min = float(q_min)
        self.q_max = float(q_max)
        clamped_init = float(min(self.q_max, max(self.q_min, float(init_q))))
        self._init_q: float = clamped_init
        self.quantile = clamped_init
        self._integral_err: float = 0.0
        self._prev_err: float = 0.0
        self.steps: int = 0
        self._by_type: dict[str, dict[str, float]] = {
            "prose": {"quantile": clamped_init, "integral": 0.0, "prev_err": 0.0, "steps": 0.0},
            "symbolic": {"quantile": clamped_init, "integral": 0.0, "prev_err": 0.0, "steps": 0.0},
        }

    @staticmethod
    def _norm_type(query_type: str | None) -> str:
        return "symbolic" if str(query_type or "").strip().lower() == "symbolic" else "prose"

    def _sync_prose_from_external(self) -> None:
        st = self._by_type["prose"]
        if int(st["steps"]) == 0 and int(self.steps) > 0:
            st["quantile"] = float(min(self.q_max, max(self.q_min, float(self.quantile))))
            st["integral"] = float(max(-1.5, min(1.5, float(self._integral_err))))
            st["prev_err"] = float(self._prev_err)
            st["steps"] = float(self.steps)

    def get_quantile(self, query_type: str | None = "prose") -> float:
        """Returns the current adaptive conformal quantile for the given query type."""
        self._sync_prose_from_external()
        qt = self._norm_type(query_type)
        return float(self._by_type[qt]["quantile"])

    def update(self, *, covered: bool, query_type: str | None = "prose") -> float:
        """Updates adaptive conformal threshold with anti-windup and returns the updated quantile."""
        self._sync_prose_from_external()
        qt = self._norm_type(query_type)
        st = self._by_type[qt]

        miss = 0.0 if covered else 1.0
        err = miss - self.alpha
        prev_i = float(st["integral"])
        deriv = err - float(st["prev_err"])

        cand_i = 0.85 * prev_i + err
        delta_q = self.kp * err + self.ki * cand_i + self.kd * deriv
        q_raw = float(st["quantile"]) + delta_q
        q_new = float(min(self.q_max, max(self.q_min, q_raw)))

        # Conditional integration + back-calculation anti-windup at saturation limits
        if (q_raw >= self.q_max and err > 0.0) or (q_raw <= self.q_min and err < 0.0):
            new_i = 0.80 * prev_i
        else:
            aw = q_new - q_raw
            new_i = max(-1.5, min(1.5, cand_i + 0.5 * aw))

        st["quantile"] = q_new
        st["integral"] = float(new_i)
        st["prev_err"] = float(err)
        st["steps"] = float(st["steps"]) + 1.0

        self.quantile = q_new
        self._integral_err = float(new_i)
        self._prev_err = float(err)
        self.steps = int(sum(int(v["steps"]) for v in self._by_type.values()))
        return q_new
