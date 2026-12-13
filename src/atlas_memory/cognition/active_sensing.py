"""Ring 3 (cognition): Friston Active Sensing Engine, Predictive Coder & OmniRoute Shadow Worker."""
from __future__ import annotations

import asyncio
import inspect
import math
import re
import sqlite3
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

import httpx
import numpy as np
from pydantic import BaseModel, Field
from scipy.stats import chi2
from sklearn.covariance import LedoitWolf, MinCovDet

from atlas_memory.cognition.nlp import _NAMESPACE_SCHEMA_TOKENS, _PROTECTED_ENGLISH_ROOTS, is_valid_graph_entity
from atlas_memory.cognition.oed_loop import (
    OedProbeRecommendation,
    close_oed_observation_for_sensing,
    select_next_oed_probe_for_sensing,
)
from atlas_memory.math.inference import compute_prediction_calibration_error
from atlas_memory.math.manifolds import project_vector_orthonormal
from atlas_memory.math.streaming import OnlineDriftMonitor
from atlas_memory.spec import text as native_json
from atlas_memory.spec.bus import EpistemicStatus, OedObservationResult, WriteCommand, WriteReceipt, stamp_epistemic_status
from atlas_memory.spec.constants import SOP_PRUNE_MIN_TRIALS, SOP_PRUNE_POSTERIOR_THRESHOLD
from atlas_memory.spec.contracts import ActionOutcomeResult, EpistemicInquiryEnvelope, PredictionCommitment
from atlas_memory.spec.errors import EAVValidationError
from atlas_memory.spec.events import ModuleEvent, make_cid, make_eid
from atlas_memory.spec.models import EpistemicSource, PredictionVerdict
from atlas_memory.spec.paths import get_config
from atlas_memory.spec.protocols import (
    bind_active_sensing_getter,
    current_request_context,
    current_session_id,
    emit_typed_event,
    get_telemetry_sink,
    reset_current_session_id,
    set_current_session_id,
)
from atlas_memory.spec.protocols import emit_log_event as log_event
from atlas_memory.spec.text import STRICT_EAV_REGEX, compute_blake3_digest, has_recursive_prefix, normalize_eav_key
from atlas_memory.substrate.onnx_relex import OnnxRelexAdapter

# C5-T3: cap Frobeniusa dla JEPA w_s skaluje się z wymiarem macierzy (1.5*sqrt(dim) ≈ 8.49 dla 32x32).
_JEPA_W_S_CAP_DIM_SCALE: float = 1.5


def _emit_external_truth_event(success: bool) -> None:
    """CALIB:TRUTH: echo-free external label for the sleep calibration refit (no PII in detail)."""
    ctx = current_request_context()
    try:
        emit_typed_event(ModuleEvent(
            eid=make_eid(), cid=ctx.cid or make_cid(),
            session_id=str(ctx.session_id or current_session_id() or "hermes_default"),
            subsystem="cognition.active_sensing", level="info", tag="CALIB:TRUTH",
            event_kind="external_truth_pos" if success else "external_truth_neg",
            outcome="ok" if success else "warning", detail="src=action_outcome",
            epoch_s=round(time.time(), 3),
        ))
    except (OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as emit_exc:
        log_event("active.credit_assignment", "WARNING", "[CALIB:TRUTH] emit failed: %s", emit_exc)


def _is_finite_float(raw: Any) -> bool:
    """C5-T3: tylko skończone floaty ('nan'/'inf' -> False); except+pass zakazany w src/."""
    try:
        return math.isfinite(float(raw))
    except (ValueError, TypeError) as parse_exc:
        log_event("active.sensing", "DEBUG", "non-numeric value %r: %s", raw, parse_exc)
        return False


def _is_write_path_protocol(obj: Any) -> bool:
    """Checks structural compliance with the EpistemicWritePath choke-point protocol without circular import."""
    return bool(
        obj is not None
        and (
            type(obj).__name__ == "EpistemicWritePath"
            or callable(getattr(obj, "commit_relation", None))
            or callable(getattr(obj, "write_async", None))
            or callable(getattr(obj, "write", None))
        )
    )

class PredictionCheck(BaseModel):
    """Definicja oczekiwanego stanu świata (Prior Expectation)."""
    check_id: str
    target_entity: str
    expected_predicate: str
    expected_value: str
    tolerance: float | None = None  # Tolerancja dla wartości numerycznych
    check_type: str = Field(default="exact", description="'exact', 'numeric_range', 'regex'")
    last_checked: float = Field(default_factory=time.time)
    metadata: dict[str, Any] = Field(default_factory=dict)

class PredictionError(BaseModel):
    """Zdarzenie błędu predykcji (Free Energy / Surprise Signal)."""
    check_id: str
    target_entity: str
    predicate: str
    expected_value: str
    observed_value: str
    discrepancy_score: float = Field(ge=0.0, le=1.0)
    severity: str = Field(default="WARNING", description="'INFO', 'WARNING', 'CRITICAL'")
    timestamp: float = Field(default_factory=time.time)
    world_model_updated: bool = False

class ActiveSensingEngine:
    """Friston active sensing: expectation ledger, discrepancy checks and the epistemic frontier."""

    _is_finite_float = staticmethod(_is_finite_float)

    def __init__(
        self, precision_tensor: Any | None = None, write_path: Any | None = None, kv_store: Any | None = None,
    ) -> None:
        # V157 FIX-3: reject non-EpistemicWritePath callbacks at the constructor
        # boundary so the choke-point contract is enforced everywhere.
        if write_path is not None and not _is_write_path_protocol(write_path):
            raise TypeError(
                f"[PRED:WM_SYNC_FAIL] ActiveSensingEngine.write_path must expose EpistemicWritePath API; got {type(write_path).__name__}."
            )
        self._expectations: dict[str, PredictionCheck] = {}
        self.error_history: deque[PredictionError] = deque(maxlen=1000)
        self._entity_successes, self._entity_coolings, self._entity_temperatures = {}, {}, {}
        self._noise_filter: dict[str, str] = {}
        self._prediction_commitments: dict[str, PredictionCommitment] = {}
        self._prediction_commitment_order: deque[str] = deque(maxlen=256)
        self._frontier_lock = threading.RLock()
        self._epistemic_frontier: dict[str, EpistemicInquiryEnvelope] = {}
        self._frontier_order: deque[str] = deque(maxlen=128)
        self._last_oed_probe: OedProbeRecommendation | None = None
        self.drift_monitor = OnlineDriftMonitor()
        self.precision_tensor, self.write_path, self.kv_store = precision_tensor, write_path, kv_store
        if kv_store is not None:
            self._hydrate_entity_states()

    def register_expectation(self, check: PredictionCheck) -> None:
        """Rejestruje regułę oczekiwanego stanu."""
        key = f"{check.target_entity}::{check.expected_predicate}"
        self._expectations[key] = check

    def expectation_checks(self) -> list[PredictionCheck]:
        """Zwraca listę wszystkich zarejestrowanych oczekiwań."""
        return list(self._expectations.values())

    def _check_adhoc_anomaly(
        self, observed_entity: str, observed_predicate: str, observed_value: Any
    ) -> PredictionError | None:
        is_anomaly = False
        disc_score = 1.0
        sev = "CRITICAL"

        if isinstance(observed_value, BaseException) or issubclass(type(observed_value), BaseException):
            is_anomaly = True
        elif hasattr(observed_value, "get"):
            if observed_value.get("is_error") is True or observed_value.get("is_failure") is True:
                is_anomaly = True
            elif "exit_code" in observed_value and observed_value.get("exit_code") != 0:
                is_anomaly = True
            elif "returncode" in observed_value and observed_value.get("returncode") != 0:
                is_anomaly = True
            elif observed_value.get("status") in ("error", "failed", "crash"):
                is_anomaly = True
        elif hasattr(observed_value, "exit_code") and observed_value.exit_code != 0:
            is_anomaly = True
        elif hasattr(observed_value, "success") and observed_value.success is False:
            is_anomaly = True
        elif observed_predicate in ("exit_code", "returncode") and isinstance(observed_value, (int, float)) and observed_value != 0:
            is_anomaly = True

        if is_anomaly:
            err = PredictionError(
                check_id=f"adhoc_{int(time.time() * 1000)}",
                target_entity=observed_entity,
                predicate=observed_predicate,
                expected_value="SUCCESS",
                observed_value=str(observed_value).strip(),
                discrepancy_score=disc_score,
                severity=sev,
            )
            self.error_history.append(err)
            return err
        return None

    def _parse_numeric_bounds(self, expectation: PredictionCheck, exp_str: str) -> tuple[float | None, float | None]:
        low: float | None = None
        high: float | None = None
        if "min" in expectation.metadata and "max" in expectation.metadata:
            try:
                low = float(expectation.metadata["min"])
                high = float(expectation.metadata["max"])
            except (ValueError, TypeError) as exc:
                log_event("active.prediction_error", "DEBUG", "[SWALLOW:metadata-minmax-parse-failed] %r", exc,
                          fields={"subsystem": "active.prediction_error", "error_type": type(exc).__name__,
                                  "error_repr": repr(exc)[:200], "swallow_decision": "hot_path_string_fallback"})
        if low is None or high is None:
            clean_exp = exp_str.strip("[]() ")
            parts = []
            if ".." in clean_exp:
                parts = clean_exp.split("..", 1)
            elif "," in clean_exp:
                parts = clean_exp.split(",", 1)
            elif "-" in clean_exp and not clean_exp.startswith("-"):
                parts = clean_exp.split("-", 1)
            if len(parts) == 2:
                try:
                    low = float(parts[0].strip())
                    high = float(parts[1].strip())
                except ValueError as exc:
                    log_event("active.prediction_error", "DEBUG", "[SWALLOW:string-range-parse-failed] %r", exc,
                              fields={"subsystem": "active.prediction_error", "error_type": type(exc).__name__,
                                      "error_repr": repr(exc)[:200], "swallow_decision": "hot_path_tolerance_fallback"})
        if (low is None or high is None) and expectation.tolerance is not None:
            try:
                center = float(exp_str)
                low = center - expectation.tolerance
                high = center + expectation.tolerance
            except ValueError as exc:
                log_event("active.prediction_error", "DEBUG", "[SWALLOW:numeric-center-parse-failed] %r", exc,
                          fields={"subsystem": "active.prediction_error", "error_type": type(exc).__name__,
                                      "error_repr": repr(exc)[:200], "swallow_decision": "hot_path_textual_expectation_ok"})
        return low, high

    def _check_numeric_range(
        self, expectation: PredictionCheck, observed_entity: str, observed_predicate: str,
        obs_str: str, exp_str: str
    ) -> PredictionError | None:
        low, high = self._parse_numeric_bounds(expectation, exp_str)
        if low is not None and high is not None:
            try:
                obs_num = float(obs_str)
                if low <= obs_num <= high:
                    return None
                diff = (low - obs_num) if obs_num < low else (obs_num - high)
                span = max(1.0, high - low)
                disc_score = round(min(1.0, max(0.0001, diff / span)), 4)
                severity = "CRITICAL" if disc_score >= 0.50 else ("MODERATE" if disc_score >= 0.10 else "LOW")
                err = PredictionError(
                    check_id=expectation.check_id,
                    target_entity=observed_entity,
                    predicate=observed_predicate,
                    expected_value=exp_str,
                    observed_value=obs_str,
                    discrepancy_score=disc_score,
                    severity=severity,
                )
                self.error_history.append(err)
                return err
            except ValueError:
                log_event("active", "DEBUG", "Non-numeric values in numeric_range check; falling back to exact match.")
        return None

    def _check_numeric_continuous(
        self, expectation: PredictionCheck, observed_entity: str, observed_predicate: str,
        obs_str: str, exp_str: str
    ) -> PredictionError | None:
        try:
            obs_num = float(obs_str)
            exp_num = float(exp_str)
            diff = abs(obs_num - exp_num)
            if diff < 1e-9:
                return None
            if expectation.tolerance is not None and diff <= expectation.tolerance:
                return None

            eff_diff = (diff - expectation.tolerance) if expectation.tolerance is not None else diff
            denominator = max(1.0, abs(exp_num) + (expectation.tolerance or 0.0))
            disc_score = round(min(1.0, max(0.0001, eff_diff / denominator)), 4)

            if expectation.tolerance is not None and diff > (2.0 * expectation.tolerance):
                severity = "CRITICAL"
            elif disc_score < 0.10:
                severity = "LOW"
            elif disc_score < 0.50:
                severity = "MODERATE"
            else:
                severity = "CRITICAL"

            err = PredictionError(
                check_id=expectation.check_id,
                target_entity=observed_entity,
                predicate=observed_predicate,
                expected_value=exp_str,
                observed_value=obs_str,
                discrepancy_score=disc_score,
                severity=severity,
            )
            self.error_history.append(err)
            return err
        except ValueError:
            log_event("active", "DEBUG", "Non-numeric values in prediction check; using exact string match.")
            return None

    def detect_discrepancy(
        self,
        observed_entity: str,
        observed_predicate: str,
        observed_value: Any,
    ) -> PredictionError | None:
        """
        Porównuje obserwowany stan z oczekiwanym:
        Zwraca PredictionError w przypadku anomalii lub None w przypadku zgodności.
        """
        if observed_value is None:
            raise ValueError("active_sensing: observed_value cannot be None (fail-closed)")
        key = f"{observed_entity}::{observed_predicate}"
        expectation = self._expectations.get(key)
        if expectation is None:
            return self._check_adhoc_anomaly(observed_entity, observed_predicate, observed_value)

        obs_str = str(observed_value).strip()
        exp_str = expectation.expected_value.strip()

        if expectation.check_type == "regex":
            try:
                if re.search(exp_str, obs_str):
                    return None
            except re.error:
                if obs_str.lower() == exp_str.lower():
                    return None
            err = PredictionError(
                check_id=expectation.check_id,
                target_entity=observed_entity,
                predicate=observed_predicate,
                expected_value=exp_str,
                observed_value=obs_str,
                discrepancy_score=1.0,
                severity="CRITICAL",
            )
            self.error_history.append(err)
            return err

        if expectation.check_type == "numeric_range":
            range_err = self._check_numeric_range(expectation, observed_entity, observed_predicate, obs_str, exp_str)
            if range_err is not None:
                return range_err
            # C2-T3: wartość w zakresie liczbowym jest obsłużona — bounds parsowalne + obs numeryczny, bez fall-through do exact match.
            low_b, high_b = self._parse_numeric_bounds(expectation, exp_str)
            if low_b is not None and high_b is not None and _is_finite_float(obs_str):
                return None

        continuous_err = self._check_numeric_continuous(expectation, observed_entity, observed_predicate, obs_str, exp_str)
        if continuous_err is not None:
            return continuous_err
        # C5-T3: obie strony numeryczne i skończone -> zgodne co do wartości ("10" vs "10.0"), niezależnie od tolerance.
        if _is_finite_float(obs_str) and _is_finite_float(exp_str):
            return None

        if obs_str.lower() != exp_str.lower():
            err = PredictionError(
                check_id=expectation.check_id,
                target_entity=observed_entity,
                predicate=observed_predicate,
                expected_value=exp_str,
                observed_value=obs_str,
                discrepancy_score=1.0,
                severity="CRITICAL",
            )
            self.error_history.append(err)
            return err
        return None

    def _resolve_tensor_channel(self, observed_entity: str, observed_predicate: str) -> Any:
        key_exp = f"{observed_entity}::{observed_predicate}"
        exp_obj = self._expectations.get(key_exp)
        channel: Any = EpistemicSource.AGENT_INFERENCE
        if exp_obj and exp_obj.metadata.get("source_type"):
            channel = exp_obj.metadata["source_type"]
        elif exp_obj and exp_obj.metadata.get("source"):
            channel = exp_obj.metadata["source"]
        elif self.kv_store is not None:
            try:
                rec = self.kv_store.get(f"observation:{observed_entity}:{observed_predicate}") or self.kv_store.get(observed_entity)
                if rec and hasattr(rec, "get") and rec.get("source_type"):
                    channel = rec["source_type"]
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                log_event("active.prediction_error", "DEBUG", "_resolve_tensor_channel KV lookup note: %s", exc)
        return channel

    async def process_observation(
        self,
        observed_entity: str,
        observed_predicate: str,
        observed_value: Any,
        write_path: Any | None = None,
        precision_tensor: Any | None = None,
    ) -> PredictionError | None:
        """
"""
        error = self.detect_discrepancy(observed_entity, observed_predicate, observed_value)
        if error is not None:
            # 1. Friston Precision Tensor sensory observation update
            eff_tensor = precision_tensor or self.precision_tensor
            if eff_tensor is not None:
                try:
                    channel = self._resolve_tensor_channel(observed_entity, observed_predicate)
                    if hasattr(eff_tensor, "record_prediction_error"):
                        eff_tensor.record_prediction_error(
                            channel=channel,
                            error_delta=error.discrepancy_score,
                            kv_store=self.kv_store,
                        )
                    elif hasattr(eff_tensor, "record_sensory_observation"):
                        eff_tensor.record_sensory_observation(
                            channel=channel,
                            error_magnitude=error.discrepancy_score,
                        )
                except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as p_err:
                    log_event('active', 'DEBUG', 'Precision tensor update failed: %s', p_err)

            # 2. V157 FIX-3 & V171: ALL world-model updates route through the single
            # choke-point EpistemicWritePath. Scalar literals are persisted to KV via
            # write_async/write under probe:<entity>:<predicate>, while graph entities
            # are linked via commit_relation.
            eff_wp = write_path or self.write_path
            wm_fail_reason = ""
            if eff_wp is None:
                wm_fail_reason = "no EpistemicWritePath injected"
            elif not _is_write_path_protocol(eff_wp):
                raise TypeError(
                    "[PRED:WM_SYNC_FAIL] process_observation requires an EpistemicWritePath "
                    f"(single choke-point); got {type(eff_wp).__name__} — "
                    "alternative callbacks are not accepted."
                )
            else:
                try:

                    obs_key = f"observation:{observed_entity}:{observed_predicate}"
                    obs_meta = {
                        "source_type": EpistemicSource.TOOL_OUTPUT.value, "target_entity": observed_entity,
                        "predicate": observed_predicate, "discrepancy_score": error.discrepancy_score,
                        "severity": error.severity, "epistemic_info_gain": float(error.discrepancy_score),
                    }
                    obs_cmd = WriteCommand(
                        key=obs_key, value=str(observed_value), confidence=1.0,
                        source_type=EpistemicSource.TOOL_OUTPUT.value, metadata=obs_meta, reason="active_sensing_observation",
                    )
                    kv_committed = True
                    if callable(getattr(eff_wp, "write_command_async", None)):
                        await eff_wp.write_command_async(obs_cmd)
                    elif callable(getattr(eff_wp, "write_async", None)):
                        await eff_wp.write_async(
                            key=obs_key, value=str(observed_value), confidence=1.0,
                            source_type=EpistemicSource.TOOL_OUTPUT.value, metadata=obs_meta, reason="active_sensing_observation",
                        )
                    elif callable(getattr(eff_wp, "write_command", None)):
                        eff_wp.write_command(obs_cmd)
                    elif callable(getattr(eff_wp, "write", None)):
                        eff_wp.write(
                            key=obs_key, value=str(observed_value), confidence=1.0,
                            source_type=EpistemicSource.TOOL_OUTPUT.value, metadata=obs_meta, reason="active_sensing_observation",
                        )
                    else:
                        kv_committed = False

                    graph_committed = False
                    if callable(getattr(eff_wp, "commit_relation", None)):
                        graph_committed = bool(eff_wp.commit_relation(
                            observed_entity,
                            observed_predicate,
                            str(observed_value),
                            confidence=1.0,
                        ))
                        # N4: zapisz typowaną krawędź-orzeczenie violates_expectation przy błędzie CRITICAL
                        if error.severity.upper() == "CRITICAL":
                            eff_wp.commit_relation(
                                observed_entity,
                                "violates_expectation",
                                observed_predicate,
                                confidence=float(error.discrepancy_score),
                            )

                    error.world_model_updated = kv_committed or graph_committed
                    if not error.world_model_updated and not wm_fail_reason:
                        wm_fail_reason = "write rejected by both KV and graph"
                except TypeError:
                    raise
                except (sqlite3.Error, OSError, KeyError, ValueError, RuntimeError) as wp_exc:
                    log_event('active', 'ERROR', '[PRED:WM_SYNC_FAIL] EpistemicWritePath write raised for observation (entity=%s predicate=%s): %s', observed_entity, observed_predicate, wp_exc)
                    error.world_model_updated = False
                    wm_fail_reason = f"write path raised {type(wp_exc).__name__}: {wp_exc}"
            if not error.world_model_updated:
                log_event("active", "WARNING", "[PRED:WM_SYNC_FAIL] world_model_updated=False", fields={"entity": observed_entity, "predicate": observed_predicate, "expected": error.expected_value, "observed": observed_value, "discrepancy_score": error.discrepancy_score, "severity": error.severity, "reason": wm_fail_reason or "unknown"})

            # Aktualizacja samego oczekiwania (adaptacja do nowej rzeczywistości)
            key = f"{observed_entity}::{observed_predicate}"
            if error.world_model_updated:
                if key in self._expectations:
                    self._expectations[key].expected_value = str(observed_value)
                    self._expectations[key].last_checked = time.time()
            elif eff_wp is None:
                # Ochrona przed jednorazowym szumem przy braku potwierdzenia bazodanowego:
                if self._noise_filter.get(key) == str(observed_value):
                    if key in self._expectations:
                        self._expectations[key].expected_value = str(observed_value)
                        self._expectations[key].last_checked = time.time()
                else:
                    self._noise_filter[key] = str(observed_value)
        return error

    @staticmethod
    def _strip_sense_temp_prefix(entity: str) -> str:
        ent = str(entity or "").strip().lower()
        while ent.startswith("sense:temp:"):
            ent = ent[len("sense:temp:") :].strip()
        return ent

    def record_success(self, entity: str, predicate: str = "", *, persist: bool = True) -> None:
        """Rejestruje bezbłędną obserwację sensoryczną (sukces predykcji), schładzając temperaturę poznawczą."""
        raw_str = str(entity or "").strip().lower()
        if raw_str.startswith("sense:temp:") or has_recursive_prefix(raw_str):
            return
        ent_lower = self._strip_sense_temp_prefix(raw_str)
        if not ent_lower:
            return
        self._entity_successes[ent_lower] = self._entity_successes.get(ent_lower, 0) + 1
        curr_cooling = self._entity_coolings.get(ent_lower, 1.0)
        self._entity_coolings[ent_lower] = max(0.01, curr_cooling * 0.70)

        # Propagacja na stripped entity_id (np. rule:deploy_pipeline -> deploy_pipeline)
        clean_id = ent_lower.split(":")[-1]
        if clean_id and clean_id != ent_lower:
            self._entity_successes[clean_id] = self._entity_successes.get(clean_id, 0) + 1
            self._entity_coolings[clean_id] = max(0.01, self._entity_coolings.get(clean_id, 1.0) * 0.70)

        if persist:
            self._persist_entity_state(ent_lower)

    def cool_entity(self, entity: str, factor: float = 0.5, *, persist: bool = True) -> float:
        """Wymusza schłodzenie temperatury dla encji o zadany czynnik relaksacji."""
        raw_str = str(entity or "").strip().lower()
        if raw_str.startswith("sense:temp:") or has_recursive_prefix(raw_str):
            return 0.0
        ent_lower = self._strip_sense_temp_prefix(raw_str)
        if not ent_lower:
            return 0.0
        val = max(0.01, self._entity_coolings.get(ent_lower, 1.0) * float(factor))
        self._entity_coolings[ent_lower] = val
        clean_id = ent_lower.split(":")[-1]
        if clean_id and clean_id != ent_lower:
            self._entity_coolings[clean_id] = val
        if persist:
            self._persist_entity_state(ent_lower)
        return val

    def register_prediction_commitment(self, commitment: PredictionCommitment) -> None:
        """Registers a `what_if` MCTS/JEPA prediction commitment in a bounded FIFO buffer."""
        if len(self._prediction_commitments) >= 256 and self._prediction_commitment_order:
            oldest = self._prediction_commitment_order.popleft()
            self._prediction_commitments.pop(oldest, None)
        self._prediction_commitments[commitment.plan_id] = commitment
        self._prediction_commitment_order.append(commitment.plan_id)

    def _encode_outcome_unit(self, text: str, engine: Any | None = None, dim: int = 32) -> list[float]:
        vec: np.ndarray | None = None
        vs = getattr(engine, "vector_store", None) if engine is not None else None
        enc = getattr(vs, "encoder", None) if vs is not None else None
        if enc is not None and hasattr(enc, "encode"):
            try:
                raw = np.asarray(enc.encode(str(text)), dtype=np.float64).reshape(-1)
                if raw.size >= dim:
                    vec = np.asarray(project_vector_orthonormal(raw, target_dim=dim), dtype=np.float64)  # Stiefel, not [:dim] decimation
            except (RuntimeError, OSError, ValueError, TypeError) as exc:
                log_event("active.credit_assignment", "DEBUG", "outcome encoder fallback: %s", exc)
        if vec is None:
            # C2-T3: compute_blake3_digest zwraca hexdigest (str) — int.from_bytes wymaga bytes.
            digest = compute_blake3_digest(str(text))
            seed = int.from_bytes(digest[:8].encode("ascii"), "little")
            vec = np.random.default_rng(seed).standard_normal(dim).astype(np.float64)
        norm = float(np.linalg.norm(vec))
        if norm > 1e-12:
            vec = vec / norm
        return [float(x) for x in vec]

    def record_action_outcome(
        self,
        plan_id: str,
        observed_outcome: str,
        success: bool,
        actual_cost: float = 0.0,
        *,
        action: str | None = None,
        engine: Any | None = None,
        planner: Any | None = None,
    ) -> ActionOutcomeResult:
        """Closes Active Inference loop: measures prediction error, adapts JEPA/MCTS hazards, emits telemetry."""
        pid = str(plan_id or "").strip()
        commitment = self._prediction_commitments.get(pid)
        if commitment is None:
            # C2-T3: pusty plan_id — dopasuj NAJNOWSZY commitment dla akcji (FIFO rejestru).
            wanted_act = str(action or "").strip().lower()
            for cand_pid in reversed(self._prediction_commitment_order):
                cand = self._prediction_commitments.get(cand_pid)
                if cand is not None and (not wanted_act or str(cand.chosen_action).strip().lower() == wanted_act):
                    pid, commitment = str(cand_pid), cand
                    break
        act_name = str(action or (commitment.chosen_action if commitment is not None else "") or "inspect").strip()
        pred_h = float(commitment.predicted_hazard if commitment is not None else 0.15)
        if planner is not None and hasattr(planner, "_action_hazard_overrides") and act_name in planner._action_hazard_overrides:
            pred_h = max(pred_h, float(planner._action_hazard_overrides[act_name]))

        obs_latent = self._encode_outcome_unit(observed_outcome, engine=engine)
        pred_latent = list(commitment.predicted_latent) if (commitment is not None and commitment.predicted_latent) else None
        brier, log_loss, geo_err, cal_err = compute_prediction_calibration_error(
            predicted_hazard=pred_h,
            success=bool(success),
            actual_cost=float(actual_cost),
            predicted_latent=pred_latent,
            observed_latent=obs_latent,
        )

        updated_h = pred_h
        beta_post_p: float | None = None
        sop_pruned = False
        if planner is not None and hasattr(planner, "update_action_credit"):
            updated_h = float(
                planner.update_action_credit(
                    act_name,
                    success=bool(success),
                    actual_cost=float(actual_cost),
                    prediction_error=cal_err,
                )
            )
            if commitment is not None and commitment.chosen_action and commitment.chosen_action != act_name:
                planner.update_action_credit(
                    commitment.chosen_action,
                    success=bool(success),
                    actual_cost=float(actual_cost),
                    prediction_error=cal_err,
                )
            macro_actions = []
            if act_name.startswith(("macro:", "sop:")):
                macro_actions.append(act_name)
            if (
                commitment is not None
                and commitment.chosen_action
                and commitment.chosen_action != act_name
                and str(commitment.chosen_action).startswith(("macro:", "sop:"))
            ):
                macro_actions.append(str(commitment.chosen_action))
            if macro_actions and hasattr(planner, "get_action_beta_posterior"):
                eng_store = getattr(engine, "procedural_store", None) if engine is not None else None
                store = getattr(planner, "procedural_store", None) or eng_store
                wp = getattr(engine, "write_path", None) if engine is not None else None
                kv_s = (getattr(engine, "kv", None) if engine is not None else None) or getattr(planner, "kv_store", None) or self.kv_store
                for m_act in macro_actions:
                    alpha_v, beta_v, trials_v, p_post = planner.get_action_beta_posterior(m_act)
                    beta_post_p = float(p_post)
                    if trials_v >= SOP_PRUNE_MIN_TRIALS and p_post < SOP_PRUNE_POSTERIOR_THRESHOLD:
                        proc_id = m_act.split(":", 1)[1]
                        sop_obj = None
                        if store is not None:
                            if hasattr(store, "falsify_procedure"):
                                store.falsify_procedure(proc_id)
                            b_sops = getattr(store, "baked_sops", None) or getattr(store, "procedures", None)
                            if b_sops:
                                sop_obj = b_sops.get(proc_id)
                        sop_kv_key = f"sop:procedure:{proc_id}"
                        sop_payload: dict[str, Any] = {
                            "sop_id": proc_id, "procedure_id": proc_id,
                            "status": EpistemicStatus.SUPERSEDED.value,
                            "beta_alpha": float(alpha_v), "beta_beta": float(beta_v),
                            "beta_trials": int(trials_v), "p_success": float(p_post),
                        }
                        stamp_epistemic_status(sop_payload, EpistemicStatus.FALSIFIED, clear_superseded=False)
                        if sop_obj is not None:
                            sop_payload["name"] = str(getattr(sop_obj, "name", proc_id) or proc_id)
                            sop_payload["signature"] = str(getattr(sop_obj, "signature", "") or "")
                        elif kv_s is not None and hasattr(kv_s, "get_sync"):
                            cur_rec = kv_s.get_sync(sop_kv_key)
                            if cur_rec and hasattr(cur_rec.get("value"), "get"):
                                sop_payload = {**cur_rec["value"], **sop_payload}
                        prune_meta = {
                            "type": "baked_sop", "status": EpistemicStatus.SUPERSEDED.value,
                            "is_belief_revision": True, "supersedes": sop_kv_key,
                            "beta_alpha": float(alpha_v), "beta_beta": float(beta_v), "beta_trials": int(trials_v),
                            "p_success": float(p_post), "is_procedural_write": True,
                        }
                        stamp_epistemic_status(prune_meta, EpistemicStatus.FALSIFIED, clear_superseded=False)
                        if wp is not None and hasattr(wp, "write_command"):
                            wp.write_command(WriteCommand(
                                key=sop_kv_key, value=sop_payload, confidence=float(p_post), status=EpistemicStatus.FALSIFIED,
                                metadata=prune_meta, reason="sop_beta_posterior_falsified", is_procedural_write=True,
                            ), is_procedural_write=True)
                        elif wp is not None and hasattr(wp, "write"):
                            wp.write(
                                key=sop_kv_key, value=sop_payload, confidence=float(p_post),
                                metadata=prune_meta, reason="sop_beta_posterior_falsified", is_procedural_write=True,
                            )
                        planner._sop_prefix_cache = None
                        if store is not None and hasattr(store, "refresh_empirical_option_deltas"):
                            store._option_delta_sig = None
                            store.refresh_empirical_option_deltas(getattr(engine, "base_dir", None) if engine is not None else None)
                        sop_pruned = True
                        log_event(
                            "active.credit_assignment", "INFO",
                            "[SOP:PRUNE] %s falsified via Beta posterior p=%.4f (alpha=%.2f, beta=%.2f, trials=%d)",
                            m_act, float(p_post), float(alpha_v), float(beta_v), int(trials_v),
                        )

        if engine is not None:
            lat = getattr(engine, "latent", None)
            if lat is not None and hasattr(lat, "w_s"):
                try:
                    obs_arr = np.asarray(obs_latent, dtype=np.float32)
                    if pred_latent is not None and len(pred_latent) == obs_arr.size:
                        err_vec = obs_arr - np.asarray(pred_latent, dtype=np.float32)
                        lr_jepa = 0.04
                        lat.w_s = np.asarray(lat.w_s, dtype=np.float32) + lr_jepa * np.outer(err_vec, obs_arr)
                        # C5-T3: bounded credit — cap skalowany z wymiarem w_s (1.5*sqrt(dim)); stałe 2.0 zwijało I_32.
                        w_arr = np.asarray(lat.w_s, dtype=np.float64)
                        w_cap = _JEPA_W_S_CAP_DIM_SCALE * math.sqrt(max(1, int(w_arr.shape[0])))
                        w_fro = float(np.linalg.norm(w_arr))
                        if w_fro > w_cap:
                            lat.w_s = (w_arr * (w_cap / w_fro)).astype(np.float32)
                            log_event("active.credit_assignment", "DEBUG", "JEPA w_s norm %.3f clipped to dimension-scaled cap %.3f", w_fro, w_cap)
                    lat._last_divergence = max(float(getattr(lat, "last_divergence", 0.0) or 0.0), float(cal_err))
                except (RuntimeError, ValueError, TypeError) as exc:
                    log_event("active.credit_assignment", "WARNING", "JEPA credit adaptation error: %s", exc)
            if hasattr(engine, "note_predictive_activity"):
                engine.note_predictive_activity(surprise=float(cal_err))

        get_telemetry_sink().log_cognitive_pulse(
            "active_sensing.credit_assignment",
            {
                "prediction_calibration_error": float(cal_err),
                "brier_loss": float(brier),
                "log_loss": float(log_loss),
                "geodesic_error_rad": float(geo_err),
                "updated_hazard": float(updated_h),
            },
        )
        # Echo-free external label: the ONLY ground truth the sleep refit may calibrate against.
        _emit_external_truth_event(bool(success))
        return ActionOutcomeResult(
            plan_id=pid,
            action=act_name,
            success=bool(success),
            actual_cost=float(actual_cost),
            predicted_hazard=round(pred_h, 4),
            updated_hazard=round(updated_h, 4),
            brier_loss=brier,
            log_loss=log_loss,
            geodesic_error_rad=geo_err,
            prediction_calibration_error=cal_err,
            beta_posterior_p=beta_post_p,
            sop_pruned=sop_pruned,
        )

    def open_inquiry(self, envelope: EpistemicInquiryEnvelope | None) -> EpistemicInquiryEnvelope | None:
        """Registers an open epistemic frontier inquiry in bounded storage (cap=128)."""
        if envelope is None:
            return None
        new_entities = tuple(sorted(str(e).strip() for e in envelope.missing_or_conflicting_entities if str(e).strip()))
        with self._frontier_lock:
            if new_entities and all(ent.startswith("self:") for ent in new_entities):
                old_internal_ids = tuple(
                    inq_id
                    for inq_id, env in self._epistemic_frontier.items()
                    if inq_id != envelope.inquiry_id
                    and env.status == "OPEN"
                    and env.missing_or_conflicting_entities
                    and all(str(ent).strip().startswith("self:") for ent in env.missing_or_conflicting_entities)
                )
                self.close_frontier(old_internal_ids)
            if len(self._epistemic_frontier) >= 128 and envelope.inquiry_id not in self._epistemic_frontier and self._frontier_order:
                self.pop_frontier_entry(self._frontier_order[0])
            self._epistemic_frontier[envelope.inquiry_id] = envelope
            if envelope.inquiry_id not in self._frontier_order:
                self._frontier_order.append(envelope.inquiry_id)
            return envelope

    def snapshot_open_frontier(self) -> tuple[EpistemicInquiryEnvelope, ...]:
        """Returns a frozen, newest-first snapshot; does not release or mutate entries."""
        with self._frontier_lock:
            open_envs = (env for env in self._epistemic_frontier.values() if env.status == "OPEN")
            return tuple(sorted(open_envs, key=lambda env: env.created_at, reverse=True))

    def pop_frontier_entry(self, inquiry_id: str) -> EpistemicInquiryEnvelope | None:
        """Takes and removes one frontier entry; the sole primitive destructive read."""
        with self._frontier_lock:
            env = self._epistemic_frontier.pop(str(inquiry_id or "").strip(), None)
            if env is not None and env.inquiry_id in self._frontier_order:
                self._frontier_order.remove(env.inquiry_id)
            return env

    def close_frontier(self, inquiry_ids: Iterable[str]) -> tuple[str, ...]:
        """Closes/releases each supplied inquiry through the single frontier owner."""
        taken = (self.pop_frontier_entry(inquiry_id) for inquiry_id in tuple(inquiry_ids))
        return tuple(env.inquiry_id for env in taken if env is not None)

    def get_open_frontier(self) -> list[EpistemicInquiryEnvelope]:
        """Returns open epistemic frontier entries directly as typed ``EpistemicInquiryEnvelope`` structs."""
        return list(self.snapshot_open_frontier())

    def resolve_matching_inquiries(self, key: str, value: Any, confidence: float = 1.0) -> list[str]:
        """Closes matching open inquiries; wire contract is a materialized list, never None."""
        if float(confidence) < 0.70:
            return []
        raw_txt = f"{key} {value}".lower()
        fact_tokens = set(re.findall(r"[^\W_]+", raw_txt))
        fact_tokens.update(part for part in raw_txt.replace(":", " ").split() if part)
        matched_ids: list[str] = []
        for env in self.snapshot_open_frontier():
            matched = False
            for ent in env.missing_or_conflicting_entities:
                ent_low = str(ent or "").strip().lower()
                if not ent_low:
                    continue
                if ent_low in raw_txt or ent_low in fact_tokens:
                    matched = True
                    break
                ent_parts = {part for part in re.findall(r"[^\W_]+", ent_low) if len(part) >= 4}
                if ent_parts & fact_tokens:
                    matched = True
                    break
            if matched:
                matched_ids.append(env.inquiry_id)
        return list(self.close_frontier(matched_ids))

    def remember_oed_probe(self, recommendation: OedProbeRecommendation) -> None:
        """Caches a frozen typed OED recommendation, never a mutable mapping."""
        self._last_oed_probe = recommendation

    def last_oed_probe(self) -> OedProbeRecommendation | None:
        """Returns the frozen cached recommendation by reference."""
        return self._last_oed_probe

    def clear_last_oed_probe(self) -> None:
        """Drops the cached recommendation after its frontier inquiry has been resolved."""
        self._last_oed_probe = None

    def select_next_oed_probe(
        self, *, engine: Any, u_epist_nats: float, regime: str, token_budget: int = 1500,
    ) -> OedProbeRecommendation | None:
        """V360: Selects top-1 I(theta;y|a)/cost probe when u_epist_nats > 0.85, open frontier > 0, regime != CRYSTALLIZED."""
        return select_next_oed_probe_for_sensing(
            self, engine=engine, u_epist_nats=u_epist_nats, regime=regime, token_budget=token_budget,
        )

    def close_oed_observation(
        self, **kwargs: Any,
    ) -> OedObservationResult:
        """V360: Closes OED loop on observation: updates pyAgrum target entropy, source_trust, and frontier."""
        return close_oed_observation_for_sensing(self, **kwargs)

    def set_entity_temperature(self, entity: str, temperature: float, *, persist: bool = True) -> None:
        """V157 FIX-5: explicitly sets raw cognitive temperature for entity (exact id)."""
        raw_str = str(entity or "").strip().lower()
        if raw_str.startswith("sense:temp:") or has_recursive_prefix(raw_str):
            return
        ent_lower = self._strip_sense_temp_prefix(raw_str)
        if not ent_lower:
            return
        clean_id = ent_lower.split(":")[-1]
        val = max(0.0, min(1.0, float(temperature)))
        self._entity_temperatures[ent_lower] = val
        if clean_id and clean_id != ent_lower:
            self._entity_temperatures[clean_id] = val
        if persist:
            self._persist_entity_state(ent_lower)

    def _persist_entity_state(self, entity_id: str) -> None:
        """V157 FIX-5 & V333-OMEGA: writes canonical sense:temp:<id> via internal metadata gate without recursion or vector/graph bloat."""
        clean_ent = self._strip_sense_temp_prefix(entity_id)
        if not clean_ent:
            return
        payload = {
            "cooling": self._entity_coolings.get(clean_ent, 1.0),
            "successes": self._entity_successes.get(clean_ent, 0),
            "temperature": self._entity_temperatures.get(clean_ent, 0.0),
        }
        target_keys = {f"sense:temp:{clean_ent}"}
        clean_tail = self._clean_id(clean_ent)
        if clean_tail:
            target_keys.add(f"sense:temp:{clean_tail}")
        for key in target_keys:
            if has_recursive_prefix(key):
                continue
            try:
                meta_write = self.write_path.set_internal_metadata_sync if self.write_path is not None else None
                if callable(meta_write):
                    meta_write(
                        key,
                        payload,
                        confidence=0.9,
                        metadata={"reach": "agent_internal", "s2e_internal": True},
                        reason="V157-substrate-grounding",
                    )
                    continue
                if self.kv_store is not None and callable(self.kv_store.set_internal_metadata_sync):
                    self.kv_store.set_internal_metadata_sync(
                        key,
                        payload,
                        confidence=0.9,
                        metadata={"reach": "agent_internal", "s2e_internal": True},
                        reason="V157-substrate-grounding",
                    )
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                log_event('active', 'WARNING', '[PRED:TEMP_PERSIST_FAIL] sense:temp write failed: %s (%s)', key, exc)

    def _hydrate_entity_states(self) -> None:
        """V157 FIX-5 & V171: loads sense:temp:* entries at init; never raises (logs)."""
        if self.kv_store is None:
            return
        load = self.kv_store.get_sync
        if not callable(load):
            return
        search = self.kv_store.search_candidates_sync
        keys = []
        if callable(search):
            try:
                res = search("sense:temp:")
                if hasattr(res, "keys") and not isinstance(res, set):
                    keys = list(res.keys())
                elif isinstance(res, (list, tuple, set)):
                    keys = [
                        r if isinstance(r, str)
                        else r[0] if isinstance(r, (tuple, list)) and len(r) > 0
                        else getattr(r, "key", None)
                        for r in res
                    ]
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                log_event('active', 'WARNING', '[PRED:TEMP_HYDRATE_FAIL] key scan failed: %s', exc)
                keys = []
        for key in keys:
            if not key or not str(key).startswith("sense:temp:"):
                continue
            ent = str(key)[len("sense:temp:"):]
            try:
                payload = load(key)
                if not payload:
                    continue
                blob = payload.get("value", payload) if isinstance(payload, dict) else payload
                if isinstance(blob, str):
                    blob = native_json.loads(blob)
                if not hasattr(blob, "get"):
                    continue
                self._entity_coolings[ent] = float(blob.get("cooling", 1.0))
                self._entity_successes[ent] = int(blob.get("successes", 0))
                self._entity_temperatures[ent] = float(blob.get("temperature", 0.0))
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                log_event('active', 'WARNING', '[PRED:TEMP_HYDRATE_FAIL] sense:temp read failed: %s (%s)', key, exc)

    def _clean_id(self, entity_id: str) -> str:
        return str(entity_id).strip().lower().split(":")[-1]

    def snapshot(self) -> dict[str, dict[str, int | float]]:
        """V157 FIX-5: full introspection of entity state (exact ids)."""
        return {
            "coolings": dict(self._entity_coolings), "successes": dict(self._entity_successes),
            "temperatures": dict(self._entity_temperatures),
        }

    def to_dict(self) -> dict[str, dict[str, int | float]]:
        """Alias of snapshot() for substrate contract tests."""
        return self.snapshot()

    def restore(self, blob: Mapping[str, Mapping[str, int | float]]) -> None:
        """V157 FIX-5: rebuild internal state from a snapshot(); in place."""
        if not hasattr(blob, "get"):
            raise ValueError("[PRED:RESTORE_FAIL] snapshot() must return dict")
        self._entity_coolings = {str(k): float(v) for k, v in (blob.get("coolings") or {}).items()}
        self._entity_successes = {str(k): int(v) for k, v in (blob.get("successes") or {}).items()}
        self._entity_temperatures = {str(k): float(v) for k, v in (blob.get("temperatures") or {}).items()}

    def from_dict(self, blob: Mapping[str, Mapping[str, int | float]] | None = None, **kwargs: Any) -> "ActiveSensingEngine":
        """V157 FIX-5: classmethod-like factory; returns a fresh instance h"""
        if blob is None:
            # instance-restores-self form (used by some test call sites)
            raise TypeError("ActiveSensingEngine.from_dict requires a snapshot dict")
        engine = ActiveSensingEngine(**kwargs)
        engine.restore(blob)
        return engine

    def is_entity_critical(self, entity: str) -> bool:
        """Sprawdza, czy encja notuje błędy CRITICAL, z uwzględnieniem histerezy chłodzenia i powrotu do krystalizacji."""
        ent_lower = str(entity).strip().lower()
        if not ent_lower:
            return False

        clean_id = ent_lower.split(":")[-1]

        # Jeśli encja odnotowała serię sukcesów po błędzie lub temperatura spadła poniżej progu krystalizacji
        succ = max(self._entity_successes.get(ent_lower, 0), self._entity_successes.get(clean_id, 0))
        if succ >= 3:
            return False

        temp = min(self.get_entity_temperature(ent_lower), self.get_entity_temperature(clean_id))
        if temp < 0.15:
            return False

        for err in reversed(self.error_history):
            target = str(err.target_entity).strip().lower()
            if (target == ent_lower or target.split(":")[-1] == clean_id) and (
                err.severity.upper() == "CRITICAL" or err.discrepancy_score >= 0.70
            ):
                return True
        return False

    def _explicit_cooling_factor(self, ent_lower: str, clean_id: str) -> float:
        """C2-T3: czynnik schłodzenia dla rejestru explicit (coolings × success decay)."""
        mult = min(self._entity_coolings.get(ent_lower, 1.0), self._entity_coolings.get(clean_id, 1.0))
        succ = max(self._entity_successes.get(ent_lower, 0), self._entity_successes.get(clean_id, 0))
        return mult * (0.75 ** succ)

    def get_entity_temperature(self, entity: str) -> float:
        """Oblicza lokalną temperaturę poznawczą T_cogn dla encji z uwzględnieniem czynnika schłodzenia."""
        ent_lower = str(entity).strip().lower()
        if not ent_lower:
            return 0.0
        clean_id = ent_lower.split(":")[-1]
        # V157 FIX-5 + C2-T3: explicit temperature (exact id) ma priorytet, ale MUSI podlegać schłodzeniu.
        if ent_lower in self._entity_temperatures:
            return float(self._entity_temperatures[ent_lower]) * self._explicit_cooling_factor(ent_lower, clean_id)
        if clean_id != ent_lower and clean_id in self._entity_temperatures:
            return float(self._entity_temperatures[clean_id]) * self._explicit_cooling_factor(ent_lower, clean_id)
        scores = []
        for err in self.error_history:
            target = str(err.target_entity).strip().lower()
            # V157.6: hierarchical exact identity — 'ns:entity' == 'entity' (same coordinate tail).
            if target == ent_lower or target.split(":")[-1] == clean_id:
                scores.append(float(err.discrepancy_score) ** 2)
        if not scores:
            return 0.0
        base_temp = float(sum(scores) / len(scores))
        cooling_mult = min(self._entity_coolings.get(ent_lower, 1.0), self._entity_coolings.get(clean_id, 1.0))
        succ = max(self._entity_successes.get(ent_lower, 0), self._entity_successes.get(clean_id, 0))
        if succ > 0:
            cooling_mult *= (0.75 ** succ)
        return float(max(0.0, base_temp * cooling_mult))

    def evaluate_multivariate_state_anomaly(
        self,
        state_vec: Sequence[float] | np.ndarray,
        history_matrix: np.ndarray,
        *,
        entity: str | None = None,
        alpha: float = 0.01,
    ) -> dict[str, bool | float | str]:
        """Detects multivariate state anomalies via MinCovDet/LedoitWolf Mahalanobis D^2 vs chi2."""
        x = np.asarray(state_vec, dtype=np.float64).ravel()
        h = np.asarray(history_matrix, dtype=np.float64)
        p = int(x.size)
        if p == 0 or h.ndim != 2 or h.shape[1] != p or h.shape[0] < 6:
            return {"is_anomaly": False, "mahalanobis_d2": 0.0, "chi2_threshold": 0.0, "estimator": "insufficient_data"}

        threshold = float(chi2.ppf(1.0 - float(alpha), df=p))
        estimator_used = "MinCovDet"
        cov_est: Any
        if h.shape[0] >= p + 5 and np.min(np.std(h, axis=0)) > 1e-6:
            try:
                cov_est = MinCovDet(random_state=42).fit(h)
                d2 = float(cov_est.mahalanobis(x.reshape(1, -1))[0])
            except (ValueError, np.linalg.LinAlgError):
                estimator_used = "LedoitWolf"
                cov_est = LedoitWolf(store_precision=True).fit(h)
                d2 = float(cov_est.mahalanobis(x.reshape(1, -1))[0])
        else:
            estimator_used = "LedoitWolf"
            cov_est = LedoitWolf(store_precision=True).fit(h)
            d2 = float(cov_est.mahalanobis(x.reshape(1, -1))[0])

        is_anomaly = bool(math.isfinite(d2) and d2 > threshold)
        temp_after = self.get_entity_temperature(entity) if entity else 0.0
        if is_anomaly and entity:
            delta_t = min(0.50, 0.15 * math.log1p(d2 / max(threshold, 1e-6)))
            new_temp = min(1.0, max(temp_after, 0.20) + delta_t)
            can_persist = self.write_path is not None or self.kv_store is not None
            self.set_entity_temperature(entity, new_temp, persist=can_persist)
            temp_after = self.get_entity_temperature(entity)
            self.open_inquiry(
                EpistemicInquiryEnvelope(
                    inquiry_id=f"mcd_{uuid.uuid4().hex[:10]}",
                    uncertainty_type="EPISTEMIC_GAP",
                    missing_or_conflicting_entities=(str(entity),),
                    expected_info_gain_nats=min(2.0, 0.5 * math.log1p(d2 / max(threshold, 1e-6))),
                    disambiguating_probe=f"mcd_anomaly:{entity}:d2={d2:.2f}",
                    query=f"multivariate_mahalanobis_anomaly D2={d2:.2f}>chi2={threshold:.2f}",
                    created_at=time.time(),
                )
            )
        return {
            "is_anomaly": is_anomaly,
            "mahalanobis_d2": round(float(d2), 4),
            "chi2_threshold": round(float(threshold), 4),
            "estimator": estimator_used,
            "entity_temperature": round(float(temp_after), 4),
        }

_GLOBAL_ACTIVE_SENSING: ActiveSensingEngine | None = None

def get_active_sensing_engine() -> ActiveSensingEngine:
    """Zwraca globalny singleton instancji ActiveSensingEngine."""
    global _GLOBAL_ACTIVE_SENSING
    if _GLOBAL_ACTIVE_SENSING is None:
        _GLOBAL_ACTIVE_SENSING = ActiveSensingEngine()
    return _GLOBAL_ACTIVE_SENSING


"""
ATLAS Cognitive Layer: Closed-Loop Predictive Coder (V27+ Architecture).

Implements active sensing discrepancy computation, severity gating,
controlled auto-annealing, and closed-loop world model writeback.
"""


class PredictiveCoder:
    """
    Closed-Loop Active Sensing & Predictive Coding Engine.

    Pętla kognitywna predykcji:
    Predykcja (oczekiwanie) -> Obserwacja -> Błąd Predykcji (discrepancy) ->
    Bramkowanie tolerancji -> Anneal (tylko na MODERATE+) ->
    ZAMKNIĘCIE PĘTLI: Writeback faktu korekcyjnego do KV (observation:X:last_observed)
    i krawędzi do grafu wiedzy (world_model_updated: True).
    """

    def __init__(
        self,
        engine: Any = None,
        causal_engine: Any = None,
        active_sensing: Any = None,
    ) -> None:
        self.engine = engine
        self.causal_engine = causal_engine
        self.active_sensing = active_sensing
        self.precision_tensor: Any | None = None
        self._bg_tasks: set[asyncio.Task[Any]] = set()

    def _on_bg_task_done(self, task: asyncio.Task[Any]) -> None:
        self._bg_tasks.discard(task)
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            log_event("cognitive", "WARNING", "[PredictiveCoder] Background task failed: %r", exc)

    def compute_discrepancy(
        self,
        observed: Any,
        expected: Any,
        tolerance: float | None = None,
    ) -> dict[str, bool | float | str]:
        """
        Computes numeric or categorical discrepancy between observed and expected sensory states.
        Respects tolerance thresholds to prevent low-level noise from triggering system alarms.
        """
        # C2-T3: brak zarejestrowanego oczekiwania (expected=None) — nic do sfalsyfikowania,
        # ZERO porównania obserwacji ze stringiem "None" i fałszywego CRITICAL.
        if expected is None:
            return {"has_error": False, "severity": "NONE", "discrepancy_score": 0.0, "relative_diff": 0.0, "diff": 0.0}
        obs_str = str(observed).strip()
        exp_str = str(expected).strip()

        # Try numeric evaluation first
        try:
            obs_num = float(obs_str)
            exp_num = float(exp_str)

            diff = abs(obs_num - exp_num)
            tol = float(tolerance) if tolerance is not None else 0.0

            if diff <= tol:
                return {
                    "has_error": False,
                    "severity": "NONE",
                    "discrepancy_score": 0.0,
                    "relative_diff": 0.0,
                    "diff": diff,
                }

            if tolerance is None and diff < 1e-5:
                return {
                    "has_error": False,
                    "severity": "NONE",
                    "discrepancy_score": 0.0,
                    "relative_diff": 0.0,
                    "diff": diff,
                }

            scale_anchor = max(abs(exp_num), abs(obs_num), 1.0)
            rel_diff = diff / scale_anchor
            score = min(1.0, max(0.0, rel_diff))

            if score < 0.10:
                severity = "LOW"
            elif score < 0.50:
                severity = "MODERATE"
            else:
                severity = "CRITICAL"

            return {
                "has_error": True,
                "severity": severity,
                "discrepancy_score": score,
                "relative_diff": rel_diff,
                "diff": diff,
            }
        except (ValueError, TypeError):
            # Categorical string comparison (Zero-Trust Grounding: no Jaccard bag-of-words fallacy)
            obs_clean = obs_str.strip().lower()
            exp_clean = exp_str.strip().lower()
            if obs_clean == exp_clean:
                return {
                    "has_error": False,
                    "severity": "NONE",
                    "discrepancy_score": 0.0,
                    "relative_diff": 0.0,
                    "diff": 0.0,
                }

            # Niezgodność semantyczna lub negacja w telemetrii kategorialnej
            # (np. "healthy" vs "not healthy") stanowi twarde naruszenie predykcji.
            return {
                "has_error": True,
                "severity": "CRITICAL",
                "discrepancy_score": 1.0,
                "relative_diff": 1.0,
                "diff": 1.0,
            }

    async def _trigger_active_annealing(
        self, target_entity: str, score: float, severity: str, params: dict[str, Any]
    ) -> tuple[bool, dict[str, Any] | None]:
        causal = self.causal_engine or (self.engine.causal_engine if self.engine and hasattr(self.engine, "causal_engine") else None)
        if causal is None or not hasattr(causal, "recalibrate_graph_with_annealer"):
            return False, None

        sync_anneal = bool(params.get("sync_anneal", False))
        wp = getattr(causal, "write_path", None) or (self.engine.write_path if self.engine is not None else None)
        pt = self.precision_tensor or (self.engine.precision_tensor if self.engine is not None else None)
        act_s = (self.engine.active_sensing if self.engine is not None else None) or self.active_sensing
        if sync_anneal:
            try:
                anneal_result = await causal.recalibrate_graph_with_annealer(
                    target_entity=target_entity,
                    write_path=wp,
                    precision_tensor=pt,
                    active_sensing=act_s,
                )
                anneal_summary = " ".join(f"{k}={v}" for k, v in anneal_result.items()) if anneal_result else str(anneal_result)
                log_event('cognitive', 'DEBUG', "[PredictiveCoder] Active sensing sync anneal completed for '%s' (disc=%.4f, sev=%s) -> %s", target_entity, score, severity, anneal_summary)
                return True, anneal_result
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as a_exc:
                log_event('cognitive', 'DEBUG', 'Sync auto-anneal execution failed: %s', a_exc)
                return True, None

        async def _run_annealer_bg() -> None:
            try:
                res = await causal.recalibrate_graph_with_annealer(
                    target_entity=target_entity,
                    write_path=wp,
                    precision_tensor=pt,
                    active_sensing=act_s,
                )
                res_summary = " ".join(f"{k}={v}" for k, v in res.items()) if res else str(res)
                log_event('cognitive', 'DEBUG', "[PredictiveCoder] Decoupled background auto-anneal completed for '%s' (disc=%.4f, sev=%s) -> %s", target_entity, score, severity, res_summary)
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as bg_exc:
                log_event('cognitive', 'DEBUG', 'Background auto-anneal execution failed: %s', bg_exc)

        try:
            loop = asyncio.get_running_loop()
            task = loop.create_task(_run_annealer_bg())
            self._bg_tasks.add(task)
            task.add_done_callback(self._on_bg_task_done)
            await asyncio.sleep(0)
            return True, {"status": "scheduled_background", "target_entity": target_entity}
        except RuntimeError as loop_exc:
            log_event('cognitive', 'DEBUG', 'No active loop for background anneal: %s', loop_exc)
            return True, None

    async def _writeback_world_model(
        self, target_entity: str, observed_value: Any, expected_value: Any, score: float, severity: str
    ) -> tuple[bool, str]:
        tensor = self.precision_tensor or (
            self.engine.precision_tensor if self.engine is not None else None
        )
        if tensor is not None and hasattr(tensor, "record_sensory_observation"):
            try:
                tensor.record_sensory_observation(
                    channel=EpistemicSource.TOOL_OUTPUT,
                    error_magnitude=score,
                )
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as p_err:
                log_event('cognitive', 'DEBUG', 'PredictiveCoder precision tensor update failed: %s', p_err)

        writeback_key = f"observation:{target_entity}:last_observed"
        meta = {
            "source_type": "sensor_observation",
            "target_entity": target_entity,
            "expected_value": expected_value,
            "discrepancy_score": score,
            "severity": severity,
            "timestamp": time.time(),
            "ttl": 3600,
            "subject": str(target_entity),
            "predicate": "observed_state",
            "object": str(observed_value),
        }

        world_model_updated = False
        write_path = self.engine.write_path if self.engine is not None else None
        is_configured_wp = write_path is not None and (
            callable(getattr(write_path, "write_command_async", None)) or callable(getattr(write_path, "write_async", None))
        )
        if is_configured_wp:
            try:
                if callable(getattr(write_path, "write_command_async", None)):
                    res_w = await write_path.write_command_async(WriteCommand(
                        key=writeback_key, value=observed_value, confidence=1.0, metadata=meta, reason="active_sensing_writeback",
                    ))
                else:
                    res_w = write_path.write_async(
                        key=writeback_key, value=observed_value, confidence=1.0, metadata=meta, reason="active_sensing_writeback",
                    )
                    if inspect.isawaitable(res_w):
                        res_w = await res_w
                world_model_updated = res_w.persisted if isinstance(res_w, WriteReceipt) else bool(res_w and res_w.get("persisted") is True)
                if world_model_updated:
                    log_event('cognitive', 'INFO', '[PredictiveCoder] Closed-loop writeback committed via EpistemicWritePath: %s = %s', writeback_key, observed_value)
                else:
                    res_summary = f"status={res_w.status} action={res_w.action} reason={res_w.reason}" if isinstance(res_w, WriteReceipt) else (" ".join(f"{k}={v}" for k, v in res_w.items()) if res_w else str(res_w))
                    log_event('cognitive', 'WARNING', '[PredictiveCoder] Closed-loop writeback rejected by EpistemicWritePath: %s = %s (%s)', writeback_key, observed_value, res_summary)
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as wp_exc:
                log_event('cognitive', 'ERROR', '[PredictiveCoder] Active sensing write_path writeback failed: %s', wp_exc)
                raise RuntimeError(f"Active sensing writeback failed for '{writeback_key}': {wp_exc}") from wp_exc
        else:
            log_event("cognitive", "WARNING", "[PredictiveCoder] EpistemicWritePath unavailable on engine; rejecting direct KV writeback bypass.")

        if world_model_updated:
            get_telemetry_sink().log_active_sensing(
                writeback_key=writeback_key,
                observed_value=observed_value,
                status="committed",
            )

        eff_wp = self.engine.write_path if self.engine is not None else None
        if eff_wp is not None and callable(getattr(eff_wp, "commit_relation", None)):
            try:
                if eff_wp.commit_relation(
                    str(target_entity),
                    "observed_state",
                    str(observed_value),
                    confidence=1.0,
                    timestamp=time.time(),
                ):
                    world_model_updated = True
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as g_exc:
                log_event('cognitive', 'DEBUG', 'Active sensing graph relation update failed: %s', g_exc)

        return world_model_updated, writeback_key

    async def execute_sensing(
        self,
        params: Mapping[str, str | float | int | bool | None],
        graph_client: Any = None,
    ) -> dict[str, str | bool | float | dict[str, str | bool | float | dict[str, str | int | float | bool] | None] | None]:
        """
        Executes an active sensing cycle with closed-loop world model writeback.
        """
        target_entity = str(params.get("target_entity") or params.get("probe") or params.get("target") or "")
        observed_value = params.get("observed_value") if "observed_value" in params else params.get("observed")
        expected_value = params.get("expected_value") if "expected_value" in params else params.get("expected")

        if not target_entity:
            raise ValueError("Target entity or probe name is required for active sensing")
        if observed_value is None or (isinstance(observed_value, str) and not observed_value.strip()):
            raise ValueError("observed_value is required and cannot be None or empty for active sensing")

        tolerance_val: float | None = None
        if "tolerance" in params and params["tolerance"] is not None:
            try:
                tolerance_val = float(params["tolerance"])
            except (ValueError, TypeError):
                tolerance_val = None

        if expected_value is None and self.active_sensing is not None:
            checks = self.active_sensing.expectation_checks()
            for chk in checks:
                if getattr(chk, "target_entity", None) == target_entity:
                    expected_value = chk.expected_value
                    if tolerance_val is None and getattr(chk, "tolerance", None) is not None:
                        tolerance_val = chk.tolerance
                    break

        disc_report = self.compute_discrepancy(observed_value, expected_value, tolerance=tolerance_val)
        has_error = disc_report["has_error"]
        severity = disc_report["severity"]
        score = disc_report["discrepancy_score"]

        should_anneal = has_error and (severity in ("MODERATE", "CRITICAL") or score >= 0.10)
        anneal_triggered = False
        anneal_result: dict[str, Any] | None = None

        if has_error:
            action_desc = "auto_anneal_triggered" if should_anneal else "error_detected"
            get_telemetry_sink().log_surprise(
                target_entity=target_entity,
                severity=severity,
                discrepancy_score=score,
                expected_val=expected_value,
                observed_val=observed_value,
                action=action_desc,
            )

        if should_anneal:
            anneal_triggered, anneal_result = await self._trigger_active_annealing(
                target_entity, score, severity, params
            )

        world_model_updated = False
        writeback_key: str | None = None
        if has_error and severity in ("MODERATE", "CRITICAL"):
            world_model_updated, writeback_key = await self._writeback_world_model(
                target_entity, observed_value, expected_value, score, severity
            )

        if has_error and self.active_sensing is not None:
            try:
                p_err = PredictionError(
                    check_id=str(params.get("check_id") or f"chk_{target_entity}"),
                    target_entity=target_entity,
                    predicate=str(params.get("predicate") or "observed_state"),
                    expected_value=str(expected_value),
                    observed_value=str(observed_value),
                    discrepancy_score=score,
                    severity=severity,
                    timestamp=time.time(),
                    world_model_updated=world_model_updated,
                )
                if hasattr(self.active_sensing, "error_history"):
                    self.active_sensing.error_history.append(p_err)
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as pe_exc:
                log_event('cognitive', 'DEBUG', 'Active sensing record error failed: %s', pe_exc)

        verdict = PredictionVerdict(
            verdict_id=f"verdict_{uuid.uuid4().hex[:8]}",
            status="ok",
            has_error=has_error,
            severity=severity,
            discrepancy_score=score,
            target_entity=target_entity,
            expected_value=expected_value,
            observed_value=observed_value,
            tolerance=tolerance_val,
            anneal_triggered=anneal_triggered,
            world_model_updated=world_model_updated,
            timestamp=time.time(),
            message=("Observation matches expectation." if not has_error else f"Prediction error: {observed_value} vs {expected_value} ({severity}, disc={score:.4f})."),
            metadata={"writeback_key": writeback_key, "relative_diff": disc_report.get("relative_diff", 0.0), "diff": disc_report.get("diff", 0.0), "anneal_result": anneal_result},
        )

        resp: dict[str, Any] = {
            "verdict_id": verdict.verdict_id, "status": verdict.status, "has_error": verdict.has_error, "severity": verdict.severity,
            "discrepancy_score": verdict.discrepancy_score, "target_entity": verdict.target_entity, "expected_value": verdict.expected_value,
            "observed_value": verdict.observed_value, "tolerance": verdict.tolerance, "anneal_triggered": verdict.anneal_triggered,
            "world_model_updated": verdict.world_model_updated, "timestamp": verdict.timestamp, "message": verdict.message, "metadata": verdict.metadata,
        }
        resp["prediction_error"] = {"has_error": has_error, "severity": severity, "discrepancy_score": score, "target_entity": target_entity, "observed": observed_value, "expected": expected_value}
        if anneal_result is not None:
            resp["anneal_details"] = anneal_result
        return resp


_STRICT_FORBIDDEN_META_SEGMENTS = frozenset({
    "name", "conversation", "statement", "text", "sentence", "paragraph",
    "utterance", "question", "answer", "wrote", "said", "asked", "replied",
})


class OmniRouteShadowWorker:
    """
    Faza D: Asynchroniczny Shadow Worker na OmniRoute (Micro-LLM Extraction).

    Konsumuje tury konwersacji z kolejki asynchronicznej i wywołuje lekki, tani model (np. Qwen-mini)
    przez lokalne proxy OmniRoute (konfigurowalne przez ATLAS_OMNIRUTE_URL, np. http://127.0.0.1:8000/v1/chat/completions) do precyzyjnej ekstrakcji SPO.
    Następnie przekazuje fakty do MemoryOrchestrator w celu arbitrażu epistemicznego i UPSERT-u do grafu.
    """

    EXTRACTION_SYSTEM_PROMPT = (
        "Jesteś precyzyjnym silnikiem ekstrakcji wiedzy dla pamięci agenta AI.\n"
        "Twoim zadaniem jest wyciągnięcie ze strumienia konwersacji wyłącznie twardych faktów, "
        "zmiennych konfiguracyjnych, parametrów i relacji między encjami.\n"
        "Detoksykacja proweniencji: NIE oznaczaj faktów jako \"user_explicit\" —\n"
        "ekstrakcja cieniowa nigdy nie jest bezpośrednim dowodzeniem użytkownika; "
        "fakty pochodzące z tej ekstrakcji mają source_type \"shadow_inference\".\n"
        "PILAR I (Strict EAV): Każdy subject MUSI spełniać format hierarchical EAV: entity:sub:attribute (np. 'fact:project:api_port_and_db'). "
        "Klucze bez separatora dwukropka lub spłaszczone są odrzucane.\n"
        "V164 (GRAMATYKA NOMINALNA): KAŻDY segment subject (oraz object-przedmiot) MUSI być rzeczownikiem "
        "nazwowym (mianownik, konkret, encja domenowa) — NIGDY formą czasownikową, zaimkiem, partykułą "
        "ani słowem-meta ('name', 'user', 'conversation', 'statement', 'text'). "
        "Pisownia: snake_case, lowercase, identyfikatory domenowe z kontekstu (np. 'projekt', 'api_port', 'api_gate'). "
        "Przykład ODRZUCANY przez walidator: subject='name:user:wrote' (segment czasownikowy); "
        "odpowiednik POPRAWNY: subject='user:nickname:alpha'.\n"
        "Zwięzłość (V327-CLOSEOUT §3, obowiązuje OD PIERWSZEJ odpowiedzi): zwracaj MAKSYMALNIE 5 "
        "najważniejszych faktów, krótkie wartości w polu object, bez wyjaśnień i komentarzy.\n"
        "Zwróć WYŁĄCZNIE poprawny blok JSON (tablica obiektów) bez żadnego dodatkowego tekstu ani wstępu:\n"
        "[\n"
        '  {"subject": "entity:sub:attribute", "predicate": "relacja_lub_parametr", "object": "wartość", '
        '"source_type": "tool_output"|"agent_inference"|"shadow_inference", "confidence": 1.0, "is_state_variable": true|false}\n'
        "]"
    )

    def __init__(
        self,
        orchestrator: Any,
        api_base: str | None = None,
        model: str | None = None,
        api_key: str = "omniroute-local",
        timeout: float = 25.0,
        max_retries: int = 2,
        http_client_fn: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
    ):
        self.orchestrator = orchestrator
        cfg = get_config()
        self.api_base = (api_base or cfg.omniroute_url).rstrip("/")
        self.model = model or cfg.shadow_model
        self.api_key = api_key
        self.timeout = timeout
        self.max_retries = max_retries
        self._custom_http_client = http_client_fn
        self._http_client: httpx.AsyncClient | None = None
        self._http_client_loop: asyncio.AbstractEventLoop | None = None
        # V327-CLOSEOUT §3: zamknięcia transportu zaplanowane przez _reset_http_client().
        self._pending_close_tasks: "set[asyncio.Task[None]]" = set()

        self.turn_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=1000)
        self._worker_task: asyncio.Task | None = None
        self._is_running: bool = False

        # V89/T2: śledzenie statusu ekstrakcji (ZAKAZ cichego sukcesu).
        self.last_extraction_status: dict[str, Any] = {
            "source": None,
            "error_code": None,
            "error": None,
            "fallback_used": False,
        }
        # Wyniki per-tura (RPC `shadow_drain`) w bounded bufferze.
        self.completed_turns: deque[dict[str, Any]] = deque(maxlen=1000)
        self._in_flight: int = 0
        self.shadow_extractions_ok: int = 0
        self.shadow_extractions_failed: int = 0
        self._onnx_relex = OnnxRelexAdapter()

        # Rejestracja ekstrakcji w orkiestratorze
        self.orchestrator.shadow_extractor = self._extract_spo

    @property
    def queue_depth(self) -> int:
        return self.turn_queue.qsize()

    @property
    def _queue(self) -> asyncio.Queue[dict[str, Any]]:
        """V327-CLOSEOUT §3: powierzchnia inspekcji kolejki — turn_data zachowuje realny session_id."""
        return self.turn_queue

    def _reset_http_client(self) -> None:
        """V327-CLOSEOUT §3: porzuca bieżący transport httpx (klient -> None).

        Wołane ZAWSZE przed attempt=2 w pętli retry: po ReadTimeout/TransportError
        klient dzierży martwym pooled connection, więc retry na tym samym kliencie
        zjada pełny timeout ponownie. Kolejne żądanie przez _get_http_client()
        dostaje świeży transport. Zamknięcie starego klienta jest jawnie
        zaplanowane/logowane — zero cichego porzucenia.
        """
        client = self._http_client
        self._http_client = None
        self._http_client_loop = None
        if client is None:
            return
        aclose_outcome = client.aclose()
        if not inspect.isawaitable(aclose_outcome):
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            # Reset poza czynną pętlą (np. inspekcja w testach): jawnie porzucamy i logujemy.
            aclose_outcome.close()
            log_event(
                "active", "WARNING",
                "[ShadowWorker] http client reset bez czynnej pętli eventów; transport porzucony.",
            )
            return
        close_task = loop.create_task(aclose_outcome)
        self._pending_close_tasks.add(close_task)
        close_task.add_done_callback(self._pending_close_tasks.discard)


    @property
    def in_flight(self) -> int:
        return self._in_flight

    def pop_completed(self) -> list[dict[str, str | int | list[str] | dict[str, str | int | float | bool]]]:
        """Zwraca i czyści wyniki tur przetworzonych od ostatniego wywołania."""
        done = list(self.completed_turns)
        self.completed_turns.clear()
        return done

    async def flush(self, wait_s: float = 2.0) -> int:
        """Deterministyczny drenaż: przetwarza kolejkę i czeka na turę w locie.

        `shadow_drain` musi widzieć skutek tury wcześniej podanej przez
        `shadow_enqueue`, nawet gdy pętla `_worker_loop` skonsumowała ją
        równolegle — dlatego czekamy na `_in_flight == 0`.
        """
        deadline = time.monotonic() + max(0.0, wait_s)
        processed = await self.process_all_pending()
        while time.monotonic() < deadline and (not self.turn_queue.empty() or self._in_flight > 0):
            await asyncio.sleep(0.02)
            processed += await self.process_all_pending()
        return processed

    def _record_extraction(
        self, source: str, error_code: str | None = None, error: str | None = None
    ) -> None:
        """Zapisuje jawny status ostatniej ekstrakcji (nie pozwala zgubić błędu OmniRoute)."""
        self.last_extraction_status = {
            "source": source,
            "error_code": error_code,
            "error": error,
            "fallback_used": source.startswith("regex"),
            "timestamp": time.time(),
        }

    async def enqueue_turn(self, user_msg: str, agent_response: str, session_id: str = "default") -> None:
        """Wrzuca interakcję do nieblokującej kolejki w tle."""
        await self.turn_queue.put({
            "user_msg": user_msg,
            "agent_response": agent_response,
            "session_id": session_id,
            "timestamp": time.time(),
        })

    def start(self) -> asyncio.Task:
        """Uruchamia asynchronicznego workera w pętli zdarzeń."""
        if self._worker_task is None or self._worker_task.done():
            self._is_running = True
            self._worker_task = asyncio.create_task(self._worker_loop())
        return self._worker_task

    async def _get_http_client(self) -> httpx.AsyncClient:
        cur_loop = asyncio.get_running_loop()
        bound_loop = self._http_client_loop
        if self._http_client is None or self._http_client.is_closed or bound_loop is not cur_loop:
            self._http_client = httpx.AsyncClient(timeout=httpx.Timeout(self.timeout, connect=5.0))
            self._http_client_loop = cur_loop
        return self._http_client

    async def stop(self) -> None:
        """Bezpiecznie zatrzymuje workera."""
        self._is_running = False
        # V89/T2: CZEKAJ na dokończenie tury w locie (shadow_reconcile -> engine
        # write executor). Cancel w połowie zapisu Kùzu + zamknięcie bazy w
        # daemon.stop() to race prowadzący do segfaultu w silniku grafowym (obserwowany).
        deadline = time.monotonic() + 10.0
        while self._in_flight > 0 and time.monotonic() < deadline:
            await asyncio.sleep(0.05)
        if self._worker_task and not self._worker_task.done():
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                log_event("active", "DEBUG", "Shadow worker stopped gracefully via cancellation.")
            self._worker_task = None
        if self._http_client and not self._http_client.is_closed:
            await self._http_client.aclose()
            self._http_client = None

    async def process_all_pending(self) -> int:
        """Przetwarza wszystkie oczekujące tury w kolejce."""
        processed_count = 0
        while not self.turn_queue.empty():
            turn_data = await self.turn_queue.get()
            try:
                await self._process_single_turn(turn_data)
                processed_count += 1
            finally:
                self.turn_queue.task_done()
        return processed_count

    async def _worker_loop(self) -> None:
        while self._is_running:
            try:
                turn_data = await self.turn_queue.get()
                try:
                    await self._process_single_turn(turn_data)
                finally:
                    self.turn_queue.task_done()
            except asyncio.CancelledError:
                log_event("active", "DEBUG", "Shadow worker loop cancelled cleanly")
                break
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                log_event("active", "ERROR", "Shadow worker loop error: %s", exc)
                await asyncio.sleep(0.5)

    async def _process_single_turn(self, turn_data: dict[str, Any]) -> None:
        user_msg = turn_data.get("user_msg", "")
        agent_resp = turn_data.get("agent_response", "")
        # V327-CLOSEOUT §3: realny sid z kolejki; pusty string NIGDY nie idzie dalej (sid='boot').
        session_id = turn_data.get("session_id") or "default"
        sid_token = set_current_session_id(session_id)

        self._record_extraction("pending")
        self._in_flight += 1
        try:
            committed = await self.orchestrator.shadow_reconcile(
                user_msg=user_msg,
                agent_response=agent_resp,
                session_id=session_id,
            )
        finally:
            self._in_flight -= 1
            reset_current_session_id(sid_token)
        self.completed_turns.append(
            {
                "session_id": session_id,
                "facts_committed": len(committed or []),
                "committed_keys": [rec.triple_key for rec in (committed or [])],
                "extraction": dict(self.last_extraction_status),
            }
        )

    @staticmethod
    def _condense_for_extraction(text: str, max_chars: int = 3500) -> str:
        """V286: Wycinanie bloków kodu/logów i kondensacja head 1500 + tail 2000 dla długich wypowiedzi."""
        s = str(text or "").strip()
        if len(s) <= max_chars:
            return s
        s = re.sub(r"```[\s\S]*?```", " [code] ", s)
        s = re.sub(r"\s{3,}", " ", s).strip()
        if len(s) <= max_chars:
            return s
        return f"{s[:1500].strip()}\n...\n{s[-2000:].strip()}"

    async def _extract_spo(self, user_msg: str, agent_response: str) -> list[dict[str, Any]]:
        """Asynchroniczne wywołanie lokalnego adaptera ONNX Relex lub API OmniRoute."""
        u_cond = self._condense_for_extraction(user_msg)
        a_cond = self._condense_for_extraction(agent_response)
        base_user_content = f"User: {u_cond}\nAgent: {a_cond}"
        relex = self._onnx_relex
        if self._custom_http_client is None and relex is not None and relex.get_status().get("ready"):
            local_facts = await asyncio.to_thread(relex.extract_relations, base_user_content)
            if local_facts:
                self._record_extraction("onnx_relex")
                self.shadow_extractions_ok += 1
                return local_facts
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self.EXTRACTION_SYSTEM_PROMPT},
                {"role": "user", "content": base_user_content},
            ],
            "temperature": 0.0,
            "max_tokens": 4096,
        }

        attempt = 0
        length_retried = False
        max_attempts = max(1, int(self.max_retries))
        while attempt < max_attempts:
            attempt += 1
            try:
                if self._custom_http_client is not None:
                    if inspect.iscoroutinefunction(self._custom_http_client):
                        response_json = await self._custom_http_client(f"{self.api_base}/chat/completions", payload)
                    else:
                        response_json = await asyncio.to_thread(
                            self._custom_http_client, f"{self.api_base}/chat/completions", payload
                        )
                else:
                    client = await self._get_http_client()
                    resp = await client.post(
                        f"{self.api_base}/chat/completions",
                        json=payload,
                        headers={
                            "Content-Type": "application/json",
                            "Authorization": f"Bearer {self.api_key}",
                        },
                    )
                    resp.raise_for_status()
                    response_json = resp.json()

                choice = response_json.get("choices", [{}])[0]
                message = choice.get("message", {})
                content = message.get("content", "")
                reasoning = message.get("reasoning_content") or message.get("reasoning")
                finish_reason = choice.get("finish_reason")
                if finish_reason == "length":
                    log_event(
                        "active",
                        "WARNING",
                        "[ShadowWorker] Model response truncated by length (max_tokens exhausted). reasoning_present=%s content_len=%d",
                        bool(reasoning),
                        len(content or ""),
                    )

                try:
                    facts = self._parse_json_facts(content, strict=True)
                    if facts:
                        self._record_extraction("llm")
                        self.shadow_extractions_ok += 1
                        return facts
                    if finish_reason == "length" and not length_retried:
                        length_retried = True
                        max_attempts = max(max_attempts, attempt + 1)
                        payload["max_tokens"] = min(8192, int(payload.get("max_tokens", 4096)) * 2)
                        payload["messages"] = [
                            {"role": "system", "content": self.EXTRACTION_SYSTEM_PROMPT},
                            {
                                "role": "user",
                                "content": base_user_content + "\nWAŻNE: Zwróć MAKSYMALNIE 5 najważniejszych faktów w zwięzłym JSON (bez wyjaśnień).",
                            },
                        ]
                        continue
                    fallback_facts = self.orchestrator._fallback_extract_facts(user_msg, agent_response)
                    self._record_extraction("regex_fallback" if fallback_facts else "llm_empty_response")
                    if fallback_facts:
                        self.shadow_extractions_ok += 1
                    else:
                        self.shadow_extractions_failed += 1
                    return fallback_facts
                except EAVValidationError as eav_err:
                    if finish_reason == "length" and not length_retried:
                        length_retried = True
                        max_attempts = max(max_attempts, attempt + 1)
                        payload["max_tokens"] = min(8192, int(payload.get("max_tokens", 4096)) * 2)
                        payload["messages"] = [
                            {"role": "system", "content": self.EXTRACTION_SYSTEM_PROMPT},
                            {
                                "role": "user",
                                "content": base_user_content + "\nWAŻNE: Zwróć MAKSYMALNIE 5 najważniejszych faktów w zwięzłym JSON (bez wyjaśnień).",
                            },
                        ]
                        continue
                    log_event('active', 'WARNING', '[ShadowWorker] Strict EAV validation rejected model output: %s', eav_err)
                    self._record_extraction("llm_rejected", "STRICT_EAV_VALIDATION_ERROR", str(eav_err))
                    self.shadow_extractions_failed += 1
                    return self.orchestrator._fallback_extract_facts(user_msg, agent_response)

            except (httpx.HTTPError, sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                err_desc = repr(exc) if str(exc) else f"{type(exc).__name__}()"
                is_fast_fail = isinstance(exc, httpx.HTTPStatusError)
                log_event(
                    "active.shadow_worker",
                    "WARNING",
                    "[ShadowWorker] OmniRoute extraction error (attempt=%d/%d, fast_fail=%s): %s",
                    attempt,
                    max_attempts,
                    is_fast_fail,
                    err_desc,
                )
                if is_fast_fail or attempt >= max_attempts:
                    self.shadow_extractions_failed += 1
                    if isinstance(exc, httpx.TimeoutException):
                        self._record_extraction("omniroute_timeout", "OMNIROUTE_UNAVAILABLE", err_desc)
                        return []
                    # Circuit-breaker: dla pozostałych błędów bezpieczny fallback regułowy (bez śmieciowych kluczy nie_*/weryfikacja_*).
                    self._record_extraction("regex_fallback", "OMNIROUTE_UNAVAILABLE", err_desc)
                    return self.orchestrator._fallback_extract_facts(user_msg, agent_response)
                # V327-CLOSEOUT §3: retry po ReadTimeout MUSI iść na świeżym kliencie httpx.
                if isinstance(exc, httpx.TransportError):
                    self._reset_http_client()
                await asyncio.sleep(0.05 * (2 ** (attempt - 1)))

        self.shadow_extractions_failed += 1
        self._record_extraction("omniroute_timeout_or_error", "OMNIROUTE_UNAVAILABLE")
        return []

    def _is_valid_fact_item(self, item: Any, strict: bool = False) -> bool:
        if not (hasattr(item, "get") and "subject" in item and "predicate" in item and "object" in item):
            return False
        subj = str(item.get("subject", "")).strip()
        pred = str(item.get("predicate", "")).strip()
        obj = str(item.get("object", "")).strip()
        if not subj or not pred or not obj:
            return False
        combined = f"{subj} {pred} {obj}"
        if any(marker in combined for marker in ("[TOOL_CALL]", "===CHUNK===", "## ATLAS Memory Context")):
            return False
        # V156.1 PILAR II: Tryb Ścisły (Strict Autogen / Shadow Worker)
        if strict:
            try:
                subj_norm = normalize_eav_key(subj)
            except EAVValidationError:
                subj_norm = subj
            item["subject"] = subj_norm
            if not STRICT_EAV_REGEX.match(subj_norm):
                log_event('active', 'DEBUG', "[ShadowWorker] Dropped invalid strict EAV subject: '%s'", subj)
                raise EAVValidationError(f"Invalid strict EAV key format: '{subj}'")
            segments = [s for s in subj_norm.split(":") if s]
            for seg in segments:
                if seg in _STRICT_FORBIDDEN_META_SEGMENTS:
                    log_event('active', 'DEBUG', "[ShadowWorker] Dropped forbidden meta/verb segment in strict EAV subject: '%s' in '%s'", seg, subj)
                    raise EAVValidationError(f"Non-nominal or verb form in strict EAV subject: '{seg}'")
                if seg in _NAMESPACE_SCHEMA_TOKENS or seg in _PROTECTED_ENGLISH_ROOTS:
                    continue
                if not is_valid_graph_entity(seg):
                    log_event('active', 'DEBUG', "[ShadowWorker] Dropped non-nominal/verb segment in strict EAV subject: '%s' in '%s'", seg, subj)
                    raise EAVValidationError(f"Non-nominal or verb form in strict EAV subject: '{seg}'")
        return True

    def _filter_valid_fact_list(self, parsed: list[Any], strict: bool) -> list[dict[str, Any]]:
        valid_items: list[dict[str, Any]] = []
        last_eav_err: EAVValidationError | None = None
        for item in parsed:
            try:
                if self._is_valid_fact_item(item, strict=strict):
                    valid_items.append(item)
            except EAVValidationError as eav_err:
                last_eav_err = eav_err
        if valid_items:
            return valid_items
        if last_eav_err is not None:
            raise last_eav_err
        return []

    def _parse_json_facts(self, content: str, strict: bool = False) -> list[dict[str, Any]]:
        """Czyści i parsuje odpowiedź modelu do listy trójek (obsługuje tablice [...] oraz pojedyncze obiekty {...})."""
        content_clean = content.strip()
        # Wyciągnięcie bloku ```json ... ``` lub ``` ... ```
        block_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", content_clean)
        candidate_str = block_match.group(1).strip() if block_match else content_clean

        # 1. Próba znalezienia tablicy [...]
        array_match = re.search(r"(\[[\s\S]*?\])", candidate_str)
        if array_match:
            try:
                parsed = native_json.loads(array_match.group(1))
                if isinstance(parsed, list):
                    valid_items = self._filter_valid_fact_list(parsed, strict=strict)
                    if valid_items:
                        return valid_items
            except EAVValidationError:
                raise
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                # V159 [REPORTED SWALLOW][hot-path] array JSON probe failed ->
                # object-probe below is the next explicit parser shape.
                log_event("active.shadow_worker", "DEBUG",
                          "[SWALLOW:array-fact-probe-failed] %r", exc,
                          fields={"subsystem": "active.shadow_worker",
                                  "error_type": type(exc).__name__, "error_repr": repr(exc)[:200],
                                  "swallow_decision": "hot_path_object_fallback"})

        # 2. Próba znalezienia pojedynczego obiektu {...}
        obj_match = re.search(r"(\{[\s\S]*?\})", candidate_str)
        if obj_match:
            try:
                parsed = native_json.loads(obj_match.group(1))
                if self._is_valid_fact_item(parsed, strict=strict):
                    return [parsed]
            except EAVValidationError:
                raise
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                # V159 [REPORTED SWALLOW][hot-path] single-object JSON probe failed ->
                # direct fallback parser below is the final explicit shape.
                log_event("active.shadow_worker", "DEBUG",
                          "[SWALLOW:object-fact-probe-failed] %r", exc,
                          fields={"subsystem": "active.shadow_worker",
                                  "error_type": type(exc).__name__, "error_repr": repr(exc)[:200],
                                  "swallow_decision": "hot_path_direct_fallback"})

        # 3. Bezpośredni fallback
        try:
            parsed = native_json.loads(candidate_str)
            if self._is_valid_fact_item(parsed, strict=strict):
                return [parsed]
            elif isinstance(parsed, list):
                return self._filter_valid_fact_list(parsed, strict=strict)
        except EAVValidationError:
            raise
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            log_event('active', 'DEBUG', 'Failed to parse JSON facts from model response: %s', exc)
        return []


bind_active_sensing_getter(get_active_sensing_engine)
