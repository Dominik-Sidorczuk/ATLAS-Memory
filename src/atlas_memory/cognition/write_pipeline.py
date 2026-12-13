"""Ring 3 (cognition): Epistemic Write Envelope & Memory Orchestrator."""
from __future__ import annotations

import asyncio
import concurrent.futures
import inspect
import math
import re
import sqlite3
import time
from collections.abc import Callable, Mapping
from datetime import datetime
from typing import Any

import httpx
import numpy as np

from atlas_memory.cognition.active_sensing import get_active_sensing_engine
from atlas_memory.cognition.arbiter import ConflictArbiter
from atlas_memory.cognition.nlp import (
    extract_nl_constraints,
    is_discourse_garbage_subject,
    is_forbidden_verb_or_shell_predicate,
    is_valid_graph_entity,
)
from atlas_memory.math.dynamics import get_onnx_dense_encoder
from atlas_memory.math.manifolds import geodesic_angles, project_vector_orthonormal, spherical_normalize
from atlas_memory.math.optimization import SalienceDecayEngine
from atlas_memory.spec import text as native_json
from atlas_memory.spec.bus import is_record_active
from atlas_memory.spec.constants import (
    CANONICAL_CONSTANTS,
    REGIME_COLD_IDLE,
    REGIME_MIN_DWELL_SECONDS,
)
from atlas_memory.spec.models import (
    SHADOW_PROMOTION_ACTIONS,
    ActionPlan,
    ArbitrationResult,
    EAVValidationError,
    EpistemicSource,
    EpistemicTelemetrySnapshot,
    MemoryRecord,
    SpeechAct,
    classify_speech_act,
    contradiction_falsifier,
    normalize_eav_key,
)
from atlas_memory.spec.paths import get_config
from atlas_memory.spec.protocols import (
    DualNodeGraphStoreProtocol,
    bind_write_hooks,
    get_telemetry_sink,
)
from atlas_memory.spec.protocols import (
    emit_log_event as log_event,
)
from atlas_memory.spec.text import EntityCanonicalizer, compute_blake3_digest
from atlas_memory.substrate.hot_buffer import PrefixCacheGuard

try:
    import simsimd as _simsimd
    HAS_SIMSIMD = True
except ImportError:
    _simsimd = None
    HAS_SIMSIMD = False


TAU_COOL = 60.0
F_RAW_MAX = 1.0
F_CLAMP_MAX = 1.5  # kontrakt V219 (EWMA w [0,1.5]); suma raw klamrowana do F_RAW_MAX
_WriteMetaVal = str | int | float | bool | list[str] | dict[str, str | int | float | bool | list[str] | None] | np.ndarray | None
_WriteMetaDict = dict[str, _WriteMetaVal]
_ExistingKVItem = Any


def idle_decay(dt_idle: float, tau: float = TAU_COOL) -> float:
    """exp(-dtau/t) ∈ (0,1]; ujemne dt klipowane do zera (decay, nigdy boost)."""
    if tau <= 0.0:
        raise ValueError("idle_decay: tau must be > 0 (fail-fast V324)")
    return math.exp(-max(0.0, float(dt_idle)) / tau)


def ttt_loss_surprise(last_loss: float, input_dim: int) -> float:
    """Błąd rekonstrukcji TTT -> bezwymiarowe zaskoczenie [0, 1].

    MSE bez skali (7-22 dla d=32) pompuje sumę F na sufit clamp; odniesienie
    = E[||x||^2] = d (jednostkowe elementy wektora obserwacji), więc
    surprise = min(1, MSE / d) mierzy względny błąd względem energii wejścia.
    """
    d = max(1, int(input_dim))
    return min(1.0, max(0.0, float(last_loss)) / float(d))




def compare_surprise(delta_last: float, t_last_activity: float, prev_seen: float,
                     div_now: float, t_now: float | None = None) -> tuple[float, float, float]:
    """Nowy stan (delta_last, t_last_activity, last_div_seen) po odczycie JEPa.

    ZMIANA wartości sygnału = realny akt zmysłów (sense/ingest) -> zegar odświeżony;
    identyczny odczyt = obserwator (telemetry/get_stats) -> zegar nietknięty.
    """
    t_now = time.time() if t_now is None else t_now
    if abs(float(div_now) - float(prev_seen)) > CANONICAL_CONSTANTS.numerical_eps:
        return float(div_now), float(t_now), float(div_now)
    return float(delta_last), float(t_last_activity), float(div_now)




def normalize_write_input(
    key: Any,
    value: Any,
    confidence: float,
    metadata: Mapping[str, _WriteMetaVal] | None,
    replay_at: Any | None,
) -> tuple[str, Any, float, _WriteMetaDict, Any | None]:
    """Normalizes either a record dict or `(key, value, confidence, metadata)` into a flat tuple."""
    if hasattr(key, "get"):
        record = dict(key)
        key_str = str(record.get("source_key") or record.get("key") or record.get("subject") or "").strip()
        val_out = record.get("text") if "text" in record else record.get("value", value)
        conf_out = float(record.get("confidence", confidence))
        meta_out = dict(record.get("metadata") or metadata or {})
        if "entities" in record:
            meta_out["entities"] = list(record["entities"])
        if "synonyms" in record:
            meta_out["synonyms"] = list(record["synonyms"])
        eff_replay_at = replay_at if replay_at is not None else record.get("replay_at")
    else:
        key_str = str(key or "").strip()
        val_out = value
        conf_out = confidence
        meta_out = dict(metadata or {})
        eff_replay_at = replay_at

    if not key_str:
        raise ValueError("Key is required for write operation.")
    if eff_replay_at is not None:
        meta_out["ingest_at"] = (
            eff_replay_at.isoformat() if isinstance(eff_replay_at, datetime) else str(eff_replay_at)
        )
    return key_str, val_out, conf_out, meta_out, eff_replay_at

_REPRO_INPUT_CACHE: dict[tuple[str, int, int], np.ndarray] = {}


def _resolve_stiefel_input(
    key: str,
    in_dim: int,
    vector: Any = None,
    vector_store: Any = None,
) -> np.ndarray:
    """Projects real semantic vector or encoded key onto the unit hypersphere S^{in_dim-1}."""
    eps = CANONICAL_CONSTANTS.numerical_eps
    if vector is not None:
        arr = project_vector_orthonormal(np.asarray(vector, dtype=np.float64).reshape(-1), target_dim=in_dim)
        nrm = float(np.linalg.norm(arr))
        return (arr / nrm) if nrm > eps else arr
    if vector_store is not None and hasattr(vector_store, "get_vector_sync"):
        stored = vector_store.get_vector_sync(str(key))
        if stored is not None:
            arr = project_vector_orthonormal(np.asarray(stored, dtype=np.float64).reshape(-1), target_dim=in_dim)
            nrm = float(np.linalg.norm(arr))
            return (arr / nrm) if nrm > eps else arr
    enc = getattr(vector_store, "encoder", None) if vector_store is not None else None
    if enc is None:
        enc = get_onnx_dense_encoder()
    cache_k = (str(key), id(enc), in_dim)
    cached = _REPRO_INPUT_CACHE.get(cache_k)
    if cached is not None:
        return cached.copy()
    if enc is not None and hasattr(enc, "encode"):
        raw = np.asarray(enc.encode(str(key)), dtype=np.float64).reshape(-1)
        x_in = project_vector_orthonormal(raw, target_dim=in_dim)
    else:
        digest = compute_blake3_digest(str(key))
        raw_fb = np.random.default_rng(int(digest[:8], 16)).standard_normal(512)
        x_in = project_vector_orthonormal(raw_fb, target_dim=in_dim)
    nrm = float(np.linalg.norm(x_in))
    if nrm > eps:
        x_in = (x_in / nrm).astype(np.float64)
    else:
        x_in = np.zeros(in_dim, dtype=np.float64)
        x_in[0] = 1.0
    if len(_REPRO_INPUT_CACHE) >= 1024:
        for old_k in list(_REPRO_INPUT_CACHE.keys())[:256]:
            _REPRO_INPUT_CACHE.pop(old_k, None)
    _REPRO_INPUT_CACHE[cache_k] = x_in
    return x_in.copy()


def compute_batched_repro_p_hat(
    ttt_layer: Any,
    key: str,
    vector: Any = None,
    vector_store: Any = None,
) -> float:
    """Computes L0-TTT tangent-bundle perturbation reproducibility `repro_p_hat` on a real Stiefel vector."""
    if ttt_layer is None or not hasattr(ttt_layer, "forward"):
        return 0.0
    eps = CANONICAL_CONSTANTS.numerical_eps
    try:
        in_dim = int(getattr(ttt_layer, "input_dim", 64))
        x_in = _resolve_stiefel_input(key=key, in_dim=in_dim, vector=vector, vector_store=vector_store)
        seed_u32 = int(compute_blake3_digest(str(key))[:8], 16)
        rng = np.random.default_rng(seed_u32)
        tangents = rng.standard_normal((3, in_dim))
        tangents = tangents - np.outer(tangents @ x_in, x_in)
        t_norms = np.linalg.norm(tangents, axis=1, keepdims=True)
        tangents = tangents / np.maximum(t_norms, eps)
        perturbed = x_in[np.newaxis, :] + 0.01 * tangents
        p_norms = np.linalg.norm(perturbed, axis=1, keepdims=True)
        x_batch = np.empty((4, in_dim), dtype=np.float64)
        x_batch[0] = x_in
        x_batch[1:] = perturbed / np.maximum(p_norms, eps)

        z_batch = np.asarray(ttt_layer.forward(x_batch), dtype=np.float64)
        if z_batch.ndim == 2 and z_batch.shape[0] == 4:
            z0 = z_batch[0]
            zk = z_batch[1:]
            norm_z0 = float(np.linalg.norm(z0)) + eps
            norms_zk = np.linalg.norm(zk, axis=1) + eps
            u_z0 = z0 / norm_z0
            u_zk = zk / norms_zk[:, None]
            # V324 (P1-8): kat geodezyjny na S^(d-1), theta = 2*atan2(||u-v||, ||u+v||).
            # Stabilny przy u≈v (cos=1+1e-7 — bez NaN) i rozroznia antypodalny od prostopadlego
            # (wczesniej clip(cos,0,1) zlewal anti i orth do tej samej 0.0).
            theta = geodesic_angles(u_zk, np.broadcast_to(u_z0, u_zk.shape))
            p_vals = 1.0 - theta / np.pi
            return float(np.mean(p_vals))

        # Fallback for mock/custom forward returning 1D
        z0 = np.asarray(ttt_layer.forward(x_in), dtype=np.float64).flatten()
        norm_z0 = float(np.linalg.norm(z0)) + eps
        sims = []
        for k_idx in range(3):
            zk = np.asarray(ttt_layer.forward(x_batch[k_idx + 1]), dtype=np.float64).flatten()
            norm_zk = float(np.linalg.norm(zk)) + eps
            u0 = z0 / norm_z0
            uk = zk / norm_zk
            theta = 2.0 * math.atan2(math.hypot(*(uk - u0)), math.hypot(*(uk + u0)))
            sims.append(1.0 - theta / math.pi)
        return float(np.mean(sims)) if sims else 0.0
    except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as _p_hat_exc:
        log_event("cognitive.write_path", "DEBUG", "p_hat calculation note: %s", _p_hat_exc)
        return 0.0

def smooth_free_energy(prev: float, raw: float, alpha: float = CANONICAL_CONSTANTS.epistemic_gain_trigger) -> float:
    """V219 (W2): wygładzenie wolnej energii EWMA(α): F_t = α·raw + (1-α)·F_{t-1}; clamp [0.0, 1.5] (kontrakt V219)."""
    alpha = min(max(float(alpha), 0.0), 1.0)
    return max(0.0, min(1.5, float(alpha * float(raw) + (1.0 - alpha) * float(prev))))

def normalize_cpof(count: Any) -> float:
    """Soft scale-free logarithmic transform -> 1 - exp(-0.25 * ln(1 + count)) in [0, 1)."""
    try:
        val = float(count)
    except (TypeError, ValueError) as exc:
        log_event("cognitive.epistemic_envelope", "WARNING", "normalize_cpof invalid input %r: %s", count, exc)
        return 0.0
    if not math.isfinite(val):
        raise ValueError(f"normalize_cpof: count must be finite, got {count!r}")
    return float(1.0 - math.exp(-CANONICAL_CONSTANTS.quarter_weight * math.log1p(val))) if val > 0.0 else 0.0


def select_regime_with_hysteresis(
    free_energy: float,
    prev_regime: str | None = None,
    state_holder: Any | None = None,
    min_dwell_steps: int = 2,
    min_dwell_s: float = REGIME_MIN_DWELL_SECONDS,
    *,
    evidence_support: int | None = None,
    strict_time_dwell: bool = False,
    low_threshold: float | None = None,
    high_threshold: float | None = None,
) -> str:
    """V291/V353: Epistemic regime selector with data-driven GMM thresholds, COLD_IDLE guard, deadband, and dwell guard."""
    f_val = float(free_energy)
    if prev_regime is None and state_holder is not None:
        prev_regime = getattr(state_holder, "_epistemic_regime", None)

    learned_bounds = getattr(state_holder, "_regime_thresholds", None) if state_holder is not None else None
    if low_threshold is None or high_threshold is None:
        if isinstance(learned_bounds, (tuple, list)) and len(learned_bounds) == 2:
            eff_low = float(learned_bounds[0]) if low_threshold is None else float(low_threshold)
            eff_high = float(learned_bounds[1]) if high_threshold is None else float(high_threshold)
        else:
            eff_low = 0.20 if low_threshold is None else float(low_threshold)
            eff_high = 0.65 if high_threshold is None else float(high_threshold)
    else:
        eff_low = float(low_threshold)
        eff_high = float(high_threshold)
    eff_low = min(0.55, max(0.10, eff_low))
    eff_high = min(0.85, max(eff_low + 0.15, eff_high))
    hyst = max(0.03, 0.08 * (eff_high - eff_low))
    low_enter = min(eff_high - 0.05, eff_low + 0.5 * hyst)
    low_exit = max(0.05, eff_low - 0.5 * hyst)
    high_enter = min(0.92, eff_high + hyst)
    high_exit = max(eff_low + 0.05, eff_high - hyst)

    is_cold_idle = evidence_support is not None and int(evidence_support) <= 0 and f_val < CANONICAL_CONSTANTS.quarter_weight
    if is_cold_idle:
        target = REGIME_COLD_IDLE
    elif prev_regime == "CRITICAL_PLASTICITY":
        if f_val > high_exit:
            target = "CRITICAL_PLASTICITY"
        elif f_val > low_exit:
            target = "EXPLORING"
        else:
            target = "CRYSTALLIZED"
    elif prev_regime == "EXPLORING":
        if f_val >= high_enter:
            target = "CRITICAL_PLASTICITY"
        elif f_val > low_exit:
            target = "EXPLORING"
        else:
            target = "CRYSTALLIZED"
    elif prev_regime == "CRYSTALLIZED":
        if f_val >= high_enter:
            target = "CRITICAL_PLASTICITY"
        elif f_val >= low_enter:
            target = "EXPLORING"
        else:
            target = "CRYSTALLIZED"
    else:
        target = (
            "CRYSTALLIZED"
            if f_val < CANONICAL_CONSTANTS.quarter_weight and eff_low <= 0.20
            else ("CRYSTALLIZED" if f_val < eff_low else ("EXPLORING" if f_val < high_enter else "CRITICAL_PLASTICITY"))
        )

    if state_holder is None:
        return target

    sensing = getattr(state_holder, "active_sensing", None) or get_active_sensing_engine()
    if sensing is not None and hasattr(sensing, "drift_monitor"):
        drift_res = sensing.drift_monitor.update(
            free_energy_f=f_val,
            jepa_divergence=float(getattr(state_holder, "_last_jepa_divergence", 0.0) or 0.0),
        )
        if drift_res and drift_res.get("drift_detected"):
            state_holder.sleep_recommended = True
            ttt_mod = getattr(state_holder, "ttt", None)
            if ttt_mod is not None and hasattr(ttt_mod, "activate_lr_boost"):
                ttt_mod.activate_lr_boost()

    now_m = time.monotonic()
    dwell = int(getattr(state_holder, "_epistemic_regime_dwell", 0) or 0)
    switch_ts = float(getattr(state_holder, "_epistemic_regime_switch_ts", 0.0) or 0.0)
    high_streak = (int(getattr(state_holder, "_epistemic_high_streak", 0) or 0) + 1) if f_val >= 0.72 else 0
    state_holder._epistemic_high_streak = high_streak
    if prev_regime is None or switch_ts <= 0.0:
        state_holder._epistemic_regime = target
        state_holder._epistemic_regime_dwell = 1
        state_holder._epistemic_regime_switch_ts = now_m
        return target
    if target != prev_regime:
        waking_from_cold = (
            prev_regime == REGIME_COLD_IDLE
            and target != REGIME_COLD_IDLE
            and evidence_support is not None
            and int(evidence_support) > 0
        )
        emergency_plasticity = (
            target == "CRITICAL_PLASTICITY"
            and prev_regime != "CRITICAL_PLASTICITY"
            and f_val >= 0.72
            and (high_streak >= min_dwell_steps if strict_time_dwell else dwell >= min_dwell_steps)
        )
        if not waking_from_cold and not emergency_plasticity:
            if strict_time_dwell:
                if (now_m - switch_ts) < min_dwell_s or dwell < min_dwell_steps:
                    state_holder._epistemic_regime_dwell = dwell + 1
                    return prev_regime
            elif dwell < min_dwell_steps and (now_m - switch_ts) < min_dwell_s:
                state_holder._epistemic_regime_dwell = dwell + 1
                return prev_regime
        state_holder._epistemic_regime = target
        state_holder._epistemic_regime_dwell = 1
        state_holder._epistemic_regime_switch_ts = now_m
        return target
    state_holder._epistemic_regime_dwell = dwell + 1
    return target

def _compute_envelope_snapshot(
    write_path: Any,
    key: str,
    confidence: float,
    metadata: dict[str, Any],
) -> EpistemicTelemetrySnapshot:
    is_boot = bool(metadata.get("is_boot_ingest"))
    engine = getattr(write_path, "engine", None)
    if engine is not None and hasattr(engine, "get_epistemic_telemetry_snapshot"):
        if not is_boot and hasattr(engine, "compute_free_energy"):
            engine.compute_free_energy()
        return engine.get_epistemic_telemetry_snapshot()
    return EpistemicTelemetrySnapshot(telemetry_provenance="uninitialized")

def _assign_falsifier_and_reach(
    metadata: dict[str, Any], key: str, confidence: float, session_id: str | None
) -> None:
    if metadata.get("subject"):
        subject_str = str(metadata["subject"])
    elif key.startswith(("module:", "hermes:")) and key.count(":") >= 2:
        subject_str = key
    else:
        subject_str = key.split(":", 1)[0] if ":" in key else key
    predicate_str = str(metadata.get("predicate") or (key.split(":", 1)[1] if ":" in key else "state_value"))
    if not metadata.get("falsifier"):
        metadata["falsifier"] = contradiction_falsifier(subject_str, predicate_str, confidence)

    if not metadata.get("reach"):
        eff_sess = str(session_id or metadata.get("session_id") or "").strip()
        is_neutral_sess = eff_sess.lower() in ("", "default", "hermes_default", "global", "hermes_persistent")
        if str(key).startswith("hermes:"):
            metadata["reach"] = "agent_internal"
        else:
            is_global_key = str(key).startswith(
                ("rule:", "concept:", "axiom:", "sop:", "domain:", "module:")
            ) or bool(metadata.get("durable"))
            if eff_sess and not is_neutral_sess and not is_global_key:
                metadata["reach"] = f"session:{eff_sess}"
            else:
                metadata["reach"] = "global_domain"

def populate_epistemic_envelope(
    write_path: Any,
    key: str,
    confidence: float,
    metadata: _WriteMetaDict,
    source_type: str,
    session_id: str | None = None,
) -> None:
    """Populates `derivation_envelope`, `falsifier`, and `reach` in metadata."""
    now_ts = time.time()
    ttt_layer = getattr(write_path, "ttt_layer", None)
    snap = _compute_envelope_snapshot(write_path, key, confidence, metadata)
    repro_p_hat = compute_batched_repro_p_hat(
        ttt_layer,
        key,
        vector=metadata.get("vector"),
        vector_store=getattr(write_path, "vector_store", None),
    )

    raw_premises = metadata.get("premises") or metadata.get("derived_from")
    premises: list[str] = []
    if isinstance(raw_premises, list):
        premises = [str(p) for p in raw_premises if p]
    elif isinstance(raw_premises, str) and raw_premises.strip():
        premises = [raw_premises.strip()]
    metadata["premises"] = premises

    metadata["derivation_envelope"] = {
        "ttt_step": snap.ttt_step,
        "ttt_step_energy": snap.ttt_step_energy,
        "ttt_lifetime_energy": snap.ttt_lifetime_energy,
        "jepa_energy": snap.jepa_energy, "jepa_divergence": snap.jepa_divergence,
        "f_hier_nats": snap.f_hier_nats,
        "vicreg_loss": snap.vicreg_loss,
        "repro_p_hat": round(repro_p_hat, 4),
        "ttt_step_hash": snap.ttt_step_hash, "effective_rank": snap.effective_rank,
        "cpof_count": snap.cpof_cycle_count, "cpof_cycle_count": snap.cpof_cycle_count,
        "cpof_total_cumulative": snap.cpof_total_cumulative, "cpof_severity": snap.cpof_severity,
        "source": str(source_type or metadata.get("source_type") or "user_explicit"), "ts": now_ts,
        "telemetry_provenance": snap.telemetry_provenance, "free_energy_F": snap.free_energy_F,
        "epistemic_regime": snap.epistemic_regime, "premises": premises,
    }

    is_proc = bool(metadata.get("is_procedural_write") or str(key).startswith("sop:procedure:"))
    is_boot = bool(metadata.get("is_boot_ingest"))
    is_uninit = snap.ttt_step == 0 and snap.jepa_energy == 0.0 and snap.telemetry_provenance == "uninitialized"
    if not is_proc and not is_boot and not is_uninit:
        get_telemetry_sink().log_cognitive_pulse(
            "cognitive.epistemic_envelope",
            {
                "ttt_step": float(snap.ttt_step),
                "ttt_step_energy": float(snap.ttt_step_energy),
                "ttt_lifetime_energy": float(snap.ttt_lifetime_energy),
                "jepa_energy": float(snap.jepa_energy), "jepa_divergence": float(snap.jepa_divergence),
                "f_hier_nats": float(snap.f_hier_nats),
                "vicreg_loss": float(snap.vicreg_loss),
                "effective_rank": float(snap.effective_rank), "cpof_count": float(snap.cpof_cycle_count),
                "cpof_total_cumulative": float(snap.cpof_total_cumulative),
                "cpof_cycle_count": float(snap.cpof_cycle_count),
                "cpof_severity": float(snap.cpof_severity), "free_energy_F": float(snap.free_energy_F),
                "epistemic_regime": str(snap.epistemic_regime),
            },
        )

    _assign_falsifier_and_reach(metadata, key, confidence, session_id)

def validate_and_normalize_eav(
    write_path: Any,
    key: Any,
    value: Any,
    confidence: float,
    metadata: Mapping[str, _WriteMetaVal] | None,
    source_type: str | None,
    replay_at: Any | None,
    replay: bool,
    grounding_fn: Any,
) -> dict[str, str | float | bool | _WriteMetaDict | Any | None]:
    """Stage 1: Validates and normalizes input key, speech act, and lexical grounding."""
    key_str, val_out, conf_val, meta, replay_at = normalize_write_input(
        key, value, confidence, metadata, replay_at
    )
    if ":" in key_str:
        try:
            key_str = normalize_eav_key(key_str)
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as eav_exc:
            log_event("cognitive", "DEBUG", "[WritePath] EAV normalization note for key '%s': %s", key_str, eav_exc)

    speech_act = classify_speech_act(
        key_str,
        meta.get("predicate"),
        val_out,
    )
    st_val = source_type or meta.get("source_type", "user_explicit")
    is_epistemic_trace = (speech_act == SpeechAct.CONVERSATIONAL_TURN) or (
        st_val in (EpistemicSource.SHADOW_INFERENCE.value, "shadow_inference")
        and not is_valid_graph_entity(key_str)
    )
    meta["is_epistemic_trace"] = is_epistemic_trace

    if speech_act is SpeechAct.CONVERSATIONAL_TURN and not (
        is_epistemic_trace and st_val in (EpistemicSource.SHADOW_INFERENCE.value, "shadow_inference")
    ):
        get_telemetry_sink().log_remember(
            key=key_str,
            confidence=conf_val,
            subject=meta.get("subject") or key_str,
            predicate=meta.get("predicate") or "conversational_turn",
            object_=meta.get("object") or val_out,
            source=st_val,
            blocked_reason="conversational_turn_barrier",
        )
        return {
            "status": "rejected", "key": key_str,
            "persisted": False, "action": "reject_conversational_turn",
            "warning": "speech_act_gate", "reason": "conversational_turn_barrier",
            "edges_added": 0, "cpof_count": 0, "cpof_cycle_count": 0,
            "cpof_severity": 0.0,
        }

    if "speech_act" not in meta:
        meta["speech_act"] = speech_act.value

    _ouroboros_markers = (
        "[tool_call]", "tool_call(", '"calls":', "<tool_call>", "[tool_result]",
        "<untrusted_tool_result",
        "===chunk", "--- attached context ---", "to read the omitted middle:",
        "## atlas memory context", "↩ klucz=", "mnemosyne:wm:", "atlas_remember(",
    )
    _val_low = str(val_out or "").lower()
    if any(m in _val_low for m in _ouroboros_markers):
        get_telemetry_sink().log_remember(
            key=key_str,
            confidence=conf_val,
            subject=meta.get("subject") or key_str,
            predicate=meta.get("predicate") or "state_value",
            object_=meta.get("object") or val_out,
            source=st_val,
            blocked_reason="ouroboros_or_tool_noise_blocked",
        )
        return {
            "status": "rejected", "key": key_str,
            "persisted": False, "action": "reject_ouroboros_noise",
            "warning": "ouroboros_guard", "reason": "ouroboros_or_tool_noise_blocked",
            "edges_added": 0, "cpof_count": 0, "cpof_cycle_count": 0,
            "cpof_severity": 0.0,
        }

    _val_strip = str(val_out or "").strip().lower()
    if (
        key_str.lower().endswith(":operacja")
        or _val_strip in ("listowanie_katalogu", "uruchomienie_komendy", "wykonanie_komendy")
        or is_forbidden_verb_or_shell_predicate(key_str)
    ):
        get_telemetry_sink().log_remember(
            key=key_str,
            confidence=conf_val,
            subject=meta.get("subject") or key_str,
            predicate=meta.get("predicate") or "state_value",
            object_=meta.get("object") or val_out,
            source=st_val,
            blocked_reason="shell_trace_rejected",
        )
        return {
            "status": "rejected", "key": key_str,
            "persisted": False, "action": "reject_shell_trace",
            "warning": "shell_trace_guard", "reason": "shell_trace_rejected",
            "edges_added": 0, "cpof_count": 0, "cpof_cycle_count": 0,
            "cpof_severity": 0.0,
        }

    is_grounded, ground_reason = grounding_fn(key_str, val_out, meta)
    if not is_grounded:
        log_event(
            "cognitive",
            "WARNING",
            "[WritePath Epistemic Guard] BLOCKED ungrounded lexical token/typo key='%s' (val='%s'): %s",
            key_str,
            str(val_out)[:30],
            ground_reason,
        )
        get_telemetry_sink().log_remember(
            key=key_str,
            confidence=conf_val,
            subject=meta.get("subject") or key_str,
            predicate=meta.get("predicate") or "state_value",
            object_=meta.get("object") or val_out,
            source=st_val,
            blocked_reason=ground_reason,
        )
        return {
            "status": "rejected", "key": key_str,
            "persisted": False, "action": "reject_ungrounded",
            "warning": "lexical_grounding_failed", "reason": ground_reason,
            "edges_added": 0, "cpof_count": 0, "cpof_cycle_count": 0,
            "cpof_severity": 0.0,
        }

    get_telemetry_sink().log_cortex_perceive(entity=str(key_str), context=val_out, modality="symbolic", source_type=str(st_val))

    graph_store = getattr(write_path, "graph_store", None)
    if (replay or replay_at is not None) and isinstance(graph_store, DualNodeGraphStoreProtocol):
        if graph_store.has_passage(key_str):
            write_path.audit_log.append(
                {
                    "key": key_str, "action": "replay_no_op",
                    "reason": "replay_no_op", "ingest_at": meta.get("ingest_at"),
                }
            )
            populate_epistemic_envelope(write_path, key_str, conf_val, meta, str(st_val))
            return {
                "status": "ok", "action": "replay_no_op",
                "key": key_str, "persisted": True,
                "warning": "replay_no_op", "edges_added": 0,
                "cpof_count": 0, "cpof_cycle_count": 0, "cpof_severity": 0.0,
            }
    return {
        "key": key_str, "value": val_out,
        "confidence": conf_val, "metadata": meta,
        "source_type": st_val,
    }

def _is_zombie_record(existing: Any, e_meta: dict[str, Any]) -> bool:
    return bool(
        not is_record_active(existing, allow_reverification=True)
        or not is_record_active({"metadata": e_meta}, allow_reverification=True)
        or existing.get("reason") == "discourse_garbage_tombstone"
        or e_meta.get("reason") == "discourse_garbage_tombstone"
        or e_meta.get("supersession_reason") == "discourse_garbage_tombstone"
        or e_meta.get("vector_tombstone_pending")
    )

def _check_zombie_resurrection(
    existing: Any,
    key: str,
    value: Any,
    confidence: float,
    metadata: dict[str, Any],
    source_type: str,
) -> dict[str, Any] | None:
    e_meta = existing.get("metadata", {}) if hasattr(existing, "get") else getattr(existing, "metadata", {})
    if isinstance(e_meta, str):
        try:
            e_meta = native_json.loads(e_meta)
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            log_event("cognitive.epistemic_envelope", "DEBUG", "e_meta JSON parse fallback: %s", exc)
            e_meta = {}
    e_meta = dict(e_meta or {})

    if not _is_zombie_record(existing, e_meta):
        return None

    norm_st = str(source_type or metadata.get("source_type") or "user_explicit").lower()
    if norm_st in (
        EpistemicSource.SHADOW_INFERENCE.value,
        EpistemicSource.AGENT_INFERENCE.value,
        "shadow_inference",
        "agent_inference",
        "shadow",
        "agent",
    ):
        rev = (
            e_meta.get("revision_count")
            or (existing.get("revision_count") if hasattr(existing, "get") else 0)
            or 0
        )
        log_event(
            "cognitive",
            "WARNING",
            "[EPIS:ZOMBIE_PREVENTED] Dropped write for superseded/tombstoned entity '%s' (rev=%s, source=%s)",
            key,
            rev,
            norm_st,
        )
        get_telemetry_sink().log_remember(
            key=key,
            confidence=confidence,
            subject=metadata.get("subject") or key,
            predicate=metadata.get("predicate") or "state_value",
            object_=metadata.get("object") or value,
            revision=rev,
            source=norm_st,
            blocked_reason=f"zombie_prevented_rev_{rev}",
        )
        return {
            "status": "rejected", "action": "zombie_prevented",
            "key": key, "persisted": False,
            "warning": "zombie_prevented", "reason": "superseded_tombstone",
            "edges_added": 0, "cpof_count": 0, "cpof_cycle_count": 0,
            "cpof_severity": 0.0,
        }
    return None

def arbitrate_epistemic_conflict(
    write_path: Any,
    key: str,
    value: Any,
    confidence: float,
    metadata: _WriteMetaDict,
    source_type: str,
    session_id: str | None = None,
) -> tuple[ArbitrationResult, dict[str, _ExistingKVItem], dict[str, str | bool | float | list[str] | ArbitrationResult | _WriteMetaDict | None] | None]:
    """Stage 2: Fetches existing items, checks zombie resurrections, and runs conflict arbitration."""
    existing_items: dict[str, Any] = {}
    kv_store = getattr(write_path, "kv_store", None)
    if kv_store is not None:
        try:
            if hasattr(kv_store, "get_arbitration_candidates_sync"):
                existing_items = kv_store.get_arbitration_candidates_sync(key=key, value=value, limit=16)
                if key not in existing_items and hasattr(kv_store, "get_sync"):
                    single = kv_store.get_sync(key)
                    if single:
                        existing_items[key] = single
                if (
                    hasattr(kv_store, "get_constraint_candidates_sync")
                    and extract_nl_constraints(key, value, metadata)
                ):
                    for ck, cv in kv_store.get_constraint_candidates_sync(limit=64).items():
                        if ck not in existing_items:
                            existing_items[ck] = cv
            elif hasattr(kv_store, "get_all_sync"):
                existing_items = kv_store.get_all_sync()
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as e:
            log_event("cognitive", "DEBUG", "[WritePath] Error fetching existing items from KV: %s", e)

    existing = existing_items.get(key)
    if existing is not None:
        zombie_reject = _check_zombie_resurrection(existing, key, value, confidence, metadata, source_type)
        if zombie_reject is not None:
            return ArbitrationResult(action="reject", reason="zombie_prevented"), existing_items, zombie_reject
        if (key.startswith("sop:procedure:") or metadata.get("is_procedural_write")) and hasattr(existing, "get"):
            in_hash = metadata.get("sop_hash")
            ex_inner = existing.get("value") if hasattr(existing.get("value"), "get") else existing
            ex_hash = existing.get("sop_hash") or (ex_inner.get("sop_hash") if hasattr(ex_inner, "get") else None)
            if in_hash and ex_hash and str(in_hash) == str(ex_hash):
                sop_noop_arb = ArbitrationResult(action="idempotent_noop", reason="noop_already_baked")
                noop_sop = write_path._idempotent_noop_response(
                    key=key, reason="noop_already_baked", arb_res=sop_noop_arb, action="noop_already_baked",
                )
                return sop_noop_arb, existing_items, noop_sop


    arb_res: ArbitrationResult = write_path.conflict_arbiter.arbitrate(
        key=key,
        val=value,
        confidence=confidence,
        metadata=metadata,
        existing_items=existing_items,
    )

    if arb_res.action == "idempotent_noop":
        # C1 (AGI SOTA 2028): a no-op persisted NOTHING, so it must not claim persistence.
        # Single envelope builder on the choke point: EpistemicWritePath._idempotent_noop_response.
        noop_resp = write_path._idempotent_noop_response(
            key=key,
            reason=str(arb_res.reason or "idempotent_same_value"),
            arb_res=arb_res,
        )
        return arb_res, existing_items, noop_resp


    if (
        arb_res.action in ("reject", "reject_conflict", "block", "blocked")
        or (arb_res.is_conflict and getattr(arb_res, "should_reject", False))
        or (arb_res.is_conflict and arb_res.reason == "confidence_inversion")
    ):
        log_event(
            "cognitive",
            "WARNING",
            "[WritePath Epistemic Guard] BLOCKED conflicting write for key='%s': %s",
            key,
            arb_res.message,
        )
        jepa = getattr(write_path, "jepa_buffer", None)
        if jepa is not None and hasattr(jepa, "predict_transition") and hasattr(jepa, "current_state"):
            try:
                s_dim = int(getattr(jepa, "state_dim", 32) or 32)
                obs_vec = None
                vs = getattr(write_path, "vector_store", None)
                if vs is not None and callable(getattr(vs, "_encode_query", None)):
                    raw_v = vs._encode_query(f"{key} {str(value)[:240]}")
                    if raw_v is not None and len(raw_v) >= s_dim:
                        obs_vec = project_vector_orthonormal(raw_v, target_dim=s_dim)
                if obs_vec is None and callable(getattr(jepa, "encode_action", None)):
                    a_proj = jepa.encode_action(
                        ActionPlan(name="remember", parameters={"key": str(key), "value": str(value)[:120]})
                    )
                    obs_vec = project_vector_orthonormal(np.asarray(a_proj, dtype=np.float64).ravel(), target_dim=s_dim)
                if obs_vec is not None:
                    obs_u, obs_deg = spherical_normalize(np.asarray(obs_vec, dtype=np.float64).ravel(), strict=False)
                    if not obs_deg:
                        pred = jepa.predict_transition(
                            jepa.current_state,
                            ActionPlan(name="remember", parameters={"key": str(key), "value": str(value)[:120]}),
                            speculative=True,
                        )
                        pred_u, pred_deg = spherical_normalize(
                            np.asarray(pred.predicted_state.vector, dtype=np.float64).ravel(), strict=False
                        )
                        if not pred_deg:
                            cos_s = float(np.clip(np.dot(pred_u, obs_u), -1.0, 1.0))
                            surprise = max(0.0, 1.0 - cos_s)
                            jepa._last_divergence = max(float(getattr(jepa, "_last_divergence", 0.0) or 0.0), surprise)
            except (RuntimeError, OSError, ValueError, KeyError, TypeError, AttributeError) as surp_exc:
                log_event("cognitive", "DEBUG", "[WritePath] Conflict JEPA surprise measure skipped: %s", surp_exc)
        arb_m = getattr(arb_res, "metadata", None) or {}
        smt_core = arb_m.get("smt_unsat_core") or []
        smt_trig = bool(getattr(arb_res, "reason", None) == "smt_unsat_conflict" or smt_core)
        u_contra = round(min(2.0, math.log1p(max(1, len(smt_core)))), 6) if smt_trig else 0.0
        eng_ref = getattr(write_path, "engine", None) or getattr(write_path, "_engine", None)
        if smt_trig and eng_ref is not None and (lu := getattr(eng_ref, "_last_uncertainty", None)) is not None:
            lu["u_contra_nats"] = float(u_contra)
        get_telemetry_sink().log_remember(
            key=key,
            confidence=confidence,
            subject=metadata.get("subject") or key,
            predicate=metadata.get("predicate") or "state_value",
            object_=metadata.get("object") or value,
            action="blocked",
            edges_added=0,
            vector_indexed=False,
            kv_persisted=False,
            source=source_type or metadata.get("source_type", "user_explicit"),
            blocked_reason=str(arb_res.reason or "epistemic_conflict"),
            extra_fields={
                "smt_unsat_triggered": smt_trig,
                "smt_unsat_core_len": len(smt_core),
                "u_contra_nats": float(u_contra),
                "graph_mutation_latency_ms": 0.0,
            },
        )
        reject_resp = {
            "status": "rejected", "key": key,
            "persisted": False, "action": "reject_conflict",
            "reason": str(arb_m.get("smt_reason") or "z3_constraint_unsat") if smt_trig else str(arb_res.reason or "epistemic_conflict"),
            "smt_reason": str(arb_m.get("smt_reason") or "z3_constraint_unsat") if smt_trig else None,
            "warning": "epistemic_conflict", "conflict_details": arb_res.conflict_details,
            "arbitration": arb_res, "edges_added": 0,
            "cpof_count": 0, "cpof_cycle_count": 0, "cpof_severity": 0.0,
            "smt_unsat_triggered": smt_trig,
            "smt_unsat_core": list(smt_core),
            "claim_source": metadata.get("claim_source"),
            "raw_confidence": metadata.get("raw_confidence"),
            "calibrated_confidence": metadata.get("calibrated_confidence"),
            "provenance_status": metadata.get("provenance_status"),
        }
        return arb_res, existing_items, reject_resp

    if arb_res.is_conflict and not arb_res.is_belief_revision:
        metadata["conflict_warning"] = True
        if arb_res.conflict_details:
            metadata["conflict_details"] = arb_res.conflict_details
        log_event(
            "cognitive",
            "WARNING",
            "WritePath Epistemic Guard conflict: key=%s",
            key,
            fields={
                "conflict_message": arb_res.message,
                "established": str(arb_res.conflict_details.get("established_key"))
                if arb_res.conflict_details
                else None,
            },
        )
    return arb_res, existing_items, None








class MemoryOrchestrator:
    """Warstwa Decyzyjna i Fasada Polityki Pamięci dla Hermes Agent."""

    def __init__(self, engine: Any | None = None, mnemosyne_client: Any | None = None, canonicalizer: EntityCanonicalizer | None = None, decay_engine: SalienceDecayEngine | None = None, compactor: Any | None = None, shadow_extractor: Callable[[str, str], list[dict[str, Any]]] | None = None, max_retrieval_tokens: int = 1500, calibration_engine: Any | None = None, enable_calibrated_thresholds: bool | None = None) -> None:
        self.engine, self.mnemosyne = (engine or mnemosyne_client), (mnemosyne_client or engine)
        self.canonicalizer = canonicalizer or getattr(engine, "canonicalizer", None) or EntityCanonicalizer()
        # V158.1 (PILLAR II): decay must inherit the live temperature loop —
        # pass the engine's sensing instance (or the process singleton) so
        # salience scoring is wired to cognitive temperature, never frozen.
        _decay_src = decay_engine or getattr(engine, "decay_engine", None)
        if _decay_src is None:
            _sensing = getattr(engine, "active_sensing", None) or get_active_sensing_engine()
            _decay_src = SalienceDecayEngine(active_sensing_engine=_sensing)
        self.decay_engine = _decay_src
        self.compactor, self.shadow_extractor, self.max_retrieval_tokens = compactor, shadow_extractor, max_retrieval_tokens
        eff_calib_flag = get_config().enable_calibrated_thresholds if enable_calibrated_thresholds is None else bool(enable_calibrated_thresholds)
        self.enable_calibrated_thresholds, self.calibration_engine = eff_calib_flag, calibration_engine
        self.arbiter: ConflictArbiter | None = None
        self._shadow_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="atlas_shadow_",
        )
        self.stats = {"total_turns": 0, "retrieval_skipped_turns": 0, "retrieval_executed_turns": 0, "shadow_facts_extracted": 0, "tokens_saved_estimate": 0}

    def build_cache_contract_prefix(self, profile_state: Mapping[str, str | int | float | bool | None] | None = None, system_rules: list[str] | None = None) -> str:
        return PrefixCacheGuard.build_immutable_prefix(verified_state=profile_state or {}, system_rules=system_rules or ["You are an autonomous engineering agent (Hermes Agent).", "Memory Protocol: Dynamic facts are injected via Mnemosyne / search_memory.", "Deterministic Execution: Rely on Verified Source of Truth state variables."])

    async def shadow_reconcile(self, user_msg: str, agent_response: str, session_id: str = "default_session", triple_add_fn: Callable | None = None) -> list[MemoryRecord]:
        raw = []
        if self.shadow_extractor:
            try:
                if inspect.iscoroutinefunction(self.shadow_extractor):
                    raw = await self.shadow_extractor(user_msg, agent_response)
                else:
                    loop = asyncio.get_running_loop()
                    raw = await loop.run_in_executor(self._shadow_executor, self.shadow_extractor, user_msg, agent_response)
            except (httpx.HTTPError, EAVValidationError, sqlite3.Error, RuntimeError, ValueError, TypeError, OSError, KeyError, AttributeError) as exc:
                log_event("orchestrator", "DEBUG", "shadow_extractor failed: %s", exc)
                raw = []
        add_fn = triple_add_fn
        if add_fn is None and self.mnemosyne is not None:
            # LBYL: zewnetrzny klient Mnemosyne (poza repo) moze nie expose'owac triple_add
            # (receiver nie-self, sonda poza metryka; zero handlerow - bramka v341).
            if hasattr(self.mnemosyne, "triple_add"):
                add_fn = self.mnemosyne.triple_add
        committed = []
        for it in (raw or self._fallback_extract_facts(user_msg, agent_response)):
            raw_s, pred, obj = it.get("subject", "").strip(), it.get("predicate", "").strip(), str(it.get("object", "")).strip()
            if not (raw_s and pred and obj):
                continue
            # V151 (Wektor I, H1): detoksykacja proweniencji cieniowej.
            # Ekstrakcja LLM-a NIGDY nie dowodzi woli użytkownika — dawny
            # fallback 'user_explicit' (linia 134) fałszował dowodzenie
            # najwyższej rangi; od V151 fallback = SHADOW_INFERENCE.
            # Jawny claim 'user_explicit' ze shadow-a jest DEMOWANY do
            # SHADOW_INFERENCE; 'tool_output'/'agent_inference' pozostają.
            st_v = it.get("source_type", EpistemicSource.SHADOW_INFERENCE.value)
            st = EpistemicSource(st_v) if st_v in EpistemicSource._value2member_map_ else EpistemicSource.SHADOW_INFERENCE
            if st == EpistemicSource.USER_EXPLICIT:
                st = EpistemicSource.SHADOW_INFERENCE
            # V151.1 (FILAR I): typologiczna bariera aktu mowy. Trójka o temacie
            # będącym aktem konwersacyjnym (meta-pytanie, discourse-garbage) nie
            # podlega kanonizacji — wyrzucamy ją zanim trafi do arbitra/commita.
            if not is_valid_graph_entity(raw_s):
                log_event("core", "INFO", "[V156.4] Shadow non-entity dropped subject=%s", raw_s)
                continue
            speech_act = classify_speech_act(raw_s, pred, obj)
            if speech_act == SpeechAct.CONVERSATIONAL_TURN:
                log_event("core", "INFO", "Shadow conversational turn dropped subject=%s", raw_s)
                continue
            canon = self.canonicalizer or EntityCanonicalizer()
            canon_s = canon.canonicalize(raw_s)
            if ":" not in canon_s and not is_valid_graph_entity(canon_s):
                canon_pred = canon.canonicalize(pred).replace(":", "_") or "general"
                canon_s = f"fact:{canon_pred}:{canon_s}"
            rec = MemoryRecord(subject=raw_s, canonical_entity_id=canon_s, predicate=pred, object=obj, confidence=float(it.get("confidence", 1.0)), source_type=st, timestamp=time.time(), is_state_variable=bool(it.get("is_state_variable", False)), source_session_id=session_id, speech_act=speech_act)
            # C5-T1: arbitrate EVERY shadow write against the engine's REAL KV
            # candidates, never an empty set. A blocked/conflict shadow claim must
            # be demoted to a plain fact (is_state_variable=False), never promoted;
            # only hard rejects skip the write entirely.
            candidate_state = bool(rec.is_state_variable)
            engine_arbiter = self.engine.conflict_arbiter if self.engine is not None else None
            arb = self.arbiter or engine_arbiter or ConflictArbiter()
            try:
                existing_items: dict[str, Any] = {}
                kv_store = self.engine.kv if self.engine is not None else None
                if kv_store is not None:
                    if hasattr(kv_store, "get_arbitration_candidates_sync"):
                        existing_items = kv_store.get_arbitration_candidates_sync(
                            key=str(rec.canonical_entity_id or raw_s),
                            value=rec.object,
                            limit=16,
                        ) or {}
                        if (
                            str(rec.canonical_entity_id or raw_s) not in existing_items
                            and hasattr(kv_store, "get_sync")
                        ):
                            single = kv_store.get_sync(str(rec.canonical_entity_id or raw_s))
                            if single:
                                existing_items[str(rec.canonical_entity_id or raw_s)] = single
                    elif hasattr(kv_store, "get_all_sync"):
                        existing_items = kv_store.get_all_sync() or {}
                arb_res = arb.arbitrate(key=str(rec.canonical_entity_id or raw_s), val=rec.object, confidence=rec.confidence, metadata={"origin": "shadow_reconcile", "source_type": st.value}, existing_items=existing_items)
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                log_event("core", "WARNING", "Shadow ConflictArbiter failed for %s — blokada zapisu: %s", rec.canonical_entity_id, exc)
                arb_res = None
            if arb_res is None or str(arb_res.action) in ("reject", "reject_conflict", "block", "blocked"):
                log_event("core", "INFO", "Shadow state write rejected by arbiter: key=%s action=%s", rec.canonical_entity_id, getattr(arb_res, "action", "arbiter_error"))
                continue
            action_str = str(arb_res.action)
            rec.metadata["shadow_arbitration"] = action_str
            is_conflict = bool(getattr(arb_res, "is_conflict", False))
            is_promoted = candidate_state and (not is_conflict) and (
                action_str in SHADOW_PROMOTION_ACTIONS
                or action_str in ("accept", "supersede")
            )
            if is_promoted:
                rec.metadata["shadow_promotion"] = "arbitration_promoted"
            else:
                rec.metadata["shadow_promotion"] = "pending_arbitration"
                rec.is_state_variable = False
                log_event(
                    "core",
                    "INFO",
                    "Shadow state demoted to plain fact: key=%s action=%s conflict=%s",
                    rec.canonical_entity_id,
                    action_str,
                    is_conflict,
                )
            if add_fn:
                try:
                    await add_fn(subject=rec.canonical_entity_id, predicate=pred, object_=obj, confidence=rec.confidence, source=st.value, supersede=True)
                except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                    log_event("core", "DEBUG", "Mnemosyne triple_add failed: %s", exc)
            if self.engine and hasattr(self.engine, "commit_observation"):
                try:
                    await self.engine.commit_observation(rec)
                except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                    log_event("core", "DEBUG", "Engine commit_observation failed: %s", exc)
            committed.append(rec)
            self.stats["shadow_facts_extracted"] = int(self.stats.get("shadow_facts_extracted", 0) or 0) + 1
        return committed

    def _fallback_extract_facts(self, user_msg: str, agent_response: str = "") -> list[dict[str, Any]]:
        """Safe fallback rule-based extraction when OmniRoute is unavailable.

        Zero-hallucination doctrine: NEVER guess facts from arbitrary conversational prose.
        Extracts explicit key-value configuration directives, structured markdown bullet specs,
        and explicit @url: resource items.
        """
        text = (user_msg or "").strip()
        agent_text = (agent_response or "").strip()
        combined = f"{text}\n{agent_text}".strip()
        if not combined:
            return []

        results: list[dict[str, Any]] = []
        seen_subjects: set[str] = set()

        def _add_fact(raw_subj: str, pred: str, obj_val: str, conf: float = 0.90, is_state: bool = True) -> None:
            o_clean = re.sub(r"\s+", " ", str(obj_val or "").strip())[:240]
            if not o_clean:
                return
            try:
                s_clean = normalize_eav_key(raw_subj) if ":" in raw_subj else raw_subj.strip().lower()
            except EAVValidationError as exc:
                log_event("cognition.write_pipeline", "WARNING", "extract_fact EAV validation fallback for %r: %s", raw_subj, exc)
                s_clean = raw_subj.strip().lower()
            if not s_clean or s_clean in seen_subjects:
                return
            if not is_valid_graph_entity(s_clean) or is_discourse_garbage_subject(s_clean):
                return
            seen_subjects.add(s_clean)
            results.append({
                "subject": s_clean,
                "predicate": pred,
                "object": o_clean,
                "source_type": "shadow_inference",
                "confidence": conf,
                "is_state_variable": is_state,
            })

        # 1. Explicit assignment patterns: "pamiętaj: key = val" or "key: val"
        if text:
            matches = list(re.findall(
                r"(?:^|\n)\s*(?:pamiętaj|zapamiętaj|fakt|ustaw)?\s*([a-zA-Z0-9_]{3,32})\s*[:=]\s*([a-zA-Z0-9_\-\./]{1,64})\s*(?:$|\n)",
                text,
                re.IGNORECASE,
            ))
            for subj, obj in matches:
                _add_fact(subj, "state_value", obj, conf=0.90, is_state=True)

        # 2. Explicit @url: resource references in user message
        if "@url:" in text or "http" in text.lower():
            for raw_u in re.findall(r"@url:[`\"']?(\S+?)[`\"']?(?=\s|$)|(?<!@url:)(https?://\S+)", text, flags=re.IGNORECASE):
                u = (raw_u[0] or raw_u[1]).strip("`\"'.,;:()[]{}")
                path_part = re.sub(r"^https?://[^/\s]+/?", "", u, flags=re.IGNORECASE).split("?", 1)[0].split("#", 1)[0]
                path_part = re.sub(r"\.(?:html?|php|aspx?|jsp)$", "", path_part, flags=re.IGNORECASE)
                segs = [re.sub(r"[^a-zA-Z0-9_-]", "_", s).strip("_").lower() for s in path_part.split("/") if s.strip()]
                segs = [s for s in segs if len(s) >= 3]
                if segs:
                    domain_seg = segs[0].replace("-", "_")[:28]
                    item_seg = segs[-1].replace("-", "_")[:40]
                    human_label = segs[-1].replace("-", " ").replace("_", " ")
                    _add_fact(
                        f"fact:{domain_seg}:{item_seg}",
                        "referenced_item",
                        f"{human_label} ({u})",
                        conf=0.88,
                        is_state=True,
                    )

        # 3. Structured markdown bold key-value specs ("- **Zbiornik:** 62×33×35 cm ...")
        for label, val in re.findall(
            r"(?:^|\n)\s*[-*•]\s*\*\*([^*:\n]{3,36}?)\s*:?\*\*\s*:?\s*([^\n]{4,180})",
            combined,
        ):
            lbl_norm = re.sub(r"[^a-zA-ZĄĆĘŁŃÓŚŹŻąćęłńóśźż0-9]+", "_", label.strip()).strip("_").lower()
            if len(lbl_norm) >= 3 and not lbl_norm.startswith(("nie_", "weryfikacja_", "uwaga_", "sprawdzenie_", "pytanie_", "odpowiedz_", "podsumowanie_")):
                _add_fact(f"fact:spec:{lbl_norm[:32]}", "specification", f"{label.strip()}: {val.strip()}", conf=0.88, is_state=True)  # Non-vector slice: slug cap

        return results



bind_write_hooks(
    arbitrate_epistemic_conflict=arbitrate_epistemic_conflict,
    populate_epistemic_envelope=populate_epistemic_envelope,
    validate_and_normalize_eav=validate_and_normalize_eav,
)
