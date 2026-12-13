"""Ring 0 (spec): Strict Typed Boundary Envelopes & Read-Path Mutation Guard.

Replaces unvalidated loose dictionaries across retrieval, calibration, causal discovery,
weight distillation, and storage write boundaries with immutable, validated contracts.
"""
from __future__ import annotations

import contextlib
import contextvars
import math
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from atlas_memory.spec.constants import CANONICAL_CONSTANTS

STRUCTURAL_SKIP_REASONS: frozenset[str] = frozenset({
    "system_notification",
    "casual_greeting",
    "empty_query",
    "empty_query_hot",
    "continuation_prompt",
    "policy_skip",
    "structural_skip",
    "empty_pool",
    "no_results",
})

VALID_QUERY_TYPES: frozenset[str] = frozenset({"prose", "symbolic"})
VALID_PROVENANCES: frozenset[str] = frozenset({"exact", "censored_lower", "censored_upper"})
_SYNTHETIC_COORD_RE = re.compile(r"^(?:state|dim|var)_\d+$")

_READ_PATH_ACTIVE: contextvars.ContextVar[bool] = contextvars.ContextVar("atlas_read_path_active", default=False)


def is_read_path_active() -> bool:
    """Returns True when executing inside a read-only retrieval scope (`prefetch`/`recall`)."""
    return bool(_READ_PATH_ACTIVE.get())


@contextlib.contextmanager
def read_path_guard() -> Iterator[None]:
    """Marks the active async/thread context as strictly read-only for domain state mutations."""
    token = _READ_PATH_ACTIVE.set(True)
    try:
        yield
    finally:
        _READ_PATH_ACTIVE.reset(token)


@dataclass(frozen=True, slots=True)
class RecallSkipEnvelope:
    """Typed boundary contract for `log_recall_skip` -> UnifiedArrowRing."""

    gate_reason: str
    query_type: str = ""
    gate_threshold: float = 0.0
    gate_top_score: float = 0.0
    latency_ms: float = 0.0
    mode: str = "PROSE"
    channel_distribution: dict[str, int] = field(default_factory=dict)
    spans: str | None = None
    spans_ms: dict[str, float] | None = None
    diag_lemma_cov_threshold: float = CANONICAL_CONSTANTS.lemma_coverage_floor

    def __post_init__(self) -> None:
        reason = str(self.gate_reason or "").strip()
        if not reason:
            raise ValueError("RecallSkipEnvelope.gate_reason cannot be empty")
        qt = str(self.query_type or "").strip().lower()
        if reason not in STRUCTURAL_SKIP_REASONS:
            if qt not in VALID_QUERY_TYPES:
                raise ValueError(
                    f"Decision skip {reason!r} requires query_type in {sorted(VALID_QUERY_TYPES)}, got {self.query_type!r}"
                )
        elif qt and qt not in VALID_QUERY_TYPES:
            raise ValueError(f"RecallSkipEnvelope.query_type invalid: {self.query_type!r}")
        for fname, raw_v, lo, hi in (
            ("gate_threshold", self.gate_threshold, 0.0, 1.0),
            ("gate_top_score", self.gate_top_score, 0.0, float("inf")),
            ("latency_ms", self.latency_ms, 0.0, float("inf")),
        ):
            val = float(raw_v)
            if not math.isfinite(val) or val < lo or val > hi:
                raise ValueError(f"RecallSkipEnvelope.{fname} out of bounds [{lo}, {hi}]: {val!r}")

    def to_metrics_fields(self) -> dict[str, Any]:
        """Serializes this envelope cleanly into the canonical metrics `fields` dict."""
        eff_pool = dict(self.channel_distribution or {})
        out: dict[str, Any] = {
            "mode": str(self.mode or "").strip() or "PROSE",
            "gate_reason": str(self.gate_reason),
            "channel_distribution": eff_pool,
            "gate_threshold": float(self.gate_threshold),
            "winners_cnt": 0,
            "winners": [],
            "diag_lemma_cov_threshold": float(self.diag_lemma_cov_threshold),
            "gate_top_score": float(self.gate_top_score),
        }
        qt = str(self.query_type or "").strip().lower()
        if qt in VALID_QUERY_TYPES:
            out["query_type"] = qt
        for ch, n in eff_pool.items():
            if isinstance(n, (int, float)) and not isinstance(n, bool):
                out[f"ch_{str(ch)[:16]}"] = int(n)
        if self.spans:
            out["spans"] = self.spans
        if self.spans_ms:
            out["spans_ms"] = self.spans_ms
        return out


@dataclass(frozen=True, slots=True)
class CalibrationPairEnvelope:
    """Typed boundary contract for `read_calibration_pairs` -> PAVA `calibration_refit`."""

    score: float
    label: float
    query_type: str
    provenance: str

    def __post_init__(self) -> None:
        sc = float(self.score)
        lbl = float(self.label)
        if not math.isfinite(sc) or sc < 0.0:
            raise ValueError(f"CalibrationPairEnvelope.score must be finite >= 0.0, got {self.score!r}")
        if not math.isfinite(lbl) or lbl not in (0.0, 1.0):
            raise ValueError(f"CalibrationPairEnvelope.label must be 0.0 or 1.0, got {self.label!r}")
        qt = str(self.query_type or "").strip().lower()
        if qt and qt not in VALID_QUERY_TYPES:
            raise ValueError(f"CalibrationPairEnvelope.query_type invalid: {self.query_type!r}")
        if str(self.provenance) not in VALID_PROVENANCES:
            raise ValueError(f"CalibrationPairEnvelope.provenance invalid: {self.provenance!r}")

    def __getitem__(self, key: str) -> Any:
        if key == "score":
            return self.score
        if key == "label":
            return self.label
        if key == "query_type":
            return self.query_type
        if key == "provenance":
            return self.provenance
        raise KeyError(key)


@dataclass(frozen=True, slots=True)
class PrefetchTelemetryEnvelope:
    """Typed boundary contract for accepted `prefetch` -> `log_recall` telemetry emission."""

    query_type: str
    gate_threshold: float
    tokens_used: int
    token_budget: int
    tokens_pruned: int
    knapsack_efficiency: float
    winners_cnt: int
    query: str = ""
    mode: str = "PROSE"
    pool_counts: dict[str, int] = field(default_factory=dict)
    gate_reason: str = "admitted"
    winners: list[dict[str, Any]] = field(default_factory=list)
    latency_ms: float | None = None
    stems: list[str] | None = None
    channel_distribution: dict[str, int] | None = None
    spans: str | None = None
    spans_ms: dict[str, float] | None = None
    channel_contributions: dict[str, float] | None = None
    pool_diagnostics: dict[str, Any] | None = None
    onnx_q_cache_hit: bool = False
    winner_keys: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if str(self.query_type or "").strip().lower() not in VALID_QUERY_TYPES:
            raise ValueError(
                f"PrefetchTelemetryEnvelope.query_type must be in {sorted(VALID_QUERY_TYPES)}, got {self.query_type!r}"
            )
        thr = float(self.gate_threshold)
        eff = float(self.knapsack_efficiency)
        if not math.isfinite(thr) or not (0.0 <= thr <= 1.0):
            raise ValueError(f"PrefetchTelemetryEnvelope.gate_threshold out of [0, 1]: {self.gate_threshold!r}")
        if not math.isfinite(eff) or not (0.0 <= eff <= 1.0):
            raise ValueError(f"PrefetchTelemetryEnvelope.knapsack_efficiency out of [0, 1]: {self.knapsack_efficiency!r}")
        for iname, raw_i in (
            ("tokens_used", self.tokens_used),
            ("token_budget", self.token_budget),
            ("tokens_pruned", self.tokens_pruned),
            ("winners_cnt", self.winners_cnt),
        ):
            iv = int(raw_i)
            if iv < 0:
                raise ValueError(f"PrefetchTelemetryEnvelope.{iname} must be >= 0, got {iv!r}")

    def to_metrics_fields(self) -> dict[str, Any]:
        """Serializes this accepted-recall envelope cleanly into UnifiedArrowRing telemetry fields."""
        eff_channel_dist = dict(self.channel_distribution) if self.channel_distribution is not None else dict(self.pool_counts or {})
        resolved_winner_keys = (
            [str(k) for k in self.winner_keys if str(k)]
            if self.winner_keys
            else [str(w.get("key") or w.get("subject") or "") for w in (self.winners or []) if (w.get("key") or w.get("subject"))]
        )
        out: dict[str, Any] = {
            "token_budget": int(self.token_budget),
            "tokens_used": int(self.tokens_used),
            "tokens_pruned": int(self.tokens_pruned),
            "knapsack_efficiency": round(float(self.knapsack_efficiency), 4),
            "channel_distribution": eff_channel_dist,
            "gate_threshold": float(self.gate_threshold),
            "gate_reason": str(self.gate_reason or "admitted"),
            "winners_cnt": int(self.winners_cnt),
            "winners": resolved_winner_keys[:5],
            "winner_keys": resolved_winner_keys,
            "onnx_q_cache_hit": bool(self.onnx_q_cache_hit),
            "query_type": str(self.query_type).strip().lower(),
        }
        if self.spans:
            out["spans"] = self.spans
        if self.spans_ms:
            out["spans_ms"] = self.spans_ms
        if self.pool_diagnostics:
            for k, v in self.pool_diagnostics.items():
                if isinstance(v, (int, float, str)):
                    out[f"diag_{k}"] = v
            if "hazard_cost" in self.pool_diagnostics and isinstance(self.pool_diagnostics["hazard_cost"], (int, float)):
                out["hazard_cost"] = round(float(self.pool_diagnostics["hazard_cost"]), 6)
            if "cpof_severity_prob" in self.pool_diagnostics and isinstance(self.pool_diagnostics["cpof_severity_prob"], (int, float)):
                out["cpof_severity_prob"] = round(float(self.pool_diagnostics["cpof_severity_prob"]), 6)
        if self.channel_contributions:
            for k, v in self.channel_contributions.items():
                if isinstance(v, (int, float)):
                    out[f"attrib_{k}"] = round(float(v), 4)
        for ch, n in eff_channel_dist.items():
            if isinstance(n, (int, float)) and not isinstance(n, bool):
                out[f"ch_{str(ch)[:16]}"] = int(n)
        return out


@dataclass(frozen=True, slots=True)
class TrajectoryMatrixEnvelope:
    """Typed boundary contract for `checkpoints.ArrowTrajectoryBuffer` -> `math.causal` NOTEARS solver."""

    matrix: np.ndarray
    entity_names: Sequence[str]
    session_spans: Sequence[tuple[int, int]] | None = None
    require_grounded_entities: bool = True

    def __post_init__(self) -> None:
        arr = np.asarray(self.matrix, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
            raise ValueError(f"TrajectoryMatrixEnvelope.matrix must be non-empty 2D array, got shape={arr.shape}")
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError("TrajectoryMatrixEnvelope.matrix contains NaN/Inf")
        names = list(self.entity_names)
        if len(names) != int(arr.shape[1]):
            raise ValueError(
                f"TrajectoryMatrixEnvelope entity_names count ({len(names)}) != matrix dims ({arr.shape[1]})"
            )
        for idx, raw_name in enumerate(names):
            name = str(raw_name or "").strip()
            if not name:
                raise ValueError(f"TrajectoryMatrixEnvelope empty entity name at column {idx}")
            if self.require_grounded_entities and _SYNTHETIC_COORD_RE.match(name):
                raise ValueError(
                    f"TrajectoryMatrixEnvelope rejected ungrounded synthetic coordinate {name!r} at column {idx}"
                )
        if self.session_spans is not None:
            t_steps = int(arr.shape[0])
            for span in self.session_spans:
                if len(span) != 2:
                    raise ValueError(f"Invalid session span tuple: {span!r}")
                s, e = int(span[0]), int(span[1])
                if s < 0 or e > t_steps or e <= s:
                    raise ValueError(f"Session span {(s, e)} out of bounds [0, {t_steps}]")


@dataclass(frozen=True, slots=True)
class CausalRevisionResult:
    """Boundary contract for Causal Truth Maintenance System cascades (Filar 1)."""

    source_key: str
    affected_keys: tuple[str, ...]
    immune_keys: tuple[str, ...]
    reverification_keys: tuple[str, ...]
    confidence_deltas: dict[str, tuple[float, float]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_key": self.source_key,
            "affected_keys": list(self.affected_keys),
            "immune_keys": list(self.immune_keys),
            "reverification_keys": list(self.reverification_keys),
            "confidence_deltas": {k: [float(v[0]), float(v[1])] for k, v in self.confidence_deltas.items()},
        }


@dataclass(frozen=True, slots=True)
class PredictionCommitment:
    """Commitment recorded on `what_if` for closed-loop outcome credit assignment (Filar 2)."""

    plan_id: str
    entity: str
    chosen_action: str
    predicted_G: float
    predicted_hazard: float
    predicted_latent: tuple[float, ...] = ()
    timestamp: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan_id": self.plan_id,
            "entity": self.entity,
            "chosen_action": self.chosen_action,
            "predicted_G": float(self.predicted_G),
            "predicted_hazard": float(self.predicted_hazard),
            "predicted_latent": list(self.predicted_latent),
            "timestamp": float(self.timestamp),
        }


@dataclass(frozen=True, slots=True)
class ActionOutcomeResult:
    """Closed-loop prediction calibration & MCTS credit update envelope (Filar 2)."""

    plan_id: str
    action: str
    success: bool
    actual_cost: float
    predicted_hazard: float
    updated_hazard: float
    brier_loss: float
    log_loss: float
    geodesic_error_rad: float
    prediction_calibration_error: float
    beta_posterior_p: float | None = None
    sop_pruned: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "plan_id": self.plan_id,
            "action": self.action,
            "success": bool(self.success),
            "actual_cost": float(self.actual_cost),
            "predicted_hazard": float(self.predicted_hazard),
            "updated_hazard": float(self.updated_hazard),
            "brier_loss": float(self.brier_loss),
            "log_loss": float(self.log_loss),
            "geodesic_error_rad": float(self.geodesic_error_rad),
            "prediction_calibration_error": float(self.prediction_calibration_error),
            "beta_posterior_p": self.beta_posterior_p,
            "sop_pruned": bool(self.sop_pruned),
        }


VALID_UNCERTAINTY_TYPES: frozenset[str] = frozenset({
    "EPISTEMIC_GAP",
    "CAUSAL_CONFLICT",
    "STALE_DEPENDENCY",
})


@dataclass(frozen=True, slots=True)
class EpistemicInquiryEnvelope:
    """Active epistemic frontier probe emitted on uncertainty/conflict/stale beliefs (Filar 4)."""

    inquiry_id: str
    uncertainty_type: str
    missing_or_conflicting_entities: tuple[str, ...]
    expected_info_gain_nats: float
    disambiguating_probe: str
    query: str = ""
    status: str = "OPEN"
    created_at: float = 0.0

    def __post_init__(self) -> None:
        if self.uncertainty_type not in VALID_UNCERTAINTY_TYPES:
            raise ValueError(
                f"EpistemicInquiryEnvelope.uncertainty_type must be in {sorted(VALID_UNCERTAINTY_TYPES)}, got {self.uncertainty_type!r}"
            )
        eig = float(self.expected_info_gain_nats)
        if not math.isfinite(eig) or eig < 0.0:
            raise ValueError(f"expected_info_gain_nats must be finite >= 0.0, got {self.expected_info_gain_nats!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "inquiry_id": self.inquiry_id,
            "uncertainty_type": self.uncertainty_type,
            "missing_or_conflicting_entities": list(self.missing_or_conflicting_entities),
            "expected_info_gain_nats": float(self.expected_info_gain_nats),
            "disambiguating_probe": self.disambiguating_probe,
            "query": self.query,
            "status": self.status,
            "created_at": float(self.created_at),
        }


@dataclass(frozen=True, slots=True)
class SourceTrustRecord:
    """Beta-conjugate provenance trust state for an epistemic claim source (V346)."""

    source_id: str
    alpha: float
    beta: float
    mean_trust: float
    variance: float
    corroborations: int = 0
    falsifications: int = 0
    updated_at: float = 0.0

    def __post_init__(self) -> None:
        if not str(self.source_id or "").strip():
            raise ValueError("SourceTrustRecord.source_id must be non-empty")
        a = float(self.alpha)
        b = float(self.beta)
        if not (math.isfinite(a) and a > 0.0 and math.isfinite(b) and b > 0.0):
            raise ValueError(f"SourceTrustRecord alpha/beta must be finite > 0, got alpha={a}, beta={b}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "alpha": float(self.alpha),
            "beta": float(self.beta),
            "mean_trust": float(self.mean_trust),
            "variance": float(self.variance),
            "corroborations": int(self.corroborations),
            "falsifications": int(self.falsifications),
            "updated_at": float(self.updated_at),
        }
