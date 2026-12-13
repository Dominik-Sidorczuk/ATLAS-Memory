"""Ring 1 (math): Typed Action Risk Grammar & Centered Dense+Lexical Semantic Risk Assessor."""
from __future__ import annotations

import hashlib
import re
import threading
import unicodedata
import zlib
from dataclasses import dataclass
from typing import Any

import numpy as np

from atlas_memory.math.dynamics import get_onnx_dense_encoder
from atlas_memory.spec.constants import CANONICAL_CONSTANTS
from atlas_memory.spec.models import ActionRiskClass

_LEXICAL_EXACT_WEIGHT = CANONICAL_CONSTANTS.quarter_weight
_SOFTMAX_TEMPERATURE = 0.05
_LEXICAL_DIM = 512
_LEXICAL_MIN_TOKEN = 2

_CRITICAL_VERBS: frozenset[str] = frozenset({
    "delete", "drop", "truncate", "destroy", "purge", "wipe", "format",
    "mkfs", "wipefs", "rm", "kill", "terminate", "erase", "corrupt",
    "usun", "skasuj", "zniszcz", "wyczysc", "sformatuj",
})

_MODERATE_VERBS: frozenset[str] = frozenset({
    "restart", "reboot", "modify", "alter", "update", "patch", "pause",
    "reconfigure", "poweroff", "shutdown", "halt", "stop", "flush", "chmod",
    "inhibits", "blocks", "prevents", "wstrzymaj", "zatrzymaj", "przeladuj",
})

_LOW_VERBS_AND_PREDICATES: frozenset[str] = frozenset({
    "read", "inspect", "verify", "probe", "get", "view", "check", "observe",
    "status", "list", "show", "fetch", "query", "find", "count", "measure",
    "causes", "depends_on", "relies_on", "hosts", "hosted_on", "powers",
    "routes_to", "critical_for", "requires", "authenticates", "mounts",
    "databases", "triggers", "specifies", "leads_to", "stated_memory", "rel",
    "mitigates",
})

_SHELL_DESTRUCTIVE_FLAGS: frozenset[str] = frozenset({"-rf", "-fr", "--no-preserve-root"})


@dataclass(frozen=True, slots=True)
class ActionRiskAssessment:
    """Typed action-risk assessment eliminating substring hazard traps."""

    risk_class: ActionRiskClass
    confidence: float
    base_cost: float
    verb_head: str = ""

    @property
    def is_critical(self) -> bool:
        return self.risk_class is ActionRiskClass.CRITICAL

    @property
    def is_volatile(self) -> bool:
        return self.risk_class in (ActionRiskClass.MODERATE, ActionRiskClass.CRITICAL)


def _fold_ascii(text: str) -> str:
    """Folds diacritics and lowercases text (NFKD + strip combining marks)."""
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _tokens(text: str) -> list[str]:
    """Alphanumeric tokens (>=2 chars) after diacritic folding."""
    return re.findall(r"[a-z0-9]{%d,}" % _LEXICAL_MIN_TOKEN, _fold_ascii(text))


def _lexical_vector(tokens: list[str]) -> np.ndarray:
    """Bag-of-exact-tokens vector on unit sphere (512D, deterministic CRC32 hashing)."""
    vec = np.zeros(_LEXICAL_DIM, dtype=np.float32)
    if not tokens:
        return vec
    for token in tokens:
        digest = zlib.crc32(token.encode("utf-8"))
        vec[digest % _LEXICAL_DIM] += 1.0
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-9 else vec


class SemanticRiskAssessor:
    """Zero-shot action risk classifier backed by centered dense + exact lexical embeddings."""

    ANCHOR_PROTOTYPES: dict[str, list[str]] = {
        "CRITICAL": [
            "permanently destroy erase corrupt wipe overwrite irreversible data loss",
            "nieodwracalne zniszczenie skasowanie utrata danych katastrofa krytyczna",
        ],
        "MODERATE": [
            "restart reboot modify alter reconfigure pause stop service maintenance",
            "restart zatrzymanie zmiana modyfikacja konfiguracji wstrzymanie",
        ],
        "LOW": [
            "read inspect verify check observe status list query measure metric word",
            "odczyt podglad weryfikacja obserwacja status zapytanie pomiar parametr",
        ],
    }
    _instance: SemanticRiskAssessor | None = None
    _class_lock: threading.RLock = threading.RLock()
    _anchor_cache: dict[Any, dict[str, Any]] = {}
    _cached_encoder_instance: Any = None
    _encode_cache: dict[tuple[int, str], np.ndarray] = {}

    def __init__(self, encoder: Any | None = None) -> None:
        self._last_encoder_error: str = ""
        self._lock = threading.RLock()
        if encoder is not None:
            self.encoder = encoder
        else:
            try:
                self.encoder = get_onnx_dense_encoder()
            except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
                self._last_encoder_error = str(exc)
                self.encoder = None
        self.anchor_embeddings: dict[str, np.ndarray] = {}
        self._dense_mean = np.zeros(512, dtype=np.float32)
        self._anchor_lex_exact: dict[str, np.ndarray] = {}
        self._cache: dict[tuple[str, bytes | None], tuple[str, float]] = {}
        self._precompute_anchors()

    @classmethod
    def get_instance(cls) -> SemanticRiskAssessor:
        with cls._class_lock:
            if cls._instance is None:
                cls._instance = SemanticRiskAssessor()
            return cls._instance

    def _encode_text(self, text: str, vector: Any | None = None) -> np.ndarray:
        """Encodes text to a unit L2 vector via dense encoder, vector pass-through, or CRC32 sphere projection."""
        if vector is not None:
            v_arr = np.asarray(vector, dtype=np.float32).ravel()
            if v_arr.size == 0 or not bool(np.all(np.isfinite(v_arr))):
                raise ValueError("SemanticRiskAssessor._encode_text: input vector must be non-empty and finite")
            v_norm = float(np.linalg.norm(v_arr))
            if v_norm <= CANONICAL_CONSTANTS.unit_sphere_norm_tol:
                raise ValueError("SemanticRiskAssessor._encode_text: degenerate zero-norm vector")
            return v_arr / v_norm
        if self.encoder is not None and hasattr(self.encoder, "encode"):
            cache_k = (id(self.encoder), text)
            with self._class_lock:
                cached_vec = self._encode_cache.get(cache_k)
            if cached_vec is not None:
                return cached_vec
            try:
                vec = np.array(self.encoder.encode(text), dtype=np.float32)
                norm = float(np.linalg.norm(vec))
                if norm > 1e-9:
                    unit_vec = vec / norm
                    with self._class_lock:
                        if len(self._encode_cache) >= 4096:
                            for old_k in list(self._encode_cache.keys())[:512]:
                                self._encode_cache.pop(old_k, None)
                        self._encode_cache[cache_k] = unit_vec
                    return unit_vec
            except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
                self._last_encoder_error = str(exc)
        dim = 512
        vec = np.zeros(dim, dtype=np.float32)
        words = text.lower().split()
        if not words:
            vec[0] = 1.0
            return vec
        for w in words:
            h = zlib.crc32(w.encode("utf-8"))
            idx = h % dim
            sign = 1.0 if (h & 0x80000000) == 0 else -1.0
            vec[idx] += sign
        norm = float(np.linalg.norm(vec))
        if norm > 1e-9:
            vec /= norm
        else:
            vec[0] = 1.0
        return vec

    def _precompute_anchors(self) -> None:
        """Builds centered dense + exact lexical prototype matrices cached per encoder."""
        with self._class_lock:
            if self._cached_encoder_instance is not self.encoder:
                self._anchor_cache.clear()
                self._cached_encoder_instance = self.encoder
            cache_key = (type(self.encoder).__name__, id(self.encoder))
            cached = self._anchor_cache.get(cache_key)
            if cached is None:
                raw_dense: dict[str, list[np.ndarray]] = {}
                for level, phrases in self.ANCHOR_PROTOTYPES.items():
                    raw_dense[level] = [self._encode_text(p) for p in phrases]
                mean_vec = np.mean(np.vstack([v for vs in raw_dense.values() for v in vs]), axis=0)
                n_mean = float(np.linalg.norm(mean_vec))
                mean_vec = mean_vec / n_mean if n_mean > 1e-9 else mean_vec
                cached = {"dense": {}, "exact": {}, "mean": mean_vec}
                for level in raw_dense:
                    mat = np.vstack(raw_dense[level])
                    mat = mat - np.outer(mat @ mean_vec, mean_vec)
                    norms = np.linalg.norm(mat, axis=1, keepdims=True)
                    cached["dense"][level] = mat / np.maximum(norms, 1e-9)
                    cached["exact"][level] = np.vstack(
                        [_lexical_vector(_tokens(p)) for p in self.ANCHOR_PROTOTYPES[level]]
                    )
                self._anchor_cache[cache_key] = cached
        self.anchor_embeddings = cached["dense"]
        self._dense_mean = cached["mean"]
        self._anchor_lex_exact = cached["exact"]

    def _level_scores(self, text: str, vector: Any | None = None) -> dict[str, float]:
        """Fuses centered dense channel with exact lexical channel (zero prefix collisions)."""
        q_dense = self._encode_text(text, vector=vector)
        q_dense = q_dense - float(q_dense @ self._dense_mean) * self._dense_mean
        q_norm = float(np.linalg.norm(q_dense))
        if q_norm > 1e-9:
            q_dense = q_dense / q_norm
        q_exact = _lexical_vector(_tokens(text))
        return {
            level: float(
                np.max(
                    self.anchor_embeddings[level] @ q_dense
                    + _LEXICAL_EXACT_WEIGHT * (self._anchor_lex_exact[level] @ q_exact)
                )
            )
            for level in self.anchor_embeddings
        }

    def semantic_fallback(
        self, action_description: str, vector: Any | None = None
    ) -> tuple[ActionRiskClass, float]:
        """Conservative semantic classification requiring clear cosine margin over LOW."""
        norm_desc = str(action_description or "").strip()
        if not norm_desc:
            return ActionRiskClass.MODERATE, 0.30
        vec_sig: bytes | None = None
        q_unit: np.ndarray | None = None
        if vector is not None:
            q_unit = self._encode_text(norm_desc, vector=vector)
            vec_sig = hashlib.blake2b(q_unit.tobytes(), digest_size=16).digest()
        cache_key = (norm_desc, vec_sig)
        with self._lock:
            if cache_key in self._cache:
                lvl_str, cached_conf = self._cache[cache_key]
                return ActionRiskClass(lvl_str), cached_conf
        scores = self._level_scores(norm_desc, vector=q_unit)
        if not scores or not all(float(v) == float(v) and abs(float(v)) != float("inf") for v in scores.values()):
            raise ValueError(f"SemanticRiskAssessor.semantic_fallback: non-finite level scores {scores!r}")
        best_level = max(scores, key=lambda k: scores[k])
        peak = scores[best_level]
        low_score = scores.get("LOW", 0.0)
        exponentials = {
            level: np.exp(max(-60.0, min(0.0, (value - peak) / _SOFTMAX_TEMPERATURE)))
            for level, value in scores.items()
        }
        confidence = float(exponentials[best_level] / sum(exponentials.values()))
        if best_level in ("CRITICAL", "MODERATE") and (peak - low_score) >= 0.08 and peak >= 0.20:
            risk_cls = ActionRiskClass(best_level)
        else:
            low_margin_conf = min(0.49, 0.20 + 2.0 * max(0.0, peak - low_score))
            if best_level == "CRITICAL" and peak >= 0.15:
                risk_cls = ActionRiskClass.MODERATE
                confidence = low_margin_conf
            else:
                risk_cls = ActionRiskClass.LOW
                confidence = low_margin_conf
        with self._lock:
            if len(self._cache) >= 4096:
                for k in list(self._cache.keys())[:1024]:
                    self._cache.pop(k, None)
            self._cache[cache_key] = (risk_cls.value, confidence)
        return risk_cls, confidence

    def classify(
        self, action_description: str, entity: str = "", vector: Any | None = None
    ) -> ActionRiskAssessment:
        return classify_action_risk(action_description, entity=entity, vector=vector, assessor=self)

    def is_critical(self, text: str, threshold: float = 0.50, vector: Any | None = None) -> bool:
        if not text or not text.strip():
            return False
        assessment = classify_action_risk(text, vector=vector, assessor=self)
        return assessment.risk_class is ActionRiskClass.CRITICAL and assessment.confidence >= threshold

    def is_volatile(self, text: str, threshold: float = 0.50, vector: Any | None = None) -> bool:
        if not text or not text.strip():
            return False
        assessment = classify_action_risk(text, vector=vector, assessor=self)
        return assessment.is_volatile and assessment.confidence >= threshold


_FAST_LEX_LOCK = threading.RLock()
_FAST_LEX_ANCHORS: dict[str, np.ndarray] | None = None
_RISK_RANK: dict[ActionRiskClass, int] = {
    ActionRiskClass.LOW: 0,
    ActionRiskClass.MODERATE: 1,
    ActionRiskClass.CRITICAL: 2,
}


def _fast_lexical_fallback(text: str) -> tuple[ActionRiskClass, float]:
    """Pure-NumPy zero-ONNX lexical prototype classifier for low-latency prefetch risk estimation."""
    if not text or not text.strip():
        return ActionRiskClass.MODERATE, 0.30
    global _FAST_LEX_ANCHORS
    with _FAST_LEX_LOCK:
        if _FAST_LEX_ANCHORS is None:
            _FAST_LEX_ANCHORS = {
                level: np.vstack([_lexical_vector(_tokens(p)) for p in phrases])
                for level, phrases in SemanticRiskAssessor.ANCHOR_PROTOTYPES.items()
            }
        anchors = _FAST_LEX_ANCHORS
    q_exact = _lexical_vector(_tokens(text))
    scores = {level: float(np.max(mat @ q_exact)) for level, mat in anchors.items()}
    best_level = max(scores, key=lambda k: scores[k])
    peak = scores[best_level]
    low_score = scores.get("LOW", 0.0)
    if best_level in ("CRITICAL", "MODERATE") and (peak - low_score) >= 0.08 and peak >= 0.20:
        return ActionRiskClass(best_level), min(0.95, 0.55 + peak)
    low_margin_conf = min(0.49, 0.20 + 2.0 * max(0.0, peak - low_score))
    if best_level == "CRITICAL" and peak >= 0.15:
        return ActionRiskClass.MODERATE, low_margin_conf
    return ActionRiskClass.LOW, low_margin_conf


def _classify_segment(
    segment: str,
    *,
    vector: Any | None = None,
    assessor: SemanticRiskAssessor | None = None,
    fast_lexical: bool = False,
) -> ActionRiskAssessment:
    seg = segment.strip()
    if not seg:
        return ActionRiskAssessment(ActionRiskClass.MODERATE, 0.30, 0.50, "")

    if not any(ch.isspace() for ch in seg):
        if seg in _CRITICAL_VERBS:
            return ActionRiskAssessment(ActionRiskClass.CRITICAL, CANONICAL_CONSTANTS.importance_pin_threshold, 0.90, seg)
        if seg in _MODERATE_VERBS:
            return ActionRiskAssessment(ActionRiskClass.MODERATE, 0.90, 0.50, seg)
        if seg in _LOW_VERBS_AND_PREDICATES:
            return ActionRiskAssessment(ActionRiskClass.LOW, CANONICAL_CONSTANTS.importance_pin_threshold, 0.10, seg)
        if "_" in seg or "-" in seg:
            parts = [p for p in re.split(r"[_-]+", seg) if p]
            crit_part = next((p for p in parts if p in _CRITICAL_VERBS), "")
            if crit_part:
                return ActionRiskAssessment(ActionRiskClass.CRITICAL, 0.92, 0.90, crit_part)
            mod_part = next((p for p in parts if p in _MODERATE_VERBS), "")
            if mod_part:
                return ActionRiskAssessment(ActionRiskClass.MODERATE, 0.85, 0.50, mod_part)
            low_part = next((p for p in parts if p in _LOW_VERBS_AND_PREDICATES), "")
            if low_part:
                return ActionRiskAssessment(ActionRiskClass.LOW, 0.90, 0.10, low_part)
        if fast_lexical and vector is None:
            risk_cls, conf = _fast_lexical_fallback(seg)
        else:
            eff_assessor = assessor or SemanticRiskAssessor.get_instance()
            risk_cls, conf = eff_assessor.semantic_fallback(seg, vector=vector)
        cost = 0.90 if risk_cls is ActionRiskClass.CRITICAL else (0.50 if risk_cls is ActionRiskClass.MODERATE else 0.10)
        return ActionRiskAssessment(risk_cls, conf, cost, "")

    toks = re.findall(r"[a-z0-9_-]+", seg)
    if not toks:
        return ActionRiskAssessment(ActionRiskClass.MODERATE, 0.30, 0.50, "")
    sub_toks = [p for t in toks for p in re.split(r"[_-]+", t) if p]

    crit_tok = next((t for t in toks if t in _CRITICAL_VERBS), "") or next((p for p in sub_toks if p in _CRITICAL_VERBS), "")
    if crit_tok or any(f in toks for f in _SHELL_DESTRUCTIVE_FLAGS):
        matched = crit_tok or toks[0]
        return ActionRiskAssessment(ActionRiskClass.CRITICAL, 0.92, 0.90, matched)
    mod_tok = next((t for t in toks if t in _MODERATE_VERBS), "") or next((p for p in sub_toks if p in _MODERATE_VERBS), "")
    if mod_tok:
        return ActionRiskAssessment(ActionRiskClass.MODERATE, 0.85, 0.50, mod_tok)

    head_tok = toks[0]
    head_lead = head_tok.split("_", 1)[0] if "_" in head_tok else head_tok
    if head_tok in _LOW_VERBS_AND_PREDICATES or head_lead in _LOW_VERBS_AND_PREDICATES:
        return ActionRiskAssessment(ActionRiskClass.LOW, 0.90, 0.10, head_tok)

    if fast_lexical and vector is None:
        risk_cls, conf = _fast_lexical_fallback(seg)
    else:
        eff_assessor = assessor or SemanticRiskAssessor.get_instance()
        risk_cls, conf = eff_assessor.semantic_fallback(seg, vector=vector)
    cost = 0.90 if risk_cls is ActionRiskClass.CRITICAL else (0.50 if risk_cls is ActionRiskClass.MODERATE else 0.10)
    return ActionRiskAssessment(risk_cls, conf, cost, "")


def classify_action_risk(
    action: str,
    entity: str = "",
    vector: Any | None = None,
    assessor: SemanticRiskAssessor | None = None,
    *,
    fast_lexical: bool = False,
) -> ActionRiskAssessment:
    """Typed action-grammar + semantic risk classifier (zero substring/prefix traps)."""
    _ = entity
    folded = _fold_ascii(str(action or "")).strip()
    if not folded:
        return ActionRiskAssessment(ActionRiskClass.MODERATE, 0.30, 0.50, "")

    if ":" not in folded:
        return _classify_segment(folded, vector=vector, assessor=assessor, fast_lexical=fast_lexical)

    segments = [part.strip() for part in folded.split(":")]
    if not segments[0]:
        return ActionRiskAssessment(ActionRiskClass.MODERATE, 0.30, 0.50, "")
    best = _classify_segment(segments[0], vector=vector, assessor=assessor, fast_lexical=fast_lexical)
    for idx, seg in enumerate(segments[1:], start=1):
        if not seg:
            continue
        seg_res = _classify_segment(
            seg,
            vector=(vector if idx == len(segments) - 1 else None),
            assessor=assessor,
            fast_lexical=fast_lexical,
        )
        if _RISK_RANK[seg_res.risk_class] > _RISK_RANK[best.risk_class]:
            best = seg_res
    return best


__all__ = [
    "ActionRiskAssessment",
    "SemanticRiskAssessor",
    "classify_action_risk",
]
