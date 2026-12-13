"""Ring 3 (cognition): Epistemic Conflict Arbitration & Identity-First Supersession."""
from __future__ import annotations

import math
import re
import sqlite3
import threading
from collections.abc import Mapping
from functools import lru_cache
from typing import Any, TypedDict

from atlas_memory.cognition.nlp import LanguageAssetManager, _bilingual_stem, _heuristic_stem_fallback, warm_epistemic_pos_cache
from atlas_memory.math.inference import BayesianPrecisionTensor
from atlas_memory.math.symbolic import check_consistency_smt
from atlas_memory.spec.bus import (
    EpistemicStatus,
    SmtClaim,
    is_active_status,
    is_record_active,
    record_epistemic_status,
)
from atlas_memory.spec.models import ArbitrationCandidate, ArbitrationResult, resolve_score
from atlas_memory.spec.protocols import bind_write_hooks
from atlas_memory.spec.protocols import emit_log_event as log_event
from atlas_memory.spec.text import (
    DomainProfileRegistry,
    EpistemicCoordinate,
    normalize_eav_key,
    normalize_stored_text,
)

"""
"""




EXCLUSIVITY_WORDS: set[str] = {
    "wyłącznie", "tylko", "jedynie", "sole", "solely", "exclusively", "only",
}

PROHIBITION_WORDS: set[str] = {
    "nie", "not", "brak", "never", "nigdy", "zabronione", "zabronił", "zabrania",
    "zakaz", "zakazane", "odrzucona", "bypasses", "usunięty", "forbid",
    "forbidden", "prohibited", "disallow", "disallowed", "bez", "zabraniać", "zabroniony",
}

AFFIRMATIVE_WORDS: set[str] = {
    "uses", "używa", "używać", "używamy", "is", "jest", "requires", "enabled", "active",
    "zawsze", "always", "allow", "allowed", "wykonujemy", "zezwala", "pozwala", "zezwól",
    "stosujemy", "stosuje", "stosować", "dozwolone", "dozwolony", "dozwolona", "wykonaj",
}

CONTROL_WORDS: set[str] = EXCLUSIVITY_WORDS | PROHIBITION_WORDS | AFFIRMATIVE_WORDS

# ── Polskie i angielskie słowa stopu (ładowane z LanguageAssetManager z ochroną polarności) ───
STOP_WORDS: set[str] = (
    LanguageAssetManager.get_instance().get_combined_stopwords(("pl", "en"))
    - (EXCLUSIVITY_WORDS | PROHIBITION_WORDS)
)

# ── Słownictwo dziedzinowe i ogólne ──────────────────────────────────────────
GENERIC_WORDS: set[str] = {
    "narzędzia", "narzędzie", "narzędzi", "tool", "tools", "funkcja", "funkcji",
    "metoda", "metody", "sposób", "sposobu", "kod", "kodu", "rzecz", "rzeczy",
    "rule", "state", "fact", "config", "system", "memory", "atlas", "test",
    "variable", "item", "default", "wartość", "parametr", "opcja", "użytkownika",
    "action", "task", "preference", "sensor", "architecture",
}

def _load_developer_tools() -> set[str]:
    try:
        tools = DomainProfileRegistry.get_instance().get_all_developer_tools()
        if tools:
            return set(tools)
    except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
        log_event('cognitive', 'DEBUG', 'Failed to load developer tools from registry: %s', exc)
    return set()

DEVELOPER_TOOLS: set[str] = _load_developer_tools()
_DEVELOPER_TOOLS_LOCK = threading.Lock()


class _LexiconProfileListener:
    """Subscriber for DomainProfileRegistry reload events."""

    def on_profiles_reloaded(self) -> None:
        new_tools = _load_developer_tools()
        with _DEVELOPER_TOOLS_LOCK:
            removed = DEVELOPER_TOOLS - new_tools
            DEVELOPER_TOOLS.update(new_tools)
            if removed:
                DEVELOPER_TOOLS.difference_update(removed)

_lexicon_listener = _LexiconProfileListener()
try:
    DomainProfileRegistry.get_instance().subscribe(_lexicon_listener)
except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as _exc:
    log_event('cognitive', 'DEBUG', 'Failed to subscribe lexicon to DomainProfileRegistry: %s', _exc)

ACTION_PREFIXES: tuple[str, ...] = (
    "wdraż", "deploy", "instal", "urucham", "commit", "push", "merge",
    "budow", "build", "test", "zapis", "sync", "read", "writ", "zarządz",
    "edycj", "logow", "pobier", "usuw", "dostęp", "access", "stor",
)

ENVIRONMENT_TOKENS: set[str] = {
    "staging", "prod", "production", "dev", "development", "test", "testing", "local",
}

FUNCTIONAL_SLOTS: set[str] = {
    "port", "ip", "status", "version", "email", "role", "active", "engine",
    "host", "state", "mode", "protocol", "timeout", "ttl", "temperature",
    "speed", "name", "license", "branch_strategy", "file_ops", "auth",
}

KNOWN_NAMESPACES: set[str] = {
    "fact", "rule", "temp", "user", "system", "config", "session",
    "agent", "state", "service", "preference", "constraint", "metric",
    "observation", "incident", "probe", "sop", "atlas", "action", "architecture",
}

@lru_cache(maxsize=4096)
def polish_stem(word: str) -> str:
    """Stem Polish words via canonical _bilingual_stem from core.linguistics."""
    w = str(word or "").lower().strip()
    if not w:
        return ""
    if w.startswith(("zewnątrz", "zewnętrz")):
        return "zewnątrz"
    return _bilingual_stem(w)

def extract_tokens(text: str) -> set[str]:
    """Extract alphanumeric tokens (length >= 3) excluding stop words."""
    return {
        t for t in re.findall(r'[a-zA-Z0-9ąćęłńóśźżĄĆĘŁŃÓŚŹŻ]{3,}', text.lower())
        if t not in STOP_WORDS
    }

def extract_stems(tokens: set[str]) -> set[str]:
    """Extract Polish stems from token set."""
    return {polish_stem(t) for t in tokens}

def extract_prohibited_terms(text: str) -> set[str]:
    """Extract target words directly governed by explicit prohibition phrasing."""
    clauses = re.split(r'[\.\;\,\n\|—–\(\)]', text)
    prohibited: set[str] = set()
    explicit_prohib = {
        "zakaz", "zakazane", "zabronione", "zabrania", "zabronił", "nigdy", "never",
        "forbid", "forbidden", "prohibited", "disallow", "disallowed", "zabraniać", "zabroniony",
    }
    for clause in clauses:
        words = re.findall(r'[a-zA-Z0-9ąćęłńóśźżĄĆĘŁŃÓŚŹŻ]{3,}', clause.lower())
        for idx, w in enumerate(words):
            is_prohib = (w in explicit_prohib) or (
                w in ("nie", "not") and idx + 1 < len(words) and words[idx + 1] in (
                    "wolno", "zezwala", "pozwala", "należy", "używa", "używać", "używaj", "loguj", "uruchamiaj",
                )
            )
            if is_prohib:
                start_offset = 2 if w in ("nie", "not") else 1
                for next_w in words[idx + start_offset: idx + start_offset + 5]:
                    if (
                        next_w not in STOP_WORDS
                        and next_w not in PROHIBITION_WORDS
                        and next_w not in GENERIC_WORDS
                    ):
                        prohibited.add(next_w)
    return prohibited

def extract_exclusive_target(text: str) -> set[str]:
    """Extract target entities or tools bound to exclusivity modifiers."""
    targets: set[str] = set()
    pattern = r'(?:wyłącznie|tylko|jedynie|solely|exclusively|only)\s+(?:przez|za\s+pomocą|via|through|in|w\s+języku|w|jako|dla)?\s*([a-zA-Z0-9ąćęłńóśźżĄĆĘŁŃÓŚŹŻ\s]{3,35})'
    context_delims = re.compile(r'\b(?:w|we|na|dla|z|ze|od|do|podczas|przed|po|oraz|i|a|ale|gdy)\b|[;,.:()"\']')
    for m in re.finditer(pattern, text.lower()):
        matched_phrase = m.group(1)
        head_part = context_delims.split(matched_phrase, maxsplit=1)[0].strip()
        sub_tokens = extract_tokens(head_part if head_part else matched_phrase) - CONTROL_WORDS - GENERIC_WORDS
        targets |= sub_tokens
    return targets

def extract_governed_action(tokens: set[str]) -> set[str]:
    """Identify action verbs from known stem prefixes."""
    prefixes = tuple(ACTION_PREFIXES)
    return {t for t in tokens if polish_stem(t).startswith(prefixes)}

_BARE_NAMESPACE_TOKENS: frozenset[str] = frozenset({
    "module", "hermes", "sop", "axiom", "domain", "probe", "attention",
    "concept", "fact", "rule", "work", "user_rule", "preference", "constraint",
})

def _normalize_subject_id(sub: str) -> str:
    """Normalizes subject identifier or EAV key for ontological identity comparison."""
    s = str(sub or "").strip()
    if not s:
        return ""
    if ":" in s:
        try:
            return normalize_eav_key(s)
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            log_event("cognitive.conflict_arbiter", "DEBUG", "_normalize_subject_id fallback: %s", exc)
            return s.lower()
    return s.lower()

def _match_observation_target(
    clean_fals: str,
    incoming_sub: str,
    incoming_pred: str,
    existing_sub: str,
    existing_pred: str,
    incoming_key: str,
    existing_key: str,
) -> bool:
    m_obs = re.search(
        r"contradictory_observation\s*\(\s*([^,\)]+)\s*,\s*([^\)]+)\s*\)",
        clean_fals,
        re.IGNORECASE,
    )
    if not m_obs:
        return True

    f_sub = _normalize_subject_id(m_obs.group(1))
    f_pred = m_obs.group(2).strip().lower()
    in_s = _normalize_subject_id(incoming_sub or incoming_key)
    ex_s = _normalize_subject_id(existing_sub or existing_key)
    in_k = _normalize_subject_id(incoming_key)
    ex_k = _normalize_subject_id(existing_key)
    in_p = incoming_pred.strip().lower()
    ex_p = existing_pred.strip().lower()

    if in_s and ex_s and in_s != ex_s:
        return False

    if in_k and ex_k and in_k != ex_k:
        coord_in = EpistemicCoordinate.from_key(in_k)
        coord_ex = EpistemicCoordinate.from_key(ex_k)
        if coord_in.entity_root.lower() != coord_ex.entity_root.lower():
            return False
        if f_sub in _BARE_NAMESPACE_TOKENS and in_k != ex_k:
            return False

    if f_sub:
        target_matches = (
            (in_k and f_sub == in_k)
            or (in_s and f_sub == in_s)
            or (ex_k and f_sub == ex_k)
        )
        if not target_matches:
            return False

    if f_pred and in_p and f_pred != in_p and f_pred != ex_p:
        return False

    return True

def _match_confidence_threshold(clean_fals: str, incoming_conf: float) -> tuple[bool, str]:
    m_conf = re.search(r"conf(?:idence)?\s*(>=|>)\s*([0-9]*\.?[0-9]+)", clean_fals, re.IGNORECASE)
    if m_conf:
        op = m_conf.group(1).strip()
        try:
            threshold = float(m_conf.group(2))
        except ValueError:
            threshold = 0.5
        if threshold >= 1.0:
            return float(incoming_conf) >= 1.0, clean_fals
        if op == ">=":
            return float(incoming_conf) >= threshold, clean_fals
        return float(incoming_conf) > threshold, clean_fals

    if "contradictory_observation" in clean_fals:
        if float(incoming_conf) >= 0.70:
            return True, clean_fals

    return False, ""


def evaluate_falsifier(
    falsifier_str: str | None,
    incoming_val: Any,
    incoming_conf: float,
    existing_val: Any,
    incoming_sub: str = "",
    incoming_pred: str = "",
    existing_sub: str = "",
    existing_pred: str = "",
    incoming_key: str = "",
    existing_key: str = "",
) -> tuple[bool, str]:
    """V200/V205/V317: Aktywny egzekutor falsyfikacji Popperowskiej (bez pułapek substringowych)."""
    if not falsifier_str or not isinstance(falsifier_str, str):
        return False, ""

    clean_fals = falsifier_str.strip()
    norm_in_val = normalize_stored_text(str(incoming_val if incoming_val is not None else "")).strip()
    norm_ex_val = normalize_stored_text(str(existing_val if existing_val is not None else "")).strip()
    if norm_in_val == norm_ex_val:
        return False, ""

    if not _match_observation_target(
        clean_fals, incoming_sub, incoming_pred, existing_sub, existing_pred, incoming_key, existing_key
    ):
        return False, ""

    matched_conf, reason = _match_confidence_threshold(clean_fals, incoming_conf)
    if matched_conf:
        return True, reason

    m_val = re.search(r"(?:value|val|state)\s*(?:==|is|=)\s*['\"]?([^'\"]+)['\"]?", clean_fals, re.IGNORECASE)
    if m_val:
        target_val = m_val.group(1).strip().lower()
        if norm_in_val.lower() == target_val and float(incoming_conf) >= 0.60:
            return True, clean_fals

    if norm_in_val.lower() == clean_fals.lower() and float(incoming_conf) >= 0.60:
        return True, clean_fals

    return False, ""

_TRANSPORT_PREFIX_RE = re.compile(r"^(?:user_explicit|agent_inference|external_doc|conversation|user|agent|external):\s*", re.IGNORECASE)
_VERSION_RE = re.compile(r"\bv\d+(?:\.\d+)*(?:-[a-z0-9]+)?\b", re.IGNORECASE)
_ISO_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}(?:[t\s]\d{2}:\d{2}(?::\d{2})?)?\b", re.IGNORECASE)
_DOTTED_DATE_RE = re.compile(r"\b\d{1,2}\.\d{1,2}(?:\.\d{1,4})?\b")
_HEX_HASH_RE = re.compile(r"\b[0-9a-f]{7,40}\b", re.IGNORECASE)
_KV_ASSIGN_RE = re.compile(r"\b[a-z_][a-z0-9_]{1,30}=([0-9a-f]{7,40})\b", re.IGNORECASE)
_SEPARATORS_RE = re.compile(r"[\s(),=:/|++]+")

def entity_root(subject: Any) -> str:
    """Single canonical source of truth for the entity root of a memory key or subject."""
    raw = str(subject or "").strip()
    if not raw:
        return ""
    if ":" in raw and " " not in raw and "(" not in raw:
        try:
            return EpistemicCoordinate.from_key(raw).entity_root
        except (ValueError, KeyError, AttributeError) as exc:
            log_event("cognitive.conflict_arbiter", "DEBUG", "entity_root coordinate parse fallback: %s", exc)

    raw_clean = raw.lower()
    raw_clean = _TRANSPORT_PREFIX_RE.sub("", raw_clean)
    raw_clean = _VERSION_RE.sub(" ", raw_clean)
    raw_clean = _ISO_DATE_RE.sub(" ", raw_clean)
    raw_clean = _DOTTED_DATE_RE.sub(" ", raw_clean)
    raw_clean = _KV_ASSIGN_RE.sub(" ", raw_clean)
    raw_clean = _HEX_HASH_RE.sub(" ", raw_clean)
    raw_clean = _SEPARATORS_RE.sub(" ", raw_clean)
    return raw_clean.strip()

MULTI_VALUED_SLOTS: frozenset[str] = frozenset({
    "tags", "tag", "allowed_users", "users", "members", "roles", "items",
    "dependencies", "plugins", "features", "scopes", "permissions",
})

class EpistemicDecisionKernel:
    """Jedno Jądro Prawdy EAV (F4) wspólne dla ConflictArbitera (online) i DeclarativeConsolidatora (offline).

    Orzeka: 'supersede' | 'accept' | 'warn_conflict'.
    Gwarantuje nienaruszalność granicy encji (`entity_root`) oraz współistnienie slotów wielowartościowych.
    """

    @staticmethod
    def is_same_eav_axis(incoming_key: str, existing_key: str) -> bool:
        """V330-B (F-03): SEMANTYCZNA oś wyłączności = współrzędna EAV (bez leksykalnych tabel).

        Dwa klucze leżą na tej samej osi, gdy ich EpistemicCoordinate (namespace,
        entity_root, slot) jest identyczna LUB gdy kluce sa identyczne. Fallback
        (nieparsowalny klucz) = rownosc surowych kluczy; NIGDY nie opiera sie na
        blacklistach/regex fraz — detekcja sygnalu pozostaje leksykalna, decyzja nie.
        """
        k_in = str(incoming_key or "").strip().lower()
        k_ex = str(existing_key or "").strip().lower()
        if not k_in or not k_ex:
            return False
        if k_in == k_ex:
            return True
        try:
            coord_in = EpistemicCoordinate.from_key(incoming_key)
            coord_ex = EpistemicCoordinate.from_key(existing_key)
        except (ValueError, KeyError, AttributeError):
            return False
        return bool(
            coord_in.namespace.lower() == coord_ex.namespace.lower()
            and coord_in.entity_root.lower() == coord_ex.entity_root.lower()
            and coord_in.slot.lower() == coord_ex.slot.lower()
        )

    @staticmethod
    def is_multi_valued_slot(coord: EpistemicCoordinate) -> bool:
        if coord.namespace == "mnemosyne":
            parts = coord.raw_key.lower().split(":")
            if len(parts) >= 2 and parts[1] in ("wm", "gist", "ep"):
                return True
        slot_tokens = set(coord.slot.lower().replace(":", "_").split("_")) | {
            coord.slot.lower(),
            coord.entity_id.lower(),
        }
        return bool(slot_tokens & MULTI_VALUED_SLOTS)

    @staticmethod
    def _predicate_slot_of(key: Any) -> tuple[str, str]:
        """Rozdziela klucz EAV na (baza encji, kwalifikator predykatu)."""
        raw = str(key or "").strip()
        base, _, leaf = raw.rpartition(":")
        return base, leaf

    @classmethod
    def orthogonal_predicate_slots(cls, incoming_key: str, existing_key: str) -> bool:
        """V327-C: rodzeństwo predykatów tej samej encji = różne tożsamości faktu.

        Klucz kwalifikowany predykatem ma postać `<baza encji>:<predykat>` (gramatyka
        EAV `_handle_commit_observation` / remember z predykatem). Gdy baza jest ta sama,
        a kwalifikatory się różnią, zapisy współistnieją — żaden nie może wygasić drugiego.
        Wymagane co najmniej 3 segmenty, by nie ruszać gołych kluczy dwusegmentowych.
        """
        for k in (incoming_key, existing_key):
            if len([s for s in str(k or "").split(":") if s]) < 3:
                return False
        in_base, in_leaf = cls._predicate_slot_of(incoming_key)
        ex_base, ex_leaf = cls._predicate_slot_of(existing_key)
        if not in_base or not in_leaf or not ex_leaf:
            return False
        return in_base == ex_base and in_leaf != ex_leaf

    @classmethod
    def can_supersede(
        cls,
        incoming_key: str,
        existing_key: str,
        is_explicit_supersede: bool = False,
    ) -> bool:
        if incoming_key == existing_key:
            return True
        coord_in = EpistemicCoordinate.from_key(incoming_key)
        coord_ex = EpistemicCoordinate.from_key(existing_key)
        # Never allow cross-key supersession across distinct module:*, hermes:* or mnemosyne:* roots
        if coord_in.namespace in ("module", "hermes", "mnemosyne") or coord_ex.namespace in ("module", "hermes", "mnemosyne"):
            if coord_in.entity_root.lower() != coord_ex.entity_root.lower():
                return False
        if is_explicit_supersede:
            return True
        if coord_in.entity_root != coord_ex.entity_root:
            return False
        if cls.orthogonal_predicate_slots(incoming_key, existing_key):
            return False
        if cls.is_multi_valued_slot(coord_in) or cls.is_multi_valued_slot(coord_ex):
            return False
        return True

    @classmethod
    def decide(
        cls,
        incoming_key: str,
        existing_key: str,
        *,
        is_user_explicit: bool,
        incoming_conf: float,
        existing_conf: float,
        conf_threshold: float,
        best_score: float,
        reason: str,
        is_explicit_supersede: bool = False,
        is_rule_melted: bool = False,
        incoming_source: str = "user_explicit",
        existing_source: str = "agent_inference",
        precision_tensor: BayesianPrecisionTensor | None = None,
    ) -> str:
        """Zwraca 'supersede' | 'accept' | 'warn_conflict'."""
        coord_in = EpistemicCoordinate.from_key(incoming_key)
        coord_ex = EpistemicCoordinate.from_key(existing_key)
        if incoming_key != existing_key and (cls.is_multi_valued_slot(coord_in) or cls.is_multi_valued_slot(coord_ex)):
            return "accept"

        can_auto = cls.can_supersede(incoming_key, existing_key, is_explicit_supersede=is_explicit_supersede)
        has_topic_match = bool(best_score >= 35.0 or incoming_key == existing_key)

        tensor = precision_tensor or BayesianPrecisionTensor()
        lambda_in = tensor.compute_lambda(incoming_source, incoming_conf)
        lambda_ex = tensor.compute_lambda(existing_source, existing_conf)
        has_precision_advantage = bool(lambda_in >= lambda_ex or incoming_conf >= existing_conf)

        is_rule_melted_supersede = bool(
            is_rule_melted
            and can_auto
            and incoming_conf >= 0.70
            and (has_topic_match or incoming_key == existing_key)
        )

        if (is_explicit_supersede and can_auto) or is_rule_melted_supersede or (
            is_user_explicit
            and incoming_conf >= conf_threshold
            and has_precision_advantage
            and can_auto
            and (
                incoming_key == existing_key
                or (
                    has_topic_match
                    and reason in (
                        "exclusivity_collision",
                        "exclusivity_violation",
                        "semantic_contradiction",
                        "prohibition_contradiction",
                        "functional_slot_revision",
                    )
                )
            )
        ):
            return "supersede"

        if reason == "confidence_inversion" or best_score >= 35.0:
            return "warn_conflict"
        return "accept"

_GENERIC_AND_TOOL_STEMS: frozenset[str] = frozenset(
    {_heuristic_stem_fallback(g) for g in (GENERIC_WORDS | DEVELOPER_TOOLS)}
    | {g.lower() for g in (GENERIC_WORDS | DEVELOPER_TOOLS)}
)

class LexicalProfileDict(TypedDict, total=False):
    """Typed lexical profile extracted by arbiter rules."""

    tokens: set[str]
    _prefixes: tuple[str, ...]
    topic_tokens: set[str]
    topic_stems: set[str]
    specific_tokens: set[str]
    specific_stems: set[str]
    has_excl: bool
    has_prohib: bool
    has_aff: bool
    prohibited: set[str]
    prohib_stems: set[str]
    excl_targets: set[str]
    gov_actions: set[str]
    tools: set[str]
    env: set[str]
    is_user_explicit: bool
    source_trust_mean: float


def build_incoming_lexical_profile(
    key: str,
    val_str: str,
    confidence: float,
    metadata: Mapping[str, str | float | int | bool | list[str] | set[str] | None],
    confidence_threshold: float,
) -> LexicalProfileDict:
    """Ekstraktuje profil leksykalny zapisu przychodzącego."""
    if len(val_str) >= 120:
        warm_epistemic_pos_cache(val_str)
    full_str = f"{key} {val_str}"
    tokens = extract_tokens(full_str)
    topic_tokens = tokens - CONTROL_WORDS
    topic_stems = extract_stems(topic_tokens)
    specific_tokens = topic_tokens - GENERIC_WORDS - DEVELOPER_TOOLS
    specific_stems = topic_stems - _GENERIC_AND_TOOL_STEMS
    prohibited = extract_prohibited_terms(full_str)

    source_type = str(metadata.get("source_type") or metadata.get("source") or "user_explicit")
    is_user_explicit = (
        source_type == "user_explicit"
        or (confidence >= confidence_threshold and source_type != "agent_inference")
    )

    return {
        "tokens": tokens,
        "_prefixes": tuple(dict.fromkeys(t[:3] for t in tokens if len(t) >= 3)),
        "topic_tokens": topic_tokens,
        "topic_stems": topic_stems,
        "specific_tokens": specific_tokens,
        "specific_stems": specific_stems,
        "has_excl": bool(tokens & EXCLUSIVITY_WORDS),
        "has_prohib": bool(tokens & PROHIBITION_WORDS),
        "has_aff": bool(tokens & AFFIRMATIVE_WORDS),
        "prohibited": prohibited,
        "prohib_stems": extract_stems(prohibited),
        "excl_targets": extract_exclusive_target(full_str),
        "gov_actions": extract_governed_action(topic_tokens),
        "tools": {t for t in tokens if t in DEVELOPER_TOOLS},
        "env": {p for p in key.split(":") if p in ENVIRONMENT_TOKENS} | {t for t in tokens if t in ENVIRONMENT_TOKENS},
        "is_user_explicit": is_user_explicit,
    }

def build_existing_lexical_profile(ex_k: str, ex_val_lower: str) -> LexicalProfileDict:
    """Profil leksykalny istniejącego rekordu (lustrzany do build_incoming_lexical_profile)."""
    full_ex = f"{ex_k} {ex_val_lower}"
    ex_tokens = extract_tokens(full_ex)
    ex_topic_tokens = ex_tokens - CONTROL_WORDS
    ex_topic_stems = extract_stems(ex_topic_tokens)
    ex_specific_tokens = ex_topic_tokens - GENERIC_WORDS - DEVELOPER_TOOLS
    ex_specific_stems = ex_topic_stems - _GENERIC_AND_TOOL_STEMS
    ex_prohibited = extract_prohibited_terms(full_ex)
    return {
        "tokens": ex_tokens,
        "topic_tokens": ex_topic_tokens,
        "topic_stems": ex_topic_stems,
        "specific_tokens": ex_specific_tokens,
        "specific_stems": ex_specific_stems,
        "has_excl": bool(ex_tokens & EXCLUSIVITY_WORDS),
        "has_prohib": bool(ex_tokens & PROHIBITION_WORDS),
        "has_aff": bool(ex_tokens & AFFIRMATIVE_WORDS),
        "prohibited": ex_prohibited,
        "prohib_stems": extract_stems(ex_prohibited),
        "excl_targets": extract_exclusive_target(full_ex),
        "gov_actions": extract_governed_action(ex_topic_tokens),
        "tools": {t for t in ex_tokens if t in DEVELOPER_TOOLS},
        "env": {p for p in ex_k.split(":") if p in ENVIRONMENT_TOKENS} | {t for t in ex_tokens if t in ENVIRONMENT_TOKENS},
    }

class ConflictArbiter:
    """Arbiter konfliktów wiedzy i spójności przekonań."""

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        active_sensing_engine: Any | None = None,
        precision_tensor: BayesianPrecisionTensor | None = None,
    ) -> None:
        self.config = dict(config or {})
        self.confidence_threshold = float(self.config.get("confidence_threshold", 0.95))
        self.high_score_threshold = float(self.config.get("high_score_threshold", 35.0))
        self.precision_tensor = precision_tensor if precision_tensor is not None else BayesianPrecisionTensor()
        self.active_sensing_engine: Any | None = active_sensing_engine

    @staticmethod
    def _predicate_identity(metadata: dict[str, Any] | None) -> str:
        """Kwalifikator predykatu zapisu z metadanych EAV (pusty, gdy goły fakt encji)."""
        meta = metadata or {}
        return str(meta.get("predicate") or "").strip().lower()

    def _orthogonal_predicate_slots(self, in_key: str, in_meta: Any, ex_key: str, ex_meta: Any) -> bool:
        """V327-C: identyczność faktu = (entity_key, predicate), nie encja.

        Rodzeństwo kwalifikowanych predykatem slotów tej samej encji (gramatyka
        `<encja>:<predykat>`) NIE jest kolizją: różne predykaty współistnieją jako
        odrębne aktywne fakty zamiast nadpisywać się rewizją rev 0->1->2.
        """
        in_pred = self._predicate_identity(in_meta)
        ex_pred = self._predicate_identity(ex_meta)
        if not in_pred or not ex_pred or in_pred == ex_pred:
            return False
        return EpistemicDecisionKernel.orthogonal_predicate_slots(in_key, ex_key)

    def _overlap_measures(self, incoming: Any, exp: Any) -> dict[str, Any]:
        token_overlap = (incoming["topic_tokens"] & exp["topic_tokens"]) - GENERIC_WORDS
        stem_overlap = (incoming["topic_stems"] & exp["topic_stems"]) - _GENERIC_AND_TOOL_STEMS
        specific_overlap = incoming["specific_tokens"] & exp["specific_tokens"]
        specific_stem_overlap = incoming["specific_stems"] & exp["specific_stems"]
        in_meaningful = incoming["specific_tokens"] | incoming["specific_stems"]
        ex_meaningful = exp["specific_tokens"] | exp["specific_stems"]
        shorter_len = max(1, min(len(in_meaningful), len(ex_meaningful)))
        overlap_count = len(specific_overlap | specific_stem_overlap)
        return {
            "token_overlap": token_overlap,
            "stem_overlap": stem_overlap,
            "specific_overlap": specific_overlap,
            "specific_stem_overlap": specific_stem_overlap,
            "overlap_count": overlap_count,
            "overlap_density": overlap_count / shorter_len,
        }

    def _base_cross_score(self, ctx: Any) -> float:
        score = 0.0
        key, ex_k = ctx["key"], ctx["ex_k"]
        if ctx["same_ns"]:
            score += 50.0
        rule_prefixes = ("rule:", "user_rule:", "preference:", "constraint:")
        is_in_rule = key.startswith(rule_prefixes)
        is_ex_rule = ex_k.startswith(rule_prefixes)

        is_rule_melted = False
        ase = ctx.get("active_sensing_engine")
        if is_ex_rule and ase is not None:
            coord_ex = EpistemicCoordinate.from_key(ex_k)
            if hasattr(ase, "is_entity_critical"):
                if ase.is_entity_critical(coord_ex.entity_id) or ase.is_entity_critical(ex_k):
                    is_rule_melted = True
                    is_ex_rule = False

        ctx["is_ex_rule"] = is_ex_rule
        ctx["is_rule_melted"] = is_rule_melted
        if is_in_rule and is_ex_rule:
            score += 35.0
        elif is_ex_rule:
            score += 15.0
        elif is_rule_melted:
            score += 25.0
        if ex_k.startswith("mnemosyne:"):
            score -= 40.0
        ov = ctx["ov"]
        score += 15.0 * len(ov["specific_overlap"])
        score += 10.0 * len(ov["specific_stem_overlap"])
        score += 5.0 * len(ov["token_overlap"])
        ex_source = str(ctx.get("ex_meta", {}).get("source_type") or ctx.get("ex_meta", {}).get("source") or "agent_inference")
        tensor = ctx.get("precision_tensor") or BayesianPrecisionTensor()
        lambda_ex = tensor.compute_lambda(ex_source, ctx["ex_conf"])
        score += min(15.0, lambda_ex * 5.0)
        return score

    def _scan_cross_key(self, ex_k, ex_val, ex_val_lower, ex_conf, ex_meta, key, val, incoming):
        if self._skip_episodic(ex_k):
            return None

        hermes_prefixes = ("hermes:memory_md:", "hermes:user_md:", "memory_md:", "user_md:")
        knowledge_prefixes = ("concept:", "fact:", "state:")
        if (key.startswith(knowledge_prefixes) and ex_k.startswith(hermes_prefixes)) or (
            key.startswith(hermes_prefixes) and ex_k.startswith(knowledge_prefixes)
        ):
            return None

        meta_prefixes = (
            "hermes:memory_md:", "hermes:user_md:", "hermes:runtime:",
            "module:", "probe:", "attention:", "memory_md:", "user_md:",
        )
        p_in = next((p for p in meta_prefixes if key.startswith(p)), None)
        p_ex = next((p for p in meta_prefixes if ex_k.startswith(p)), None)
        if p_in or p_ex:
            if p_in != p_ex:
                return None
            leaf_in = key[len(p_in):].strip().lower()
            leaf_ex = ex_k[len(p_ex):].strip().lower()
            if leaf_in != leaf_ex:
                return None

        exp = self._existing_profile(ex_k, ex_val_lower)

        if self._orthogonal_envs(incoming["env"], exp["env"]):
            return None

        coord_in = EpistemicCoordinate.from_key(key)
        coord_ex = EpistemicCoordinate.from_key(ex_k)

        if ex_k != key and (
            EpistemicDecisionKernel.is_multi_valued_slot(coord_in)
            or EpistemicDecisionKernel.is_multi_valued_slot(coord_ex)
        ):
            return None

        same_ns = self._same_namespace(key, ex_k, coord_in, coord_ex)
        same_entity_root = (
            coord_in.namespace == coord_ex.namespace
            and coord_in.entity_root.lower() == coord_ex.entity_root.lower()
        )

        if self._orthogonal_tools(incoming["tools"], exp["tools"], same_ns):
            return None

        ov = self._overlap_measures(incoming, exp)
        has_topic = self._has_topic_overlap(ov, same_ns)

        shared_prohib = (incoming["prohibited"] & exp["prohibited"]) | {
            t for t in incoming["prohibited"] if polish_stem(t) in exp["prohib_stems"]
        }
        if self._consensus_agreement(incoming, exp, shared_prohib):
            return None

        if not has_topic and not self._action_polarity_fallback(incoming, exp):
            return None

        ctx = {
            "key": key, "ex_k": ex_k, "val": val, "ex_val": ex_val,
            "ex_conf": ex_conf, "ex_meta": ex_meta, "same_ns": same_ns,
            "same_entity_root": same_entity_root,
            "ov": ov, "shared_prohib": shared_prohib, "in": incoming, "ex": exp,
            "active_sensing_engine": self._get_active_sensing_engine(),
            "precision_tensor": self._get_precision_tensor(),
        }
        candidate_score = self._base_cross_score(ctx)
        found = self._first_semantic_conflict(ctx)
        if found is None:
            return None
        payload, bonus = found
        is_rule_melted = ctx.get("is_rule_melted", False)
        cand_meta = dict(ex_meta or {})
        if is_rule_melted:
            cand_meta["is_rule_melted"] = True
        return ArbitrationCandidate(
            key=ex_k,
            score=candidate_score + bonus,
            reason=payload["reason"],
            conflict_type=payload.get("conflict_type"),
            conflicting_fact=payload.get("conflicting_fact"),
            incoming_claim=payload.get("incoming_claim"),
            overlapping_terms=list(payload.get("overlapping_terms") or []),
            message=payload.get("message"),
            confidence=ex_conf,
            metadata=cand_meta,
        )

    def _get_precision_tensor(self) -> BayesianPrecisionTensor:
        return self.precision_tensor

    @property
    def active_sensing(self) -> Any | None:
        return self.active_sensing_engine

    @active_sensing.setter
    def active_sensing(self, val: Any) -> None:
        self.active_sensing_engine = val

    def _get_active_sensing_engine(self) -> Any | None:
        return self.active_sensing_engine

    def generate_candidates(
        self,
        key: str,
        val: Any,
        confidence: float,
        metadata: Mapping[str, str | float | int | bool | list[str] | set[str] | None],
        existing_items: Mapping[str, str | float | int | bool | list[str] | dict[str, str | float | int | bool | list[str] | None] | None],
    ) -> list[ArbitrationCandidate]:
        """Stage 1: Scan existing items and compute candidate conflict scores."""
        items_snapshot = dict(existing_items or {})
        candidates: list[ArbitrationCandidate] = []
        val_str = str(val).lower() if val is not None else ""
        incoming = self._incoming_profile(key, val_str, confidence, metadata)
        incoming["source_trust_mean"] = resolve_score((metadata or {}).get("source_trust_mean"), default=0.5)
        coord_in = EpistemicCoordinate.from_key(key)
        is_mv_in = EpistemicDecisionKernel.is_multi_valued_slot(coord_in)
        is_isolated_stream = key.startswith(("mnemosyne:wm:", "mnemosyne:gist:", "mnemosyne:ep:"))
        scan_items = (
            ((key, items_snapshot[key]),) if key in items_snapshot else ()
        ) if (is_mv_in or is_isolated_stream) else tuple(items_snapshot.items())
        for ex_k, item in scan_items:
            if ex_k != key and (
                ex_k.startswith(("mnemosyne:wm:", "mnemosyne:gist:", "mnemosyne:ep:"))
                or (not key.startswith("hermes:") and ex_k.startswith(("hermes:memory_md:", "hermes:user_md:")))
                or (key.startswith("fact:") and ex_k.startswith(("module:", "sop:")))
                or (not key.startswith("sop:") and ex_k.startswith("sop:"))
                or (key.startswith("sop:") and not ex_k.startswith("sop:"))
            ):
                continue
            cand = self._scan_existing_item(
                ex_k, item, key, val, val_str, confidence, metadata, incoming
            )
            if cand is not None:
                candidates.append(cand)
        candidates.sort(key=lambda c: c.score, reverse=True)
        return candidates

    def _incoming_profile(
        self, key: str, val_str: str, confidence: float, metadata: dict[str, Any]
    ) -> dict[str, Any]:
        return build_incoming_lexical_profile(key, val_str, confidence, metadata, self.confidence_threshold)

    @staticmethod
    def _z3_active_items(items: dict[str, dict[str, Any]] | None) -> tuple[SmtClaim, ...]:
        """Typed SMT pre-filter: build canonical ``tuple[SmtClaim, ...]`` for ACTIVE records only."""
        if not items:
            return ()
        claims: list[SmtClaim] = []
        for ex_key, ex_rec in items.items():
            if not isinstance(ex_rec, dict):  # Boundary parse: KV record row map
                continue
            try:
                status = record_epistemic_status(ex_rec)
            except ValueError as exc:
                log_event("cognitive.conflict_arbiter", "WARNING", "smt claim unresolvable status, excluded: %s (%s)", ex_key, exc)
                continue
            if not is_active_status(status) or not is_record_active(ex_rec):
                continue
            ex_meta = dict(ex_rec.get("metadata") or {})
            claims.append(
                SmtClaim(
                    key=str(ex_key),
                    var_scope="cognitive.conflict_arbiter",
                    kind="observation",
                    raw_value=str(ex_rec.get("value") or ex_rec.get("val") or ex_rec.get("object") or ""),
                    status=status,
                    confidence=float(ex_rec.get("confidence", 1.0) or 1.0),
                    metadata=tuple(ex_meta.items()),
                )
            )
        return tuple(claims)

    @staticmethod
    def _parse_existing_item(item: Any):
        if isinstance(item, dict):  # Boundary parse: KV record row map
            ex_meta = dict(item.get("metadata") or {})
            ex_val = str(item.get("value") or item.get("val") or item.get("object") or "")
            ex_conf = float(item.get("confidence", 1.0))
        else:
            ex_meta = dict(item.metadata or {})
            ex_val = str(item.value or item.object or "")
            ex_conf = float(item.confidence)
        try:
            if not is_record_active(item):
                return None
        except ValueError as exc:
            log_event("cognitive.conflict_arbiter", "WARNING", "unparseable epistemic_status kept visible: %s", exc)
        return ex_val, ex_conf, ex_meta

    def _scan_existing_item(
        self, ex_k, item, key, val, val_str, confidence, metadata, incoming
    ) -> ArbitrationCandidate | None:
        parsed = self._parse_existing_item(item)
        if parsed is None:
            return None
        ex_val, ex_conf, ex_meta = parsed
        ex_val_lower = ex_val.lower()
        if metadata.get("supersedes") == ex_k:
            if ex_k == key and normalize_stored_text(ex_val).strip() == normalize_stored_text(str(val or "")).strip():
                return None
            return ArbitrationCandidate(
                key=ex_k,
                score=100.0,
                reason="belief_revision",
                conflict_type="belief_revision",
                conflicting_fact=ex_val,
                incoming_claim=str(val),
                overlapping_terms=[ex_k],
                message=f"Explicit belief revision: write supersedes '{ex_k}'.",
                confidence=ex_conf,
                metadata=ex_meta,
            )
        if ex_k == key:
            skip, cand = self._evaluate_same_key(
                ex_k, ex_val, ex_val_lower, ex_conf, ex_meta,
                key, val, val_str, confidence, incoming,
            )
            if skip:
                return cand
        else:
            if self._orthogonal_predicate_slots(key, metadata, ex_k, ex_meta):
                # V327-C: kolizja kluczuje po (entity_key, predicate), nie po encji —
                # inny predykat tej samej encji to ortogonalny slot EAV, nie rewizja.
                return None
            in_prefixes = incoming.get("_prefixes")
            if in_prefixes is not None:
                ex_hay = f"{ex_k.lower()} {ex_val_lower}"
                if not any(p in ex_hay for p in in_prefixes):
                    return None
        # V200/V205 Popperian Active Falsification check on cross-key matching entity and predicate
        ex_falsifier = ex_meta.get("falsifier") if ex_meta else None
        if ex_falsifier and ex_k != key:
            coord_in = EpistemicCoordinate.from_key(key)
            coord_ex = EpistemicCoordinate.from_key(ex_k)
            if coord_in.entity_root and coord_ex.entity_root and coord_in.entity_root.lower() == coord_ex.entity_root.lower():
                try:
                    default_in_sub = normalize_eav_key(key) if ":" in key else key
                except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                    log_event("cognitive.conflict_arbiter", "DEBUG", "normalize_eav_key incoming fallback: %s", exc)
                    default_in_sub = key
                try:
                    default_ex_sub = normalize_eav_key(ex_k) if ":" in ex_k else ex_k
                except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                    log_event("cognitive.conflict_arbiter", "DEBUG", "normalize_eav_key existing fallback: %s", exc)
                    default_ex_sub = ex_k
                in_sub = str(metadata.get("subject") or default_in_sub)
                in_pred = str(metadata.get("predicate") or (key.split(":", 1)[1] if ":" in key else "state_value"))
                ex_sub = str(ex_meta.get("subject") or default_ex_sub)
                ex_pred = str(ex_meta.get("predicate") or (ex_k.split(":", 1)[1] if ":" in ex_k else "state_value"))
                entity_match = bool(in_sub and ex_sub and in_sub.lower() == ex_sub.lower())
                pred_match = (
                    (in_pred and ex_pred and in_pred.lower() == ex_pred.lower())
                    or (coord_in.slot and coord_ex.slot and coord_in.slot.lower() == coord_ex.slot.lower())
                )
                if entity_match and pred_match:
                    is_falsified, fulfilled_reason = evaluate_falsifier(
                        ex_falsifier,
                        incoming_val=val,
                        incoming_conf=confidence,
                        existing_val=ex_val,
                        incoming_sub=in_sub,
                        incoming_pred=in_pred,
                        existing_sub=ex_sub,
                        existing_pred=ex_pred,
                        incoming_key=key,
                        existing_key=ex_k,
                    )
                    if is_falsified:
                        cand_meta = dict(ex_meta or {})
                        cand_meta["falsifier"] = ex_falsifier
                        cand_meta["fulfilled_falsifier"] = fulfilled_reason
                        cand_meta["is_falsified"] = True
                        return ArbitrationCandidate(
                            key=ex_k,
                            score=99.0,
                            reason="belief_revision",
                            conflict_type="popperian_falsification",
                            conflicting_fact=ex_val,
                            incoming_claim=str(val),
                            overlapping_terms=[key, ex_k],
                            message=f"Popperian falsification fulfilled: {fulfilled_reason}",
                            confidence=ex_conf,
                            metadata=cand_meta,
                        )
        return self._scan_cross_key(ex_k, ex_val, ex_val_lower, ex_conf, ex_meta, key, val, incoming)

    def _evaluate_same_key(
        self, ex_k, ex_val, ex_val_lower, ex_conf, ex_meta, key, val, val_str, confidence, incoming
    ):
        """Case A: kolizja tego samego klucza. Zwraca (handled, candidate|None)."""
        norm_ex = normalize_stored_text(ex_val).strip()
        norm_in = normalize_stored_text(str(val if val is not None else "")).strip()
        if ex_val_lower == val_str or norm_ex == norm_in:
            # F-64: Idempotent same-value write is a NO-OP (only check >0.20 confidence drop)
            return True, self._confidence_inversion_candidate(
                ex_k, ex_val, ex_conf, ex_meta, val, confidence, same_value=True
            )
        falsifier_str = ex_meta.get("falsifier") if ex_meta else None
        if falsifier_str and not str(ex_k).startswith("sop:procedure:"):
            is_falsified, fulfilled_reason = evaluate_falsifier(
                falsifier_str,
                incoming_val=val,
                incoming_conf=confidence,
                existing_val=ex_val,
                incoming_sub=str(incoming.get("subject") or key),
                incoming_pred=str(incoming.get("predicate") or ""),
                existing_sub=str(ex_meta.get("subject") or ex_k),
                existing_pred=str(ex_meta.get("predicate") or ""),
                incoming_key=key,
                existing_key=ex_k,
            )
            if is_falsified:
                cand_meta = dict(ex_meta or {})
                cand_meta["falsifier"] = falsifier_str
                cand_meta["fulfilled_falsifier"] = fulfilled_reason
                cand_meta["is_falsified"] = True
                return True, ArbitrationCandidate(
                    key=ex_k,
                    score=99.0,
                    reason="belief_revision",
                    conflict_type="popperian_falsification",
                    conflicting_fact=ex_val,
                    incoming_claim=str(val),
                    overlapping_terms=[key],
                    message=f"Popperian falsification fulfilled: {fulfilled_reason}",
                    confidence=ex_conf,
                    metadata=cand_meta,
                )
        is_user_explicit = incoming["is_user_explicit"]
        rule_prefixes = ("rule:", "user_rule:", "preference:", "constraint:")
        is_ex_rule = ex_k.startswith(rule_prefixes)
        is_rule_melted = False
        ase = self._get_active_sensing_engine()
        if is_ex_rule and ase is not None:
            coord_ex = EpistemicCoordinate.from_key(ex_k)
            if hasattr(ase, "is_entity_critical"):
                if ase.is_entity_critical(coord_ex.entity_id) or ase.is_entity_critical(ex_k):
                    is_rule_melted = True
        if (is_user_explicit and confidence >= self.confidence_threshold and ex_conf <= confidence) or (is_rule_melted and confidence >= 0.70):
            cand_meta = dict(ex_meta or {})
            if is_rule_melted:
                cand_meta["is_rule_melted"] = True
            return True, ArbitrationCandidate(
                key=ex_k,
                score=95.0,
                reason="belief_revision",
                conflict_type="belief_revision",
                conflicting_fact=ex_val,
                incoming_claim=str(val),
                overlapping_terms=[key],
                message=(
                    f"Belief revision: melted rule '{key}' superseded under OOD drift."
                    if is_rule_melted
                    else f"Belief revision: user updated value for key '{key}'."
                ),
                confidence=ex_conf,
                metadata=cand_meta,
            )
        in_trust_mean = resolve_score(incoming.get("source_trust_mean"), default=0.5)
        ex_source = (
            str(ex_meta.get("source_type") or ex_meta.get("source") or "")
            if hasattr(ex_meta, "items")
            else ""
        )
        is_distrusted_drop = (in_trust_mean < 0.45) and (float(ex_conf) > float(confidence))
        if (
            not is_distrusted_drop
            and ex_source != "user_explicit"
            and not EpistemicDecisionKernel.is_multi_valued_slot(EpistemicCoordinate.from_key(key))
            and abs(float(confidence) - float(ex_conf)) < 0.03
        ):
            return True, ArbitrationCandidate(
                key=ex_k,
                score=92.0,
                reason="unresolved_contradiction",
                conflict_type="unresolved_contradiction",
                conflicting_fact=ex_val,
                incoming_claim=str(val),
                overlapping_terms=[key],
                message=(
                    f"Unresolved comparable-confidence contradiction on '{key}' "
                    f"({ex_conf:.2f} vs {confidence:.2f})."
                ),
                confidence=ex_conf,
                metadata=ex_meta,
            )
        inversion = self._confidence_inversion_candidate(
            ex_k, ex_val, ex_conf, ex_meta, val, confidence, in_trust_mean=in_trust_mean
        )
        if inversion is not None:
            return True, inversion
        return False, None

    @staticmethod
    def _confidence_inversion_candidate(
        ex_k, ex_val, ex_conf, ex_meta, val, confidence, same_value=False, in_trust_mean=0.5,
    ):
        ex_source = str(ex_meta.get("source_type") or ex_meta.get("source") or "")
        min_drop = 0.20 if same_value else 0.0
        distrusted_overwrite = (not same_value) and (float(in_trust_mean) < 0.45) and (float(ex_conf) > float(confidence))
        if distrusted_overwrite or ((ex_conf >= 0.90 or ex_source == "user_explicit") and (ex_conf - confidence > min_drop)):
            return ArbitrationCandidate(
                key=ex_k,
                score=90.0,
                reason="confidence_inversion",
                conflict_type="confidence_inversion",
                conflicting_fact=ex_val,
                incoming_claim=str(val),
                overlapping_terms=[ex_k],
                message=f"Incoming write has lower confidence ({confidence}) than established fact ({ex_conf}).",
                confidence=ex_conf,
                metadata=ex_meta,
            )
        return None

    def _existing_profile(self, ex_k: str, ex_val_lower: str) -> dict[str, Any]:
        return build_existing_lexical_profile(ex_k, ex_val_lower)

    @staticmethod
    def _skip_episodic(ex_k: str) -> bool:
        prefixes = (
            "mnemosyne:mnemosyne_working_memory:",
            "mnemosyne:mnemosyne_episodic_memory:",
            "conversation",
            "fact:conversation",
        )
        return ex_k.startswith(prefixes) or ex_k.endswith(":episodic_event")

    @staticmethod
    def _orthogonal_envs(env_in, env_ex) -> bool:
        return bool(env_in and env_ex and not (env_in & env_ex))

    @staticmethod
    def _orthogonal_tools(tools_in, tools_ex, same_ns: bool) -> bool:
        return bool(tools_in and tools_ex and not (tools_in & tools_ex) and not same_ns)

    @staticmethod
    def _same_namespace(key: str, ex_k: str, coord_in, coord_ex) -> bool:
        ns_in = [p for p in key.split(":")[:-1] if p not in GENERIC_WORDS]
        ns_ex = [p for p in ex_k.split(":")[:-1] if p not in GENERIC_WORDS]
        coord_match = (
            coord_in.namespace == coord_ex.namespace
            and coord_in.entity_id == coord_ex.entity_id
            and coord_in.entity_root.lower() == coord_ex.entity_root.lower()
        )
        return bool(coord_match or (len(ns_in) >= 1 and ns_in == ns_ex and coord_in.entity_root.lower() == coord_ex.entity_root.lower()))

    @staticmethod
    def _has_topic_overlap(ov, same_ns: bool) -> bool:
        left = same_ns and (len(ov["token_overlap"]) >= 1 or len(ov["stem_overlap"]) >= 1)
        mid = (
            len(ov["specific_overlap"]) >= 2
            or len(ov["specific_stem_overlap"]) >= 2
            or (len(ov["token_overlap"]) >= 2 and len(ov["specific_overlap"]) >= 1)
        )
        right = same_ns or ov["overlap_density"] >= 0.25 or ov["overlap_count"] >= 4
        return bool(left or (mid and right))

    @staticmethod
    def _action_polarity_fallback(incoming, exp) -> bool:
        actions_match = bool(incoming["gov_actions"] & exp["gov_actions"])
        return bool(actions_match and (incoming["has_excl"] or exp["has_excl"] or incoming["has_prohib"] or exp["has_prohib"]))

    @staticmethod
    def _consensus_agreement(incoming, exp, shared_prohib) -> bool:
        return bool(incoming["has_prohib"] and exp["has_prohib"] and shared_prohib)

    def _first_semantic_conflict(self, ctx):
        for detector in (
            self._detect_exclusivity_collision,
            self._detect_prohibition_contradiction,
            self._detect_capability_conflict,
            self._detect_exclusivity_violation,
            self._detect_polarity_contradiction,
            self._detect_functional_slot_revision,
        ):
            found = detector(ctx)
            if found is not None:
                return found
        return None

    @staticmethod
    def _detect_exclusivity_collision(ctx):
        in_, ex = ctx["in"], ctx["ex"]
        ov = ctx["ov"]
        if not (in_["has_excl"] and ex["has_excl"]):
            return None
        actions_match = bool(in_["gov_actions"] & ex["gov_actions"])
        targets_differ = bool(in_["excl_targets"] and ex["excl_targets"] and not (in_["excl_targets"] & ex["excl_targets"]))
        differing = (in_["specific_tokens"] - ex["specific_tokens"]) | (ex["specific_tokens"] - in_["specific_tokens"])
        near = ctx["same_ns"] or len(ov["specific_overlap"]) >= 1 or len(ov["stem_overlap"]) >= 1
        if (actions_match and targets_differ) or (differing and near):
            return (
                {
                    "reason": "exclusivity_collision", "conflict_type": "exclusivity_collision",
                    "conflicting_fact": ctx["ex_val"],
                    "incoming_claim": str(ctx["val"]),
                    "overlapping_terms": list(ov["token_overlap"] or ov["stem_overlap"] or in_["excl_targets"]),
                    "message": f"Incoming exclusivity assertion contradicts established exclusivity rule '{ctx['ex_k']}'.",
                },
                40.0,
            )
        return None

    @staticmethod
    def _detect_prohibition_contradiction(ctx):
        in_, ex = ctx["in"], ctx["ex"]
        if not (ex["has_prohib"] and not in_["has_prohib"]):
            return None
        prohibited_overlap = (
            (in_["specific_tokens"] & ex["prohibited"])
            | {t for t in in_["specific_tokens"] if polish_stem(t) in ex["prohib_stems"]}
        ) - ctx["shared_prohib"]
        action_words = (
            "push", "commit", "zapis", "edit", "edycja", "bezpośrednio", "bezpośredni",
            "delete", "remove", "drop", "root", "hasło", "hasła", "secret", "secrets",
        )
        has_action_in_prohib = any(t in prohibited_overlap for t in action_words)
        near = len(prohibited_overlap) >= 2 or has_action_in_prohib or ctx["same_ns"]
        if prohibited_overlap and near:
            return (
                {
                    "reason": "semantic_contradiction", "conflict_type": "prohibition_contradiction",
                    "conflicting_fact": ctx["ex_val"],
                    "incoming_claim": str(ctx["val"]),
                    "overlapping_terms": list(prohibited_overlap),
                    "message": f"Incoming write asserts action prohibited by established memory '{ctx['ex_k']}'.",
                },
                35.0,
            )
        return None

    @staticmethod
    def _detect_capability_conflict(ctx):
        in_, ex = ctx["in"], ctx["ex"]
        ov = ctx["ov"]
        if not (in_["has_prohib"] and ex["has_aff"]):
            return None
        prohibited_overlap = (
            ((ex["specific_tokens"] | ex.get("tools", set())) & in_["prohibited"])
            | {t for t in ex["specific_tokens"] if polish_stem(t) in in_["prohib_stems"]}
        ) - ctx["shared_prohib"] - ex["prohibited"]
        near = ctx.get("is_ex_rule") or len(ov["specific_overlap"]) >= 1 or ctx["same_ns"]
        if prohibited_overlap and near:
            return (
                {
                    "reason": "semantic_contradiction", "conflict_type": "prohibition_contradiction",
                    "conflicting_fact": ctx["ex_val"],
                    "incoming_claim": str(ctx["val"]),
                    "overlapping_terms": list(prohibited_overlap),
                    "message": f"Incoming write prohibits capability established in memory '{ctx['ex_k']}'.",
                },
                30.0,
            )
        return None

    @staticmethod
    def _detect_exclusivity_violation(ctx):
        """4. Ustalone exclusivity naruszone przez alternatywny target przychodzacego (+35).
        V205 (F-49 / R31): Requires same namespace and same entity_root."""
        if not ctx.get("same_entity_root", False):
            return None
        in_, ex = ctx["in"], ctx["ex"]
        ov = ctx["ov"]
        if not (ex["has_excl"] and not in_["has_excl"]):
            return None
        shared_actions = in_["gov_actions"] & ex["gov_actions"]
        near = bool(shared_actions) or (ctx["same_ns"] and len(ov["specific_overlap"]) >= 1)
        if not near:
            return None
        overlap_stems = ov["stem_overlap"]
        authorized_targets = (ex["topic_tokens"] - {t for t in ex["topic_tokens"] if polish_stem(t) in overlap_stems}) - ex["prohibited"]
        incoming_targets = in_["tokens"] - {t for t in in_["tokens"] if polish_stem(t) in overlap_stems}
        violates = bool(incoming_targets and not (incoming_targets & authorized_targets)) or bool(in_["tokens"] & ex["prohibited"])
        if not violates:
            return None
        return (
            {
                "reason": "exclusivity_violation", "conflict_type": "exclusivity_violation",
                "conflicting_fact": ctx["ex_val"],
                "incoming_claim": str(ctx["val"]),
                "overlapping_terms": list(ov["token_overlap"] or ov["stem_overlap"]),
                "message": f"Incoming assertion violates established exclusive rule '{ctx['ex_k']}'.",
            },
            35.0,
        )

    @staticmethod
    def _detect_polarity_contradiction(ctx):
        in_, ex = ctx["in"], ctx["ex"]
        ov = ctx["ov"]
        negates_established = in_["has_prohib"] and ex["has_aff"] and not ex["has_prohib"]
        negates_incoming = in_["has_aff"] and ex["has_prohib"] and not in_["has_prohib"]
        if not (negates_established or negates_incoming):
            return None
        if len(ov["specific_overlap"]) >= 2 or (ctx["same_ns"] and len(ov["token_overlap"]) >= 2):
            return (
                {
                    "reason": "semantic_contradiction", "conflict_type": "semantic_contradiction",
                    "conflicting_fact": ctx["ex_val"],
                    "incoming_claim": str(ctx["val"]),
                    "overlapping_terms": list(ov["token_overlap"] or ov["stem_overlap"]),
                "message": f"Incoming write contradicts established memory '{ctx['ex_k']}'.",
                },
                25.0,
            )
        return None

    @staticmethod
    def _detect_functional_slot_revision(ctx):
        """C2-F1: realny detektor rewizji slotu funkcjonalnego (jednoznaczny slot z
        FUNCTIONAL_SLOTS, wspólny root encji, różne znormalizowane wartości — bez słów-wytrychów)."""
        key, ex_k = str(ctx.get("key") or ""), str(ctx.get("ex_k") or "")
        val = normalize_stored_text(str(ctx.get("val") or "")).strip().lower()
        ex_val = normalize_stored_text(str(ctx.get("ex_val") or "")).strip().lower()
        if not key or not ex_k or not val or not ex_val or val == ex_val:
            return None
        slot_in = key.rsplit(":", 1)[-1].strip().lower()
        slot_ex = ex_k.rsplit(":", 1)[-1].strip().lower()
        if not slot_in or slot_in != slot_ex or slot_in not in FUNCTIONAL_SLOTS:
            return None
        subj_ex = str((ctx.get("ex_meta") or {}).get("subject") or ex_k)
        same_root = (
            bool(ctx.get("same_entity_root"))
            or entity_root(key) == entity_root(subj_ex)
            or entity_root(key) == entity_root(ex_k)
            or EpistemicCoordinate.from_key(key).entity_id == EpistemicCoordinate.from_key(ex_k).entity_id
        )
        if not same_root:
            return None
        return (
            {
                "reason": "functional_slot_revision", "conflict_type": "functional_slot_revision",
                "conflicting_fact": f"'{ex_k}'={ctx['ex_val']}",
                "incoming_claim": f"'{key}'={ctx['val']}",
                "overlapping_terms": [slot_in],
                "message": (
                    f"Rewizja slotu '{slot_in}' encji '{entity_root(subj_ex) or ex_k}': "
                    f"'{ctx['ex_val']}' vs '{ctx['val']}' (functional_slot_revision)."
                ),
            },
            # Bonus musi samodzielnie przekraczać high_score_threshold (35.0) przy bazie
            # cross-namespace, spójnie z bonusem exkluzywności (45.0) — inaczej kolizja
            # slotu funkcjonalnego kończyła się cichym action='accept' (VECTOR 2 Lane D).
            40.0,
        )

    @staticmethod
    def _prior_snapshot_metadata(
        existing_target: Any,
        ex_val: str,
        ex_conf: float,
        ex_meta: dict[str, Any],
    ) -> dict[str, Any]:
        prior_rev = int(
            ex_meta.get(
                "revision_count",
                existing_target.get("revision_count", 0)
                if hasattr(existing_target, "get")
                else getattr(existing_target, "revision_count", 0),
            )
            or 0
        )
        return {
            "prior_value": ex_val,
            "prior_confidence": float(ex_conf),
            "prior_revision_count": prior_rev,
        }

    def arbitrate(
        self,
        key: str,
        val: Any,
        confidence: float = 1.0,
        metadata: Mapping[str, str | float | int | bool | list[str] | set[str] | None] | None = None,
        existing_items: Mapping[str, str | float | int | bool | list[str] | dict[str, str | float | int | bool | list[str] | None] | None] | None = None,
        all_kv: Mapping[str, str | float | int | bool | list[str] | dict[str, str | float | int | bool | list[str] | None] | None] | None = None,
    ) -> ArbitrationResult:
        meta = dict(metadata or {})
        raw_items = existing_items if existing_items is not None else (all_kv or {})
        items = dict(raw_items)
        existing_target = items.get(key)
        prior_info: dict[str, Any] = {}
        if existing_target is not None:
            parsed_target = self._parse_existing_item(existing_target)
            if parsed_target is not None:
                ex_val, ex_conf, ex_meta = parsed_target
                prior_info = self._prior_snapshot_metadata(existing_target, ex_val, ex_conf, ex_meta)
                norm_ex = normalize_stored_text(ex_val).strip()
                norm_in = normalize_stored_text(str(val if val is not None else "")).strip()
                if norm_ex == norm_in:
                    is_status_update = (
                        record_epistemic_status({"metadata": meta}) is not record_epistemic_status({"metadata": ex_meta})
                        or bool(meta.get("superseded_by"))
                    )
                    if not is_status_update:
                        # W4B-C03: task_feedback (success/failure) explicitly updates confidence inside _saga_tx_lock.
                        if meta.get("task_feedback"):
                            return ArbitrationResult(
                                is_conflict=False,
                                is_belief_revision=False,
                                action="allow",
                                conflicting_key=None,
                                reason=f"task_feedback:{meta.get('task_feedback')}",
                                message=f"Task feedback confidence update for '{key}': {ex_conf:.4f} -> {confidence:.4f}.",
                                warning=None,
                                candidates=[],
                                best_candidate=None,
                                best_score=0.0,
                                metadata={**meta, **prior_info},
                            )
                        ex_sess = str(ex_meta.get("session_id") or "").strip()
                        in_sess = str(meta.get("session_id") or "").strip()
                        ex_src = str(ex_meta.get("source_type") or ex_meta.get("source") or "").strip()
                        in_src = str(meta.get("source_type") or meta.get("source") or "").strip()
                        ex_claim = str(ex_meta.get("claim_source") or "").strip()
                        in_claim = str(meta.get("claim_source") or "").strip()
                        same_claim_source = bool(ex_claim and in_claim and ex_claim == in_claim)
                        if same_claim_source and not meta.get("independent_evidence"):
                            is_independent = False
                        else:
                            is_independent = bool(
                                meta.get("corroboration")
                                or meta.get("independent_evidence")
                                or (ex_claim and in_claim and ex_claim != in_claim)
                                or (in_sess and ex_sess and in_sess != ex_sess)
                                or (in_src and ex_src and in_src != ex_src)
                            )
                        if is_independent:
                            corr_conf = popperian_corroborate(ex_conf, confidence)
                            corr_count = int(ex_meta.get("corroboration_count", 0) or 0) + 1
                            prev_sources = list(ex_meta.get("corroboration_sources") or [])
                            eff_ex_src = ex_claim or ex_src or (
                                str(existing_target.get("source_type") or "").strip()
                                if hasattr(existing_target, "get")
                                else ""
                            )
                            eff_in_src = in_claim or in_src
                            if not prev_sources and (eff_ex_src or ex_sess):
                                prev_sources.append(f"{eff_ex_src or 'unknown'}:{ex_sess or 'default'}")
                            in_tag = f"{eff_in_src or 'unknown'}:{in_sess or 'default'}"
                            if in_tag not in prev_sources:
                                prev_sources.append(in_tag)
                            corr_meta = {
                                **ex_meta,
                                **meta,
                                **prior_info,
                                "claim_source": eff_ex_src or eff_in_src or "user_explicit",
                                "corroborated_source": eff_ex_src,
                                "corroborator_source": eff_in_src,
                                "corroboration_count": corr_count,
                                "corroboration_sources": prev_sources[-16:],
                                "corroborated_confidence": corr_conf,
                                "confidence": corr_conf,
                                "provenance_status": "CORROBORATED_FACT",
                                "clear_active_conflict": True,
                            }
                            corr_meta.pop("active_conflict", None)
                            return ArbitrationResult(
                                is_conflict=False,
                                is_belief_revision=False,
                                action="corroborated",
                                conflicting_key=None,
                                reason="popperian_corroboration",
                                message=f"Independent corroboration for '{key}': {ex_conf:.4f} -> {corr_conf:.4f} (n={corr_count}).",
                                warning=None,
                                candidates=[],
                                best_candidate=None,
                                best_score=0.0,
                                metadata=corr_meta,
                            )
                        inv = self._confidence_inversion_candidate(key, ex_val, ex_conf, ex_meta, val, confidence, same_value=True)
                        if inv is not None:
                            dtl = {
                                "reason": "confidence_inversion",
                                "conflicting_key": key,
                                "existing_value": ex_val,
                                "existing_confidence": ex_conf,
                                "existing_revision_count": prior_info["prior_revision_count"],
                                "incoming_confidence": confidence,
                                "message": inv.message,
                            }
                            return ArbitrationResult(
                                is_conflict=True,
                                is_belief_revision=False,
                                action="warn_conflict",
                                conflicting_key=key,
                                reason="confidence_inversion",
                                message=inv.message,
                                warning="epistemic_conflict",
                                conflict_details=dtl,
                                candidates=[inv],
                                best_candidate=inv,
                                best_score=inv.score,
                                metadata={**meta, **prior_info},
                            )
                        if float(confidence) > float(ex_conf) + 1e-6:
                            up_meta = {
                                **ex_meta,
                                **meta,
                                **prior_info,
                                "confidence": float(confidence),
                                "clear_active_conflict": True,
                            }
                            up_meta.pop("active_conflict", None)
                            if up_meta.get("provenance_status") == "DISPUTED_CLAIM":
                                up_meta["provenance_status"] = "SOURCE_CLAIM"
                            return ArbitrationResult(
                                is_conflict=False,
                                is_belief_revision=False,
                                action="allow",
                                conflicting_key=None,
                                reason="confidence_upgrade",
                                message=f"Confidence upgrade for '{key}': {float(ex_conf):.4f} -> {float(confidence):.4f}.",
                                warning=None,
                                candidates=[],
                                best_candidate=None,
                                best_score=0.0,
                                metadata=up_meta,
                            )
                        if float(confidence) < float(ex_conf) - 1e-6:
                            # Symmetric to confidence_upgrade: a demotion of an unchanged
                            # value is a real belief update, never an idempotent no-op.
                            # is_belief_revision stays False -- identical content must not
                            # trigger a false source falsification.
                            down_meta = {
                                **ex_meta,
                                **meta,
                                **prior_info,
                                "confidence": float(confidence),
                            }
                            return ArbitrationResult(
                                is_conflict=False,
                                is_belief_revision=False,
                                action="allow",
                                conflicting_key=None,
                                reason="confidence_downgrade",
                                message=f"Confidence downgrade for '{key}': {float(ex_conf):.4f} -> {float(confidence):.4f}.",
                                warning=None,
                                candidates=[],
                                best_candidate=None,
                                best_score=0.0,
                                metadata=down_meta,
                            )
                        return ArbitrationResult(
                            is_conflict=False,
                            is_belief_revision=False,
                            action="idempotent_noop",
                            conflicting_key=None,
                            reason="idempotent_same_value",
                            message=f"Idempotent write: value for '{key}' unchanged (prior == posterior).",
                            warning=None,
                            candidates=[],
                            best_candidate=None,
                            best_score=0.0,
                            metadata={**meta, **prior_info},
                        )
        candidates = self.generate_candidates(key, val, confidence, meta, items)
        # C2-F2: zewnętrzny bypass `if not has_explicit_override` usunięty — SMT weryfikuje
        # KAŻDY zapis. Nadpisanie dozwolone wyłącznie przez wewnętrzny wyjątek
        # (supersedes == klucz z UNSAT core); cudzych ograniczeń Z3 nadpisanie nie łamie.
        try:
            incoming_status = record_epistemic_status({"metadata": meta})
        except ValueError:
            incoming_status = EpistemicStatus.ACTIVE
        incoming_claim = SmtClaim(
            key=str(key),
            var_scope="cognitive.conflict_arbiter",
            kind="observation",
            raw_value=str(val if val is not None else ""),
            status=incoming_status,
            confidence=float(confidence),
            metadata=tuple((meta or {}).items()),
        )
        smt_verdict = check_consistency_smt(
            self._z3_active_items(items),
            incoming=incoming_claim,
        )
        if smt_verdict.status:
            meta["smt_status"] = smt_verdict.status
        if smt_verdict.details:
            meta["smt_details"] = dict(smt_verdict.details)
        if not smt_verdict.satisfiable:
            core = list(smt_verdict.unsat_core)
            conf_key = next((k for k in core if str(k) != str(key)), core[0] if core else None)
            sup_tgt = str(meta.get("supersedes") or "")
            if not (sup_tgt and conf_key == sup_tgt):
                smt_meta = {**meta, **prior_info}
                smt_meta["smt_unsat_core"] = core
                smt_meta["smt_status"] = smt_verdict.status
                smt_meta["smt_reason"] = str(smt_verdict.reason or "z3_constraint_unsat")
                smt_meta["smt_details"] = dict(smt_verdict.details)
                return ArbitrationResult(
                    is_conflict=True,
                    is_belief_revision=False,
                    action="reject",
                    conflicting_key=conf_key,
                    reason="smt_unsat_conflict",
                    message=f"Z3 SMT formal constraint conflict ({smt_meta['smt_reason']}, UNSAT core: {', '.join(core)}).",
                    conflict_details={
                        "reason": str(smt_verdict.reason or "z3_constraint_unsat"),
                        "established_key": conf_key,
                        "smt_unsat_core": core,
                        "smt_status": smt_verdict.status,
                    },
                    candidates=[],
                    best_score=1.0,
                    metadata=smt_meta,
                )
        if not candidates:
            accept_meta = {**meta, **prior_info} if prior_info else meta
            return ArbitrationResult(
                is_conflict=False, is_belief_revision=False, action="accept",
                message="No conflict detected.", candidates=[], best_score=0.0, metadata=accept_meta,
            )
        best_candidate = candidates[0]
        best_score = best_candidate.score
        source_type = str(meta.get("source_type") or meta.get("source") or "user_explicit")
        is_user_explicit = (source_type == "user_explicit" or (confidence >= self.confidence_threshold and source_type != "agent_inference"))
        has_explicit_override = bool(
            meta.get("supersedes") == best_candidate.key
            or meta.get("is_belief_revision") is True
            or meta.get("action") == "supersede"
        )
        is_explicit_supersede = bool(
            best_candidate.reason == "belief_revision"
            or has_explicit_override
        )
        is_rule_melted = bool(best_candidate.metadata.get("is_rule_melted") or meta.get("is_rule_melted"))
        kernel_action = EpistemicDecisionKernel.decide(
            incoming_key=key, existing_key=best_candidate.key, is_user_explicit=is_user_explicit,
            incoming_conf=confidence, existing_conf=best_candidate.confidence, conf_threshold=self.confidence_threshold,
            best_score=best_score, reason=best_candidate.reason, is_explicit_supersede=is_explicit_supersede,
            is_rule_melted=is_rule_melted, incoming_source=source_type,
            existing_source=str(best_candidate.metadata.get("source_type") or best_candidate.metadata.get("source") or "agent_inference"),
            precision_tensor=self._get_precision_tensor(),
        )
        best_meta = best_candidate.metadata
        best_rev = int(best_meta.get("revision_count", 0) or 0)
        best_prior_info = {
            "prior_key": best_candidate.key,
            "prior_value": best_candidate.conflicting_fact,
            "prior_confidence": float(best_candidate.confidence),
            "prior_revision_count": best_rev,
        }
        cand_meta: dict[str, Any] = {
            "conflict_candidates": [
                {"key": c.key, "conflicting_fact": c.conflicting_fact, "score": float(c.score), "confidence": float(c.confidence), "reason": c.reason}
                for c in candidates
            ],
            **best_prior_info,
        }
        if "smt_status" in meta:
            cand_meta["smt_status"] = meta["smt_status"]
        if "smt_details" in meta:
            cand_meta["smt_details"] = meta["smt_details"]
        sup_src = str(
            best_meta.get("claim_source")
            or best_meta.get("source_type")
            or best_meta.get("source")
            or ""
        ).strip()
        if kernel_action == "supersede":
            norm_best_val = normalize_stored_text(str(best_candidate.conflicting_fact or "")).strip()
            norm_in_val = normalize_stored_text(str(val or "")).strip()
            if norm_best_val == norm_in_val:
                return ArbitrationResult(
                    is_conflict=False, is_belief_revision=False, action="idempotent_noop", conflicting_key=None,
                    reason="idempotent_same_value",
                    message=f"Idempotent write: value for '{key}' matches prior '{best_candidate.key}' (prior == posterior).",
                    warning=None, candidates=candidates, best_candidate=best_candidate, best_score=best_score,
                    metadata={**meta, **best_prior_info},
                )
            is_comparable_contradiction = bool(
                best_candidate.key == key
                and best_candidate.reason == "belief_revision"
                and best_candidate.conflict_type != "popperian_falsification"
                and not has_explicit_override
                and not is_rule_melted
                and abs(float(confidence) - float(best_candidate.confidence)) < 0.03
            )
            if is_comparable_contradiction:
                conflict_details = {
                    "reason": "unresolved_contradiction",
                    "conflicting_key": best_candidate.key,
                    "existing_value": best_candidate.conflicting_fact,
                    "existing_confidence": best_candidate.confidence,
                    "existing_revision_count": best_rev,
                    "incoming_value": str(val),
                    "incoming_confidence": confidence,
                    "message": (
                        f"Unresolved comparable-confidence contradiction on '{key}' "
                        f"({best_candidate.confidence:.2f} vs {confidence:.2f})."
                    ),
                }
                return ArbitrationResult(
                    is_conflict=True,
                    is_belief_revision=False,
                    action="warn_conflict",
                    conflicting_key=best_candidate.key,
                    reason="unresolved_contradiction",
                    message=conflict_details["message"],
                    warning="epistemic_conflict",
                    conflict_details=conflict_details,
                    candidates=candidates,
                    best_candidate=best_candidate,
                    best_score=best_score,
                    metadata=cand_meta,
                )
            if sup_src:
                cand_meta["superseded_claim_source"] = sup_src
            return ArbitrationResult(
                is_conflict=False, is_belief_revision=True, action="supersede",
                superseded_key=best_candidate.key, conflicting_key=best_candidate.key, reason="belief_revision",
                message=f"Incoming write supersedes established belief '{best_candidate.key}'.", warning=None,
                candidates=candidates, best_candidate=best_candidate, best_score=best_score, metadata=cand_meta,
            )
        if best_candidate.reason == "confidence_inversion":
            conflict_details = {
                "reason": "confidence_inversion", "conflicting_key": best_candidate.key,
                "existing_value": best_candidate.conflicting_fact, "existing_confidence": best_candidate.confidence,
                "existing_revision_count": best_rev,
                "incoming_confidence": confidence, "message": best_candidate.message,
            }
            return ArbitrationResult(
                is_conflict=True, is_belief_revision=False, action="warn_conflict", conflicting_key=best_candidate.key,
                reason="confidence_inversion", message=best_candidate.message, warning="epistemic_conflict",
                conflict_details=conflict_details, candidates=candidates, best_candidate=best_candidate,
                best_score=best_score, metadata=cand_meta,
            )
        if best_candidate.reason == "exclusivity_collision":
            # V330-B (F-03): kolizja wyłączności nie może kończyć się WARNING + dwoma
            # rekordami epistemic_status=active. Decyzja NASTĘPUJE po semantycznej osi
            # EAV (EpistemicCoordinate: namespace/entity_root/slot), nie po leksykalnym
            # sygnale: ta sama oś → deterministyczny supersede (poprzednik → superseded,
            # jeden aktywny); inna oś → atomowe blocked (zero nowych rekordów).
            if EpistemicDecisionKernel.is_same_eav_axis(key, best_candidate.key):
                if sup_src:
                    cand_meta["superseded_claim_source"] = sup_src
                return ArbitrationResult(
                    is_conflict=False, is_belief_revision=True, action="supersede",
                    superseded_key=best_candidate.key, conflicting_key=best_candidate.key,
                    reason="exclusivity_supersede",
                    message=(
                        f"Exclusivity collision on same EAV axis: incoming write supersedes "
                        f"established exclusive rule '{best_candidate.key}'."
                    ),
                    warning=None, candidates=candidates, best_candidate=best_candidate,
                    best_score=best_score, metadata=cand_meta,
                )
            conflict_details = {
                "reason": "exclusivity_collision", "conflict_type": best_candidate.conflict_type or "exclusivity_collision",
                "conflicting_key": best_candidate.key, "conflicting_fact": best_candidate.conflicting_fact,
                "existing_revision_count": best_rev,
                "incoming_claim": best_candidate.incoming_claim,
                "message": best_candidate.message,
            }
            return ArbitrationResult(
                is_conflict=True, is_belief_revision=False, action="blocked", conflicting_key=best_candidate.key,
                reason="exclusivity_collision", message=best_candidate.message, warning="epistemic_blocked",
                conflict_details=conflict_details, candidates=candidates, best_candidate=best_candidate,
                best_score=best_score, metadata=cand_meta,
            )
        if best_score >= self.high_score_threshold or best_candidate.reason in ("explicit_conflict_marker", "exclusivity_collision"):
            conflict_details = {
                "reason": best_candidate.reason, "conflict_type": best_candidate.conflict_type or best_candidate.reason,
                "conflicting_key": best_candidate.key, "conflicting_fact": best_candidate.conflicting_fact,
                "existing_revision_count": best_rev,
                "incoming_claim": best_candidate.incoming_claim, "overlapping_terms": best_candidate.overlapping_terms,
                "message": best_candidate.message, "score": best_score,
            }
            return ArbitrationResult(
                is_conflict=True, is_belief_revision=False, action="warn_conflict", conflicting_key=best_candidate.key,
                reason=best_candidate.reason, message=best_candidate.message, warning="epistemic_conflict",
                conflict_details=conflict_details, candidates=candidates, best_candidate=best_candidate,
                best_score=best_score, metadata=cand_meta,
            )
        return ArbitrationResult(
            is_conflict=False, is_belief_revision=False, action="accept", conflicting_key=None,
            reason=best_candidate.reason, message="Moderate candidate overlap retained in metadata without warning.",
            warning=None, candidates=candidates, best_candidate=best_candidate, best_score=best_score, metadata=cand_meta,
        )



def popperian_corroborate(
    prior_conf: float,
    evidence_conf: float,
    *,
    k: float = 0.35,
    max_conf: float = 0.995,
) -> float:
    """Nonlinear Popperian corroboration: diminishing severity gain, never saturates to certainty 1.0."""
    p = max(0.0, min(float(max_conf), float(prior_conf)))
    e = max(0.0, min(1.0, float(evidence_conf)))
    gain_rate = max(0.0, float(k)) * e
    c_new = 1.0 - (1.0 - p) * math.exp(-gain_rate)
    return float(min(float(max_conf), max(p, c_new)))


bind_write_hooks(conflict_arbiter_cls=ConflictArbiter)
