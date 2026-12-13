"""Ring 3 (cognition): Unified PrefetchEngine, Policy Gate, Knapsack Packing & Render Pipeline."""
from __future__ import annotations

import asyncio
import contextlib
import re
import sqlite3
import threading
import time
import weakref
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import msgspec
import numpy as np

from atlas_memory.cognition.active_sensing import ActiveSensingEngine, get_active_sensing_engine
from atlas_memory.cognition.arbiter import ConflictArbiter
from atlas_memory.cognition.candidates import (
    _kv_state_is_superseded,
    enrich_winners_with_causal_links,
    gather_candidates,
    search_kv_candidates,
    soa_arrow_columns,
)
from atlas_memory.cognition.nlp import normalize_token
from atlas_memory.cognition.oed_loop import maybe_inject_oed_probe
from atlas_memory.cognition.render import EpistemicCoherenceWitness, estimate_tokens, pack_knapsack_01, pack_knapsack_01_soa, render_context_block
from atlas_memory.math.inference import (
    ConformalPIDController,
    UncertaintyDecomposition,
    VoCComputeBudget,
    allocate_compute_voc,
    build_epistemic_inquiry,
    decompose_retrieval_uncertainty,
    is_symbolic_or_identifier,
)
from atlas_memory.math.manifolds import project_vector_orthonormal, spherical_normalize
from atlas_memory.math.mcts import LatentMCTSPlanner
from atlas_memory.math.optimization import JUNK_RANK_PENALTY, TensorRetrievalFuser, _query_stems, apply_junk_rank_penalty, junk_mask_soa, score_bm25_soa
from atlas_memory.math.ppr import is_hipporag_enabled
from atlas_memory.spec.bus import (
    EpistemicStatus,
    RecallReceipt,
    record_epistemic_status,
    resolve_provenance_grade,
    stamp_epistemic_status,
)
from atlas_memory.spec.constants import (
    CANONICAL_CONSTANTS,
    HOMEO_BAND_MAX,
    HOMEO_BAND_MIN,
    PERSISTENT_KEY_PREFIXES,
    PROVENANCE_STATUSES,
    STRUCTURAL_DEFAULT_THRESHOLD,
)
from atlas_memory.spec.contracts import PrefetchTelemetryEnvelope, read_path_guard
from atlas_memory.spec.models import BIT_GRAPH, BIT_HOT, BIT_KV, BIT_VEC, CandidateSoABatch, MemoryRecord, resolve_confidence, resolve_score
from atlas_memory.spec.paths import get_config, resolve_hermes_home
from atlas_memory.spec.protocols import PhaseSpanTracker, get_telemetry_sink, reset_current_session_id, set_current_session_id
from atlas_memory.spec.protocols import emit_log_event as log_event
from atlas_memory.spec.read_quiescence import mark_read_activity, mark_read_complete
from atlas_memory.spec.text import (
    QUERY_META_STOPSTEMS,
    QUERY_META_STOPWORDS,
    DomainProfileRegistry,
    LanguageAssetManager,
    is_pathological_token,
    normalize_stored_text,
)
from atlas_memory.substrate.arrow_causal import CANDIDATE_SOA_ARROW_SCHEMA, candidate_soa_to_arrow
from atlas_memory.substrate.hot_buffer import pending_delta_keys

"""V81 Prefetch: orkiestracja pobierania, punktacji, bramkowania i renderu."""

_INSTANCES_DEDUP_CACHE: weakref.WeakKeyDictionary[PrefetchEngine, dict[str, tuple[float, bool, RecallReceipt]]] = weakref.WeakKeyDictionary()
_INSTANCES_IN_FLIGHT: weakref.WeakKeyDictionary[PrefetchEngine, dict[str, asyncio.Future[RecallReceipt]]] = weakref.WeakKeyDictionary()
_DEDUP_TTL_SECONDS: float = 60.0  # 60s Sliding Dedup Buffer z weryfikacją unieważnienia KV
_MCTS_TRIGGER_CACHE: tuple[Any, tuple[str, ...]] | None = None


def _mcts_trigger_keywords_lc() -> tuple[str, ...]:
    """Lowercased, non-empty MCTS trigger keywords memoised by config identity.

    ``get_config`` scans the environment snapshot; the keyword table changes only
    when the config singleton is replaced, so avoid that scan and per-call string
    transformations on the MCTS hot path.
    """
    global _MCTS_TRIGGER_CACHE
    cfg = get_config()
    cached = _MCTS_TRIGGER_CACHE
    if cached is not None and cached[0] is cfg:
        return cached[1]
    keywords = tuple(
        str(kw).lower() for kw in (getattr(cfg, "mcts_trigger_keywords", ()) or ()) if str(kw).strip()
    )
    _MCTS_TRIGGER_CACHE = (cfg, keywords)
    return keywords


def _mcts_query_is_causal(query: str) -> bool:
    """Query matched against the memoised MCTS trigger-keyword table."""
    q_low = (query or "").lower()
    if not q_low:
        return False
    for kw in _mcts_trigger_keywords_lc():
        if kw in q_low:
            return True
    return False


def _row_cpof_severity(row: Any) -> float:
    """CPoF severity of one materialized row: top-level column first, metadata fallback."""
    sev = row.get("cpof_severity_prob") or row.get("cpof_severity")
    if not sev:
        meta = row.get("metadata")
        if meta:
            sev = meta.get("cpof_severity_prob") or meta.get("cpof_severity")
    return float(sev) if sev else 0.0

TRANSPORT_BLOCKLIST = frozenset({"composer", "pastes", "pasted", "pasted_content", "deleg", "delegation"})

# Naglowki wstrzykiwane przez runtime (delegacja, powiadomienia, kompakcja, procesy tla).
_HEADER_NOISE = re.compile(
    r"\[[^\]\[]{0,600}?(?:ASYNC DELEGATION BATCH COMPLETE|INTERNAL NOTIFICATION|OUT-OF-BAND USER MESSAGE|CONTEXT COMPACTION|IMPORTANT:\s*Background process|Background process proc_)[^\]\[]{0,600}?\]\s*",
    re.IGNORECASE | re.DOTALL,
)
_ATTACHED_CONTEXT_NOISE = re.compile(
    r"---\s*Attached Context\s*---[\s\S]*?(?=(?:\n\n\s*(?:Pytanie(?:\s+użytkownika)?|User|Question|Prompt)\s*:|\Z))",
    re.IGNORECASE,
)
_PASTE_REF = re.compile(r"@file:(\S+)")
_URL_REF = re.compile(r"@url:[`\"']?\S+?[`\"']?|https?://\S+", re.IGNORECASE)
_URL_NOISE_TOKENS = frozenset({
    "http", "https", "www", "html", "htm", "php", "asp", "aspx", "jsp",
    "com", "org", "net", "pl", "io", "eu", "gov", "edu", "sklep", "index",
})


def _blend_ttt_proto(q_64: np.ndarray, z_raw: Any) -> np.ndarray:
    """V320: blends TTT response with query prototype on 64-D Stiefel orbit."""
    proto = np.asarray(q_64, dtype=np.float64).copy().reshape(-1)
    target_dim = int(proto.shape[0])
    z_flat = np.asarray(z_raw, dtype=np.float64).reshape(-1)
    if z_flat.shape[0] != target_dim:
        z_flat = np.asarray(
            project_vector_orthonormal(z_flat, target_dim=target_dim), dtype=np.float64
        ).reshape(-1)
    blended = proto + CANONICAL_CONSTANTS.epistemic_gain_trigger * z_flat[:target_dim]
    return (blended / (float(np.linalg.norm(blended)) + 1e-9)).astype(np.float32)


def _extract_url_slug_tokens(raw_url: str) -> str:
    """Wydobywa znaczące tokeny ze ścieżki URL (np. nazwy roślin/produktów z @url:https://.../bucephalandra-sordidula-blue.html)."""
    u = raw_url.strip("`\"'.,;:()[]{}")
    if u.lower().startswith("@url:"):
        u = u[5:].strip("`\"'")
    u = re.sub(r"^https?://[^/\s]+/?", "", u, flags=re.IGNORECASE)
    u = u.split("?", 1)[0].split("#", 1)[0]
    u = re.sub(r"\.(?:html?|php|aspx?|jsp)$", "", u, flags=re.IGNORECASE)
    toks = [
        t for t in re.split(r"[/_\-.]+", u)
        if len(t) >= 3 and t.isalpha() and t.lower() not in _URL_NOISE_TOKENS
    ]
    return " ".join(dict.fromkeys(toks))
_PASTE_PATH = re.compile(r"(?:[\w.~-]*[/\\])?composer-pastes[/\\]?[\w.~/\\-]*|(?:[\w.~/\\-]*[/\\])?pasted_content[_\w.~/\\-]*", re.IGNORECASE)

_DEREF_MIN_REMAINDER = 64
_DEREF_HEAD_CHARS = 1536
_DEREF_TAIL_CHARS = 1536

_GENERIC_SHELL_RE = re.compile(r"\b(?:analiza\s+kontekstu|middle_context_elided)\b", re.IGNORECASE)
_ELLIPSIS_TOKEN_RE = re.compile(r"(?:\.{2,}|…)+")
_LOG_OR_SYSTEM_LINE_RE = re.compile(
    r"^(?:\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}|\[(?:INFO|DEBUG|WARN|WARNING|ERROR|TRACE|SYSTEM|INTERNAL|ASYNC|CONTEXT|ATTACHED)|\s*(?:Traceback|File \"|at 0x|---+\s*Attached))",
    re.IGNORECASE,
)


def _strip_transport_noise(text: str) -> tuple[str, list[str]]:
    """Usuwa @file:, @url:, attached context, sciezki paste'ow i naglowki systemowe; zwraca (tekst, usuniete)."""
    removed: list[str] = []
    out, low = text, text.lower()
    if "attached context" in low:
        out = _ATTACHED_CONTEXT_NOISE.sub(lambda m: (removed.append(m.group(0)[:120]), " ")[1], out)
    if "@file:" in out:
        out = _PASTE_REF.sub(lambda m: (removed.append(m.group(0)), " ")[1], out)
    if "http" in low or "@url:" in out:
        out = _URL_REF.sub(
            lambda m: (removed.append(m.group(0)[:120]), f" {_extract_url_slug_tokens(m.group(0))} ")[1],
            out,
        )
    if "[" in out and any(k in out.upper() for k in ("ASYNC DELEGATION", "INTERNAL NOTIFICATION", "OUT-OF-BAND", "CONTEXT COMPACTION", "BACKGROUND PROCESS")):
        out = _HEADER_NOISE.sub(lambda m: (removed.append(m.group(0)[:120]), " ")[1], out)
    if "composer-pastes" in low or "pasted_content" in low:
        out = _PASTE_PATH.sub(lambda m: (removed.append(m.group(0)[:120]), " ")[1], out)
    out = _ELLIPSIS_TOKEN_RE.sub(" ", out)
    if "\n" in out:
        non_log = [ln for ln in out.splitlines() if ln.strip() and not _LOG_OR_SYSTEM_LINE_RE.match(ln.strip())]
        if non_log and len(" ".join(non_log).strip()) >= 12:
            out = "\n".join(non_log)
    keep = [
        tok for tok in out.split()
        if not ((len(tok) > 12 and is_pathological_token(tok)) or tok.lower().strip("[](){}:;,.!?\"'`") in TRANSPORT_BLOCKLIST)
    ]
    return " ".join(keep).strip(" \t\n\r`\"'"), removed


def _extract_user_utterance_and_entities(text: str) -> tuple[str, list[str]]:
    """V282/V286: Wydobywa ostatnią rzeczywistą wypowiedź/pytanie użytkownika oraz unikalne encje techniczne z całego tekstu (po odcięciu Attached Context)."""
    raw_src = str(text or "")
    if "attached context" in raw_src.lower():
        stripped_src = _ATTACHED_CONTEXT_NOISE.sub(" ", raw_src)
        if stripped_src.strip():
            raw_src = stripped_src
    lines = [ln.strip() for ln in raw_src.splitlines() if ln.strip()]
    utterance = ""
    # Szukaj od końca ostatniego pytania lub wypowiedzi użytkownika (pomijając logi i nagłówki systemowe)
    for ln in reversed(lines):
        if _LOG_OR_SYSTEM_LINE_RE.match(ln) or ln.startswith(("```", "---", "==", "{", "}")):
            continue
        cleaned_ln, _ = _strip_transport_noise(ln)
        cleaned_ln = _GENERIC_SHELL_RE.sub("", cleaned_ln).strip(" .:-")
        if len(cleaned_ln) >= 12:
            if "?" in cleaned_ln or ln.lower().startswith(("user:", "pytanie:", "question:", "prompt:")):
                utterance = cleaned_ln
                break
            if not utterance:
                utterance = cleaned_ln
    # Zbierz unikalne encje techniczne, nazwy modułów i kluczowe rzeczowniki z całego wejścia
    entities: list[str] = []
    seen: set[str] = set()
    if "@url:" in raw_src or "http" in raw_src.lower():
        for m_url in _URL_REF.findall(raw_src):
            for slug_tok in _extract_url_slug_tokens(m_url).split():
                low_s = slug_tok.lower()
                if low_s not in seen and low_s not in QUERY_META_STOPWORDS:
                    seen.add(low_s)
                    entities.append(slug_tok)
                    if len(entities) >= 32:
                        break
    for pat in (
        r"\b[A-Za-z0-9_-]+:[A-Za-z0-9_:-]+\b",
        r"\b[A-Za-z0-9]+(?:_[A-Za-z0-9]+)+\b",
        r"\b[a-z]+(?:[A-Z][a-z0-9]+)+\b",
        r"\b[A-Za-z0-9_-]+\.(?:py|md|json|yaml|yml|hpp|cpp|rs|sql)\b",
    ):
        for m in re.findall(pat, raw_src):
            low_m = m.lower()
            if low_m not in seen and not is_pathological_token(m):
                seen.add(low_m)
                entities.append(m)
                if len(entities) >= 32:
                    break
        if len(entities) >= 32:
            break
    if len(entities) < 20:
        for tok in re.findall(r"[A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż0-9_-]{4,}", raw_src):
            low_t = tok.lower()
            if low_t in seen or low_t in TRANSPORT_BLOCKLIST or low_t in QUERY_META_STOPWORDS or is_pathological_token(tok):
                continue
            if _ELLIPSIS_TOKEN_RE.fullmatch(tok) or low_t in ("analiza", "kontekstu", "middle_context_elided"):
                continue
            seen.add(low_t)
            entities.append(tok)
            if len(entities) >= 32:
                break
    return utterance, entities


def compress_long_query_semantically(query: str, max_chars: int = 4096) -> tuple[str, bool]:
    """V282/V286: Kompresuje długie zapytania (> max_chars) bez destrukcji do '...' i bez wycieku Attached Context."""
    if len(query) <= max_chars:
        return query, False
    work_q = _ATTACHED_CONTEXT_NOISE.sub(" ", query) if "attached context" in query.lower() else query
    if not work_q.strip():
        work_q = query
    utterance, entities = _extract_user_utterance_and_entities(work_q)
    prefix_parts: list[str] = []
    if utterance:
        prefix_parts.append(utterance)
    if entities:
        ent_line = " ".join(e for e in entities if e.lower() not in utterance.lower())
        if ent_line:
            prefix_parts.append(ent_line)
    semantic_prefix = "\n".join(prefix_parts).strip()
    if len(semantic_prefix) >= max_chars:
        cut = semantic_prefix.rfind(" ", 0, max_chars)
        return semantic_prefix[: cut if cut > 0 else max_chars].strip(), True
    rem = max_chars - len(semantic_prefix) - 2
    if rem <= 128 or len(work_q.strip()) <= len(semantic_prefix) + 32:
        return (semantic_prefix or work_q[:max_chars].strip()), True
    tail_len = min(len(work_q), max(512, int(rem * 0.65)))
    head_len = max(0, rem - tail_len - 1)
    head_part = work_q[:head_len].strip() if head_len > 64 else ""
    tail_part = work_q[-tail_len:].strip() if tail_len > 0 else ""
    combined = "\n".join(p for p in (semantic_prefix, head_part, tail_part) if p).strip()
    if len(combined) > max_chars:
        cut = combined.rfind(" ", 0, max_chars)
        combined = combined[: cut if cut > 0 else max_chars].strip()
    return combined, True

def _hermes_root() -> Path:
    return resolve_hermes_home()  # C2-T2: delegacja do atomowego resolvera (koniec duplikatu Path.home()).

def _safe_paste_read(path_str: str) -> str | None:
    """Odczyt pliku pasty TYLKO spod ~/.hermes/ (resolve + is_relative_to). Zwroci head 1536 + tail 1536 znakow albo None (sciezka poza rootem / brak"""
    try:
        candidate = Path(path_str).expanduser()
        if not candidate.is_absolute():
            # wzgledne ".hermes/composer-pastes/..." — traktuj jak sciezke od home
            if str(candidate).startswith(".hermes"):
                candidate = Path.home() / candidate
            else:
                candidate = _hermes_root() / candidate
        resolved = candidate.resolve()
        if not resolved.is_relative_to(_hermes_root().resolve()):
            return None
        if not resolved.is_file():
            return None
        body = resolved.read_text(encoding="utf-8", errors="ignore")
        if not body.strip():
            return None
        if len(body) <= _DEREF_HEAD_CHARS + _DEREF_TAIL_CHARS:
            return body
        return body[:_DEREF_HEAD_CHARS] + "\n" + body[-_DEREF_TAIL_CHARS:]
    except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
        log_event("cognitive.retrieval.prefetch", "DEBUG", "dereference @file skipped for %s: %s", str(path_str)[:48], exc)
        return None

def extract_semantic_query_core(text: str) -> tuple[str, list[str]]:
    """(1) Wycina szum transportowy; (2) dereferencjuje @file: gdy rdzen < 64 znakow; (3) chroni przed redukcją do '...'."""
    if not text or not text.strip():
        return "", []
    core, removed = _strip_transport_noise(text)
    core = _GENERIC_SHELL_RE.sub("", core).strip(" \t\n\r`\"'.")

    paste_refs = _PASTE_REF.findall(text)
    if paste_refs and len(core) < _DEREF_MIN_REMAINDER:
        for ref in paste_refs[:2]:
            payload = _safe_paste_read(ref)
            if payload is None:
                continue
            clean_payload, payload_removed = _strip_transport_noise(payload)
            removed.extend(payload_removed)
            if not clean_payload.strip():
                continue
            core = f"{core} {clean_payload}".strip() if core else clean_payload.strip()
            break

    meaningful_toks = [t for t in core.split() if len(t.strip(".,!?:;\"'()[]{}")) >= 2]
    if len(core) < 16 or len(meaningful_toks) < 2:
        utterance, entities = _extract_user_utterance_and_entities(text)
        parts: list[str] = []
        if utterance:
            parts.append(utterance)
        if entities:
            ent_str = " ".join(e for e in entities if e.lower() not in utterance.lower())
            if ent_str:
                parts.append(ent_str)
        if parts:
            reconstructed = " ".join(parts).strip()
            if len(reconstructed) > len(core):
                core = reconstructed

    return core, removed

_phatic = LanguageAssetManager.get_instance().get_phatic_tokens("pl")
_TRIVIAL = tuple(_phatic.get("trivial", []))
_CONT = tuple(_phatic.get("continuation", []))
_PHATIC_ALL = frozenset(_TRIVIAL) | frozenset(_CONT)
_CONV_FILLER = frozenset({"jak", "się", "sie", "dziś", "dzis", "masz", "tam", "co", "u", "ciebie", "wielkie", "za", "pomoc", "rozumiem", "do", "usłyszenia", "uslyszenia"})
_PHATIC_WORDS = frozenset(w for phrase in _PHATIC_ALL for w in phrase.split()) | _CONV_FILLER
# V250 (OPEN-2): encje/identyfikatory techniczne = cokolwiek z cyfrą w środku wyrazu,
# snake/camel/kebab/dot-case, separatorami : / . — strukturalnie, nie słownikowo.
_TECH_ENTITY_RE = re.compile(r"[A-Za-z0-9]*\d[A-Za-z0-9_]*|[a-z]+[_\-.:][a-zA-Z0-9]+|[a-z]+[A-Z][a-z]+|[A-Z]{2,}\w*|\w+/\w+")

# V327-B (SELEKTYWNOŚĆ): trafienie grafowe to UMIARKOWANE przesunięcie progu, nie podłoga.
# Stary `min(prior, 0.25)` zwalniał admisję 49/49 (100%) przy has_strong_graph.
GRAPH_THRESHOLD_MAX_SHIFT: float = 0.05
GRAPH_THRESHOLD_FLOOR: float = 0.30


def compute_effective_threshold(prior: float, has_strong_graph: bool = False) -> float:
    """Czysta bramka progu (V327-B): silny graf obniża próg o max GRAPH_THRESHOLD_MAX_SHIFT,
    nigdy poniżej GRAPH_THRESHOLD_FLOOR. Bez grafu — prior bez zmian."""
    p = float(prior)
    if not has_strong_graph:
        return p
    return max(p - GRAPH_THRESHOLD_MAX_SHIFT, GRAPH_THRESHOLD_FLOOR)


_CONT_PREFIXES = ("kontyn", "działaj", "dzialaj", "dalej", "rób", "rob", "lecimy")


def _levenshtein_le1(a: str, b: str) -> bool:
    if a == b:
        return True
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(1 for x, y in zip(a, b, strict=True) if x != y) <= 1
    shorter, longer = (a, b) if len(a) < len(b) else (b, a)
    i = j = diffs = 0
    while i < len(shorter) and j < len(longer):
        if shorter[i] != longer[j]:
            diffs += 1
            if diffs > 1:
                return False
            j += 1
        else:
            i += 1
            j += 1
    return True


def is_continuation_query(query: str) -> bool:
    """V250/V286: kontynuacja dla krótkich fraz fatycznych (<=4 słów, <32 znaki, zero encji) oraz literówek <=1."""
    clean = re.sub(r"[^\w\s]", "", query.lower()).strip()
    words = clean.split()
    if not words or len(words) > 4 or len(clean) >= 32 or _TECH_ENTITY_RE.search(query):
        return False
    if words[0] in _CONT:
        return True
    if len(words) <= 3:
        return any(
            w.startswith(_CONT_PREFIXES) or any(_levenshtein_le1(w, c) for c in _CONT if len(c) >= 5)
            for w in words
        )
    return False


def is_trivial_prompt(query: str) -> bool:
    """V250 (OPEN-2): trywialne WTEDY I TYLKO gdy <=5 slow ORAZ <36 znaki ORAZ wszystkie slowa fatyczne ORAZ zero encji technicznych/identyfikatorow."""
    clean = re.sub(r"[^\w\s]", "", query.lower()).strip()
    words = clean.split()
    if not words or len(words) > 5 or len(clean) >= 36:
        return False
    if _TECH_ENTITY_RE.search(query):
        return False
    if clean in _PHATIC_ALL or clean in (
        "kontynuj działanie",
        "kontynuuj działanie",
        "kontynuj dzialanie",
        "kontynuuj dzialanie",
    ):
        return True
    return all(w in _PHATIC_WORDS for w in words)


_INTENT_KWS = LanguageAssetManager.get_instance().get_intent_keywords("pl")


def should_retrieve_query(
    query: str,
    explicit_entities: list[str] | None = None,
    canonicalizer: Any | None = None,
) -> tuple[bool, list, str]:
    # V217 W1-3: preprocessing rdzenia PRZED tokenizacją — szum transportowy
    # (paste'y composer, delegacje) nigdy nie trafia do detekcji i query_stems.
    core_q, _noise = extract_semantic_query_core(query)
    core_q = core_q.strip()
    if not core_q and (query or "").strip():
        return False, [], "transport_noise_only"
    gate_text = core_q or (query or "")
    if re.fullmatch(r"(?:read_file|write_file|edit_file|run_command|grep|rg)\b[^\n]{0,80}", gate_text.strip()):
        return False, [], "tool_log_noise"
    if is_trivial_prompt(gate_text):
        return False, [], "conversational_turn_no_entity"
    detected: list[str] = []
    if explicit_entities:
        if canonicalizer is not None and hasattr(canonicalizer, "canonicalize_list"):
            detected.extend(canonicalizer.canonicalize_list(explicit_entities))
        else:
            detected.extend(explicit_entities)
    # Colon-separated entity keys
    for m in re.findall(r"\b[A-Za-z0-9_-]+:[A-Za-z0-9_:-]+\b", gate_text):
        if m not in detected:
            detected.append(m)
    # Alphanumeric nodes (e.g. node1, port8080, p1, p2)
    for m in re.findall(r"\b[A-Za-z]+[0-9]+\b", gate_text):
        if m not in detected:
            detected.append(m)
    msg_clean = gate_text.lower().strip()
    for kw in _INTENT_KWS:
        if kw in msg_clean and kw not in detected:
            detected.append(kw)
    return (True, detected, f"entity_match: {detected}") if detected else (True, [], "semantic_turn")


@dataclass(slots=True)
class GateDecision:
    should_retrieve: bool
    reason: str
    threshold: float
    threshold_selection_reason: str
    # V330-C F-09: telemetry PRZED/PO progu — prior = próg kalibracji (przed
    # modulacją graf/JEPA/homeostazą), top_score = rzeczywisty top fused score.
    # Umożliwiają producentowi refitu budowa par (score, akceptacja) z `exact`
    # proweniencji zamiast cenzury granicznej.
    prior_threshold: float = 0.0
    top_score: float = -1.0


_SYSTEM_NOTIFICATION_PREFIXES = (
    "[important: background process", "[system:", "<system_message>", "<system-reminder>",
    "[message] timestamp=", "[the user sent an image", "[the user attached an image",
    "[image description:", "[attached image", "[user sent an image",
)
CONTINUATION_MIN_SCORE: float = 0.18
_TOOL_AND_FUNCTIONAL_META_STEMS = frozenset({
    "pełny", "cały", "przeczytać", "czytać", "móc", "zrobić", "plik",
    "read_file", "offset", "limit", "skil", "skill", "read", "omitted", "middle", "middl", "fila", "file",
})


def _unc_diag_dict(unc: UncertaintyDecomposition, decision: str | None = None) -> dict[str, Any]:
    return {
        "u_alea_nats": unc.u_alea_nats, "u_epist_nats": unc.u_epist_nats,
        "u_contra_nats": unc.u_contra_nats, "u_total_nats": unc.u_total_nats,
        "shannon_entropy_bits": unc.shannon_entropy_bits, "gibbs_beta_star": unc.beta_star,
        "effective_pool_n_eff": unc.n_eff, "epistemic_decision": decision or unc.decision_state,
    }


def _lemma_content_words(q: str) -> list[str]:
    """Content lemma stems of query (without stopwords/meta/phatic/numbers)."""
    out: list[str] = []
    for w in re.sub(r"[\W_]+", " ", q.lower()).split():
        if len(w) < 4 or w.isdigit() or w in QUERY_META_STOPWORDS or w in _PHATIC_ALL:
            continue
        stem = normalize_token(w)
        if stem and stem not in QUERY_META_STOPSTEMS and stem not in out:
            out.append(stem)
    return out


def _check_early_gate_skip_soa(q: str, batch: CandidateSoABatch) -> GateDecision | None:
    if q.lower().startswith(_SYSTEM_NOTIFICATION_PREFIXES):
        return GateDecision(False, "system_notification", 0.0, "policy_skip")
    if not q:
        n = len(batch)
        has_hot = any(
            (int(batch.channel_mask[i]) & BIT_HOT) != 0
            and not any(batch.subjects[i].lower().startswith(p) for p in PERSISTENT_KEY_PREFIXES)
            for i in range(n)
        )
        return GateDecision(has_hot, "empty_query_hot" if has_hot else "empty_query", 0.0, "structural_skip")
    if is_trivial_prompt(q):
        return GateDecision(False, "casual_greeting", 0.0, "structural_skip")
    if is_continuation_query(q):
        n = len(batch)
        hot_idx = [
            i for i in range(n)
            if (int(batch.channel_mask[i]) & BIT_HOT) != 0
            and not any(batch.subjects[i].lower().startswith(p) for p in PERSISTENT_KEY_PREFIXES)
        ]
        if not hot_idx:
            return GateDecision(False, "continuation_prompt", 0.0, "structural_skip")
        has_above = any(float(batch.fused_scores[i]) >= CONTINUATION_MIN_SCORE for i in hot_idx)
        if not has_above:
            return GateDecision(False, "continuation_below_threshold", CONTINUATION_MIN_SCORE, "structural_skip")
        return GateDecision(True, "continuation", CONTINUATION_MIN_SCORE, "structural_skip")
    return None


def _lemma_coverage_soa(q: str, batch: CandidateSoABatch) -> float:
    raw_words = [w for w in re.sub(r"[\W_]+", " ", q.lower()).split() if len(w) >= 4 and not w.isdigit() and w not in QUERY_META_STOPWORDS and w not in _PHATIC_ALL]
    stems = _lemma_content_words(q)
    if not stems and not raw_words:
        return 1.0
    n = len(batch)
    text = " ".join(f"{batch.keys[i]} {batch.subjects[i]} {batch.objects[i]}" for i in range(n)).lower()
    raw_toks = set(re.findall(r"[^\W_]+", text)) - _TOOL_AND_FUNCTIONAL_META_STEMS
    norm_toks = {normalize_token(t) for t in raw_toks} - _TOOL_AND_FUNCTIONAL_META_STEMS
    if "moduł" in norm_toks or "module" in norm_toks:
        norm_toks.update(("moduł", "module"))
    all_toks = raw_toks | norm_toks
    targets = stems or raw_words
    hits = sum(1 for i, s in enumerate(targets) if (s and s in all_toks) or (i < len(raw_words) and raw_words[i] in raw_toks))
    return hits / len(targets)


def _is_verified_exact_key_in_query(k_low: str, q_low: str) -> bool:
    """Word-boundary literal key match blocking bare un-namespaced generic words in multi-word queries."""
    if not k_low or len(k_low) < 3:
        return False
    if not re.search(rf"(?<![\w:_-]){re.escape(k_low)}(?![\w:_-])", q_low):
        return False
    if ":" in k_low or k_low == q_low.strip():
        return True
    if len(q_low.split()) <= 1:
        return k_low == re.sub(r"^[\W_]+|[\W_]+$", "", q_low)
    reg = DomainProfileRegistry.get_instance()
    known = {str(t).lower() for t in reg.get_all_developer_tools()} | {
        str(e.get("canonical_id", "")).lower() for e in reg.get_all_entities()
    }
    return k_low in known


def evaluate_gate(
    query: str,
    batch: CandidateSoABatch,
    calibration_engine: Any | None = None,
    jepa_divergence: float | None = None,
    conformal_quantile: float | None = None,
) -> GateDecision:
    """Single canonical gate threshold owner: prior (PAVA/0.50) -> graph/JEPA modulation -> closed Conformal PID homeostasis band."""
    if not isinstance(batch, CandidateSoABatch):
        raise TypeError(f"evaluate_gate requires CandidateSoABatch, got {type(batch).__name__}")
    q = query.strip()
    early = _check_early_gate_skip_soa(q, batch)
    if early is not None:
        return early

    is_sym = is_symbolic_or_identifier(q)
    if (
        calibration_engine is not None
        and getattr(calibration_engine, "enabled", False)
        and getattr(calibration_engine, "calibrator", None) is None
        and getattr(calibration_engine, "artifact_path", None) is not None
        and hasattr(calibration_engine, "load_validated_artifact")
    ):
        reloaded = calibration_engine.load_validated_artifact(calibration_engine.artifact_path)
        if reloaded is not None:
            calibration_engine.calibrator = reloaded
    has_cal = bool(calibration_engine and getattr(calibration_engine, "enabled", False) and getattr(calibration_engine, "calibrator", None))
    if not has_cal:
        log_event("cognitive.retrieval.prefetch", "INFO", "[CALIB:disabled] evaluate_gate BEFORE threshold: calibration engine absent/disabled — prior=structural_default (zero learned gate)")
    prior = float(calibration_engine.get_threshold(query_type="symbolic" if is_sym else "prose", default=STRUCTURAL_DEFAULT_THRESHOLD)) if has_cal else STRUCTURAL_DEFAULT_THRESHOLD
    reason = "learned" if has_cal else "structural_default"

    n = len(batch)
    if n == 0:
        return GateDecision(False, "empty_pool", prior, reason, prior, 0.0)

    cov_pool = _lemma_coverage_soa(q, batch)
    stems_q = _lemma_content_words(q)
    vec_best_pre = float(np.max(batch.raw_dense)) if len(batch.raw_dense) == n else 0.0
    has_strong_graph = bool(np.any(batch.raw_ppr >= 0.70)) and (cov_pool > 0.0 or vec_best_pre >= CANONICAL_CONSTANTS.epistemic_gain_trigger) and (cov_pool >= CANONICAL_CONSTANTS.lemma_coverage_floor or is_sym or len(stems_q) < 3)

    # 1. Prior -> 2. Graph/JEPA modulation (V327-B: umiarkowane przesunięcie, nie podłoga)
    effective_thresh = compute_effective_threshold(prior, has_strong_graph)
    surprise_active = False
    if jepa_divergence is not None and float(jepa_divergence) > 0.15:
        effective_thresh = effective_thresh * max(0.85, 1.0 - min(0.15, float(jepa_divergence)))
        surprise_active = True

    # 3. Closed Conformal PID homeostasis band modulation [homeo_min, homeo_max]
    if conformal_quantile is not None and float(conformal_quantile) > 0.0:
        homeo_max = min(HOMEO_BAND_MAX, max(HOMEO_BAND_MIN, float(conformal_quantile)))
        homeo_min = GRAPH_THRESHOLD_FLOOR if has_strong_graph else HOMEO_BAND_MIN
        effective_thresh = max(homeo_min, min(homeo_max, effective_thresh))
        if not has_cal and not surprise_active:
            reason = "homeostasis_band"
    else:
        effective_thresh = max(0.10, effective_thresh)

    scores = batch.fused_scores if len(batch.fused_scores) == n else batch.raw_dense
    max_score = float(np.max(scores))
    max_idx = int(np.argmax(scores))
    pool_matched = int(round(cov_pool * len(stems_q))) if stems_q else 0
    q_low = q.lower()
    q_lit_words = [w for w in re.sub(r"[\W_]+", " ", q_low).split() if len(w) >= 3 and not w.isdigit() and w not in QUERY_META_STOPWORDS and w not in _PHATIC_ALL]
    has_exact_kv_hot_hit = False
    for idx_i in range(n):
        if (int(batch.channel_mask[idx_i]) & (BIT_KV | BIT_HOT)) == 0:
            continue
        k_low = (batch.keys[idx_i] or "").lower()
        cand_blob = f"{k_low} {batch.subjects[idx_i]} {batch.objects[idx_i]}".lower()
        cand_toks = set(re.findall(r"[^\W_]+", cand_blob))
        if _is_verified_exact_key_in_query(k_low, q_low) or (q_lit_words and all(w in cand_toks or w in cand_blob for w in q_lit_words)):
            has_exact_kv_hot_hit = True
            break

    if cov_pool == 0.0 and not has_exact_kv_hot_hit:
        vec_best = float(np.max(batch.raw_dense))
        lex_best = float(np.max(batch.raw_bm25)) if len(batch.raw_bm25) == n else 0.0
        snr = max_score / (float(np.median(scores)) + 1e-9)
        if not has_strong_graph and ((lex_best <= 0.15 and vec_best < 0.28) or (max_score < effective_thresh and (vec_best < 0.18 or snr < 2.2))):
            return GateDecision(False, "zero_lemma_skip", effective_thresh, reason, prior, float(max_score))

    if len(stems_q) >= 3 and not has_strong_graph and not has_exact_kv_hot_hit:
        top_text = f"{batch.keys[max_idx]} {batch.subjects[max_idx]} {batch.objects[max_idx]}".lower()
        top_toks = set(normalize_token(t) for t in re.findall(r"[^\W_]+", top_text)) - _TOOL_AND_FUNCTIONAL_META_STEMS
        top_cov = sum(1 for s in stems_q if s and s in top_toks) / len(stems_q)
        if top_cov == 0.0 and pool_matched >= 2:
            for cand_i in range(n):
                if cand_i == max_idx or float(scores[cand_i]) < effective_thresh:
                    continue
                c_txt = f"{batch.keys[cand_i]} {batch.subjects[cand_i]} {batch.objects[cand_i]}".lower()
                c_toks = {normalize_token(t) for t in re.findall(r"[^\W_]+", c_txt)} - _TOOL_AND_FUNCTIONAL_META_STEMS
                c_cov = sum(1 for s in stems_q if s and s in c_toks) / len(stems_q)
                if c_cov > top_cov:
                    top_cov = c_cov
                    break
        vec_best = float(np.max(batch.raw_dense))
        high_dense_rescue = (vec_best >= 0.85 or max_score >= 0.90) and cov_pool >= 0.30
        exact_key = _is_verified_exact_key_in_query((batch.keys[max_idx] or "").lower(), q_low)
        if not high_dense_rescue and ((cov_pool < CANONICAL_CONSTANTS.lemma_coverage_floor and pool_matched < 2) or top_cov == 0.0) and vec_best < 0.38 and not exact_key:
            return GateDecision(False, "low_lemma_coverage", effective_thresh, reason, prior, float(max_score))

    if cov_pool < 0.15 and pool_matched < 2 and not has_strong_graph and not has_exact_kv_hot_hit:
        vec_best = float(np.max(batch.raw_dense))
        exact_key = _is_verified_exact_key_in_query((batch.keys[max_idx] or "").lower(), q_low)
        if vec_best < 0.55 and not exact_key:
            return GateDecision(False, "zero_lemma_coverage", effective_thresh, reason, prior, float(max_score))

    if max_score < effective_thresh - 1e-9:
        if has_exact_kv_hot_hit:
            return GateDecision(True, "exact_literal_kv_hot_rescue", effective_thresh, reason, prior, float(max_score))
        ts_reason = "jepa_surprise_modulation" if surprise_active else reason
        return GateDecision(False, "below_threshold", effective_thresh, ts_reason, prior, float(max_score))

    if surprise_active and max_score < prior:
        decision_reason = "jepa_surprise_boost"
    elif has_strong_graph and max_score < prior:
        decision_reason = "graph_hit"
    else:
        decision_reason = "accepted"
    ts_reason = "jepa_surprise_modulation" if surprise_active else reason
    return GateDecision(True, decision_reason, effective_thresh, ts_reason, prior, float(max_score))


def _materialize_rows(batch: CandidateSoABatch, indices: Sequence[int]) -> list[dict[str, Any]]:
    """JEDYNY punkt materializacji SoA kolumn -> wiersz dict: granica renderera/RPC."""
    return [batch.materialize_dict(int(i)) for i in indices]


def _top_row(batch: CandidateSoABatch, idx: int) -> dict[str, Any]:
    """Wiersz top-1 z typed kolumn SoA (dense = max(platt, raw), jak w materialize_dict)."""
    return {
        "key": batch.keys[idx], "subject": batch.subjects[idx] if idx < len(batch.subjects) else batch.keys[idx],
        "score": round(float(batch.fused_scores[idx]), 4) if len(batch.fused_scores) > idx else 0.0,
        "dense_score": round(max(float(batch.platt_dense[idx]) if len(batch.platt_dense) > idx else 0.0, float(batch.raw_dense[idx])), 4),
        "sparse_score": round(float(batch.raw_bm25[idx]), 4), "graph_score": round(float(batch.raw_ppr[idx]), 4)}


class PrefetchEngine:
    """Single SoA Retrieval Orchestrator (gather -> score_bm25_soa -> fuse_soa -> single gate -> 0/1 knapsack render)."""

    @staticmethod
    def format_inprocess_records(records: list[Any], query: str, max_tokens: int = 1500) -> dict[str, str | int | list[MemoryRecord]]:
        """Packs pre-fetched MemoryRecord items via 0/1 knapsack and renders context block directly."""
        if not records:
            return {"formatted_context": "", "selected_facts": [], "estimated_tokens": 0}
        mem_records = [
            r if isinstance(r, MemoryRecord) else MemoryRecord.model_validate(r)
            for r in records
        ]
        packed = pack_knapsack_01(mem_records, budget=max_tokens, query=query)
        ctx = render_context_block(packed)
        return {
            "selected_facts": packed,
            "formatted_context": ctx,
            "estimated_tokens": sum(estimate_tokens(r) for r in packed),
        }

    def __init__(
        self, engine: Any | None = None, calibration_engine: Any | None = None,
        default_limit: int = 50, default_token_budget: int = 1500,
    ) -> None:
        self.engine = engine
        self.calibration_engine = calibration_engine
        self.default_limit = default_limit
        self.default_token_budget = default_token_budget
        self.enable_calibrated_thresholds: bool = True
        self._pid_lock = threading.Lock()
        self._conformal_pid = ConformalPIDController(alpha=0.10, kp=0.15, ki=0.05, kd=0.01, init_q=STRUCTURAL_DEFAULT_THRESHOLD)
        self._last_conformal_quantile: float = float(self._conformal_pid.quantile)

    def record_conformal_feedback(self, *, covered: bool, query_type: str | None = "prose") -> float:
        """Closes Conformal PID loop from external outcome/corroboration/OOD feedback."""
        with self._pid_lock:
            self._last_conformal_quantile = float(self._conformal_pid.update(covered=bool(covered), query_type=query_type))
            return self._last_conformal_quantile

    def snapshot_conformal_pid(self, query_type: str | None = None) -> tuple[float, int, float, float]:
        """Thread-safe snapshot of (quantile, steps, integral_err, prev_err) for control persist."""
        with self._pid_lock:
            pid = self._conformal_pid
            if query_type is not None and hasattr(pid, "get_quantile"):
                q_val = float(pid.get_quantile(query_type=query_type))
            else:
                q_val = float(pid.quantile)
            return q_val, int(pid.steps or 0), float(pid._integral_err or 0.0), float(pid._prev_err or 0.0)
    @property
    def _dedup_cache(self) -> dict[str, tuple[float, bool, RecallReceipt]]: return _INSTANCES_DEDUP_CACHE.setdefault(self, {})
    @_dedup_cache.setter
    def _dedup_cache(self, val: Any) -> None: _INSTANCES_DEDUP_CACHE[self] = val
    @property
    def _in_flight(self) -> dict[str, asyncio.Future[RecallReceipt]]: return _INSTANCES_IN_FLIGHT.setdefault(self, {})
    @property
    def dedup_ttl_seconds(self) -> float: return _DEDUP_TTL_SECONDS
    def _resolve_context(
        self, params: dict[str, Any], engine: Any | None, calibration_engine: Any | None, orchestrator: Any | None,
    ) -> tuple[str, Any, int, int, bool, Any, Any, Any, bool]:
        """Parsuje params i rozwiązuje efektywne zależności (engine/cal/orchestrator)."""
        q, s_id = str(params.get("query") or "").strip(), params.get("session_id")
        lim, bud = int(params.get("limit") or self.default_limit), int(params.get("token_budget") or params.get("budget") or params.get("max_tokens") or self.default_token_budget)
        f, eng = bool(params.get("force", False)), engine or self.engine
        cal = calibration_engine or self.calibration_engine or getattr(eng, "calibration_engine", None)
        orch = orchestrator or getattr(eng, "orchestrator", None)
        en_cal = bool(params.get("enable_calibrated_thresholds", getattr(eng, "enable_calibrated_thresholds", self.enable_calibrated_thresholds)))
        return q, s_id, lim, bud, f, eng, cal, orch, en_cal
    @staticmethod
    def _check_sync(check_sync_callback: Any | None) -> None:
        if check_sync_callback is not None:
            try:
                check_sync_callback()
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                log_event('cognitive.retrieval', 'DEBUG', 'check_sync_callback error: %s', exc)
    @staticmethod
    def _make_skip(query: str, reason: str, sel_reason: str, mode: str, clause: str, latency_ms: float = 0.0) -> RecallReceipt:
        get_telemetry_sink().log_recall_skip(
            query=query,
            mode=mode,
            pool_counts={},
            gate_reason=reason,
            threshold=0.0,
            max_score=0.0,
            score_clause=clause,
            latency_ms=latency_ms,
            query_type="symbolic" if is_symbolic_or_identifier(query) else "prose",
            strict=True,
        )
        return RecallReceipt(
            status="ok", query=query, skipped=True, reason=reason,
            decision_state="ABSTAIN_UNKNOWN", threshold=0.0,
            threshold_selection_reason=sel_reason, latency_ms=float(latency_ms),
            candidate_table=CANDIDATE_SOA_ARROW_SCHEMA.empty_table(),
        )
    @staticmethod
    def _fast_policy_skip(query: str, force: bool) -> RecallReceipt | None:
        if not force and query.lower().strip().startswith(_SYSTEM_NOTIFICATION_PREFIXES):
            return PrefetchEngine._make_skip(query, "system_notification", "policy_gate_fast_exit", "FAST_POLICY", "(fast_exit)")
        return None
    def _score_pool(
        self, query: str, params: dict[str, Any], candidates: CandidateSoABatch, eff_cal: Any | None,
        eff_engine: Any | None = None, query_vector: Sequence[float] | None = None, tracker: Any | None = None,
    ) -> CandidateSoABatch:
        """Executes single columnar SoA scoring pipeline (BM25 + C++23 fuse_soa)."""
        if not isinstance(candidates, CandidateSoABatch):
            raise TypeError(f"_score_pool requires CandidateSoABatch, got {type(candidates).__name__}")
        batch: CandidateSoABatch = candidates
        with (tracker.span("score_bm25") if tracker is not None else contextlib.nullcontext()):
            score_bm25_soa(query, batch)
        with (tracker.span("tensor_fuse_cpp23") if tracker is not None else contextlib.nullcontext()):
            jepa_vec = params.get("jepa_predicted_state")
            eff_eng = eff_engine or self.engine
            latent = getattr(eff_eng, "latent", None) if eff_eng else None
            if jepa_vec is None and latent is not None:
                ms_fn = getattr(latent, "multi_scale_context_vector", None)
                jepa_vec = ms_fn() if callable(ms_fn) else getattr(getattr(latent, "current_state", None), "vector", None)
            if query_vector is not None and latent is not None and callable(getattr(latent, "measure_query_divergence", None)):
                latent.measure_query_divergence(query_vector)
            if "jepa_divergence" in params and params["jepa_divergence"] is not None:
                jepa_div = float(params["jepa_divergence"])
            else:
                jepa_div = float(getattr(latent, "last_divergence", 0.0) if latent else 0.0)
            regime = getattr(eff_eng, "current_epistemic_regime", "CRYSTALLIZED") if eff_eng else "CRYSTALLIZED"
            ttt_proto = params.get("ttt_zq_proto")
            ttt_layer = getattr(eff_eng, "ttt", None) or getattr(eff_eng, "ttt_layer", None)
            if ttt_proto is None and ttt_layer is not None and query_vector is not None:
                q_arr = np.asarray(query_vector, dtype=np.float64)
                q_64 = project_vector_orthonormal(q_arr, target_dim=64).astype(np.float32)
                ttt_dim = int(getattr(ttt_layer, "input_dim", 64))
                q_in = q_64.astype(np.float64) if ttt_dim == 64 else project_vector_orthonormal(q_arr, target_dim=ttt_dim)
                z_raw = ttt_layer.forward(q_in) if hasattr(ttt_layer, "forward") else (q_in @ ttt_layer.effective_weights() if callable(getattr(ttt_layer, "effective_weights", None)) else None)
                if z_raw is not None:
                    ttt_proto = _blend_ttt_proto(q_64, z_raw)
                else:
                    ttt_proto = q_64
            elif ttt_proto is None and query_vector is not None:
                qv_arr = np.asarray(query_vector, dtype=np.float32)
                if qv_arr.ndim == 1 and qv_arr.shape[0] == 512:
                    ttt_proto = project_vector_orthonormal(qv_arr, target_dim=64).astype(np.float32)
            if jepa_vec is not None and latent is not None and callable(getattr(latent, "hopfield_retrieve", None)):
                try:
                    jepa_vec, _ = latent.hopfield_retrieve(jepa_vec)
                except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                    log_event("cognitive.retrieval.prefetch", "DEBUG", "hopfield_retrieve failed: %s", exc)
            budget = int(params.get("token_budget") or params.get("budget") or params.get("max_tokens") or self.default_token_budget)
            TensorRetrievalFuser.fuse_soa(
                batch=batch,
                jepa_predicted_state=jepa_vec,
                jepa_divergence=jepa_div,
                regime=regime,
                token_budget=budget,
                precision_tensor=getattr(eff_eng, "precision_tensor", None) if eff_eng is not None else None,
                ttt_zq_proto=ttt_proto,
            )
        max_bonus = float(np.max(batch.b_jepa)) if len(batch.b_jepa) > 0 else 0.0
        if max_bonus > 0.0:
            top_sc = float(np.max(batch.fused_scores)) if len(batch.fused_scores) > 0 else 0.0
            get_telemetry_sink().log_cortex_retrieve(query=query, trajectory_bonus=max_bonus, candidates_fused=len(batch), top_score=top_sc)
        return batch
    @staticmethod
    def _is_calibrator_active(eff_cal: Any | None) -> bool:
        return bool(eff_cal and getattr(eff_cal, "enabled", False) and getattr(eff_cal, "calibrator", None) is not None and getattr(eff_cal.calibrator, "knots_x", None))

    @staticmethod
    def _apply_calibrated_probs_soa(
        query: str, batch: CandidateSoABatch, win_idx: np.ndarray, eff_scores: np.ndarray, eff_cal: Any | None,
    ) -> dict[int, float]:
        """Vectorized SoA calibration probability lookup for winning indices without dict materialization."""
        if not PrefetchEngine._is_calibrator_active(eff_cal) or len(win_idx) == 0:
            return {}
        q_type = "symbolic" if is_symbolic_or_identifier(query) else "prose"
        score_col = np.asarray(eff_scores[win_idx], dtype=np.float64)
        med_score = float(np.median(score_col))
        log_q_len = float(np.log(max(1, len(query.split()))))
        dense_col = np.asarray(batch.raw_dense[win_idx], dtype=np.float64)
        sparse_col = np.asarray(batch.raw_bm25[win_idx], dtype=np.float64)
        x_cols = np.column_stack((dense_col, sparse_col, score_col - med_score, np.full(len(win_idx), log_q_len)))
        out: dict[int, float] = {}
        for pos, idx_val in enumerate(win_idx):
            prob = eff_cal.predict_proba(score=float(score_col[pos]), query_type=q_type, x_multivariate=x_cols[pos])
            out[int(idx_val)] = round(float(prob), 4)
        return out
    @staticmethod
    def _gate_diagnostics(
        query: str, candidates: CandidateSoABatch, scored: CandidateSoABatch, eff_cal: Any | None,
        eff_engine: Any | None = None, params: dict[str, Any] | None = None,
        prefetch_engine: Any | None = None,
    ):
        """Gate + channel diagnostics: (gate, mode_diag, q_stems_diag, ch_counts)."""
        jepa_div = 0.0
        if params and "jepa_divergence" in params and params["jepa_divergence"] is not None:
            jepa_div = float(params["jepa_divergence"])
        elif eff_engine is not None:
            latent_mod = getattr(eff_engine, "latent", None)
            if latent_mod is not None:
                jepa_div = float(getattr(latent_mod, "last_divergence", 0.0) or 0.0)
        if eff_cal is not None and eff_engine is not None and getattr(eff_cal, "active_sensing", None) is None:
            as_mod = getattr(eff_engine, "active_sensing", None)
            if as_mod is not None:
                eff_cal.active_sensing = as_mod
        q_type = "symbolic" if is_symbolic_or_identifier(query) else "prose"
        conformal_q: float | None = None
        if prefetch_engine is not None and callable(getattr(prefetch_engine, "snapshot_conformal_pid", None)):
            try:
                snap_q, snap_steps, _int_err, _prev_err = prefetch_engine.snapshot_conformal_pid(query_type=q_type)
            except TypeError:
                snap_q, snap_steps, _int_err, _prev_err = prefetch_engine.snapshot_conformal_pid()
            if snap_steps > 0 or snap_q != float(STRUCTURAL_DEFAULT_THRESHOLD):
                conformal_q = snap_q
        gate = evaluate_gate(
            query=query,
            batch=scored,
            calibration_engine=eff_cal,
            jepa_divergence=jepa_div,
            conformal_quantile=conformal_q,
        )
        if prefetch_engine is not None and not gate.should_retrieve and gate.reason in ("zero_lemma_skip", "low_lemma_coverage", "zero_lemma_coverage"):
            if hasattr(prefetch_engine, "record_conformal_feedback"):
                try:
                    prefetch_engine.record_conformal_feedback(covered=False, query_type=q_type)
                except TypeError:
                    prefetch_engine.record_conformal_feedback(covered=False)
        q_stems_diag = _query_stems(query)
        mode_diag = "SYMBOLIC" if is_symbolic_or_identifier(query) else "PROSE"
        cm = candidates.channel_mask
        ch_counts: dict[str, int] = {
            "kv": int(np.count_nonzero(((cm & BIT_KV) != 0) | ((cm & (BIT_VEC | BIT_GRAPH | BIT_HOT)) == 0))),
            "vec": int(np.count_nonzero((cm & BIT_VEC) != 0)),
            "graph": int(np.count_nonzero((cm & BIT_GRAPH) != 0)),
            "hot": int(np.count_nonzero((cm & BIT_HOT) != 0)),
        }
        return gate, mode_diag, q_stems_diag, ch_counts
    @staticmethod
    def _format_top_rejected(scored: CandidateSoABatch) -> str:
        """Top-1 rejected record summary for skip telemetry."""
        if len(scored) == 0:
            return "none"
        idx = int(np.argmax(scored.fused_scores)) if len(scored.fused_scores) == len(scored) else 0
        top_rej = _top_row(scored, idx)
        return f"{top_rej['subject'][:36]}(s={top_rej['score']:.3f},d={top_rej['dense_score']:.2f},l={top_rej['sparse_score']:.2f},g={top_rej['graph_score']:.2f})"
    @staticmethod
    def _open_frontier_inquiry(envelope: Any, engine: Any = None) -> None:
        if envelope is None:
            return
        targets = []
        eng_as = getattr(engine, "active_sensing", None) if engine is not None else None
        if eng_as is not None and hasattr(eng_as, "open_inquiry"):
            targets.append(eng_as)
        g_as = get_active_sensing_engine()
        if g_as is not None and g_as not in targets and hasattr(g_as, "open_inquiry"):
            targets.append(g_as)
        for tgt in targets:
            tgt.open_inquiry(envelope)

    @staticmethod
    def _gate_skip_log(
        query: str, gate: Any, force: bool, ch_counts: dict[str, int],
        scored: CandidateSoABatch, mode_diag: str, q_stems_diag: list, tracker: Any | None = None, engine: Any | None = None,
    ) -> RecallReceipt | None:
        """Skip path when gate rejects (without force) — logs and returns RecallReceipt."""
        if gate.should_retrieve or force:
            return None
        n = len(scored)
        has_scores = n > 0 and len(scored.fused_scores) == n
        max_cand_score = float(np.max(scored.fused_scores)) if has_scores else 0.0
        best = _top_row(scored, int(np.argmax(scored.fused_scores))) if has_scores else None
        top_rej_info = PrefetchEngine._format_top_rejected(scored)
        if gate.reason in ("continuation_prompt", "empty_pool", "system_notification", "empty_query", "casual_greeting"):
            score_clause = "(short_circuit)"
        elif gate.reason in ("low_lemma_coverage", "zero_lemma_coverage", "zero_lemma_skip"):
            score_clause = f"lemma_cov={_lemma_coverage_soa(query, scored):.2f} < min_cov (max_score={max_cand_score:.3f})"
        else:
            score_clause = f"max_score={max_cand_score:.3f} < thresh={gate.threshold:.3f}"
        top_near_miss = None
        if best is not None:
            b_score, thr = float(best.get("score", 0.0)), float(gate.threshold)
            gap = round(max(0.0, thr - b_score), 4)
            if gap <= 0.10:
                top_near_miss = {
                    "key": str(best.get("key") or best.get("subject") or "none"),
                    "channel": "dense" if best.get("dense_score", 0.0) >= best.get("sparse_score", 0.0) else "bm25",
                    "delta_to_thresh": gap, "score": round(b_score, 4),
                }
        spans_bar = tracker.format_bar() if tracker is not None and hasattr(tracker, "format_bar") else None
        spans_ms = tracker.spans_ms if tracker is not None and hasattr(tracker, "spans_ms") else None
        lat_ms = float(tracker.total_elapsed_ms) if tracker is not None and hasattr(tracker, "total_elapsed_ms") else 0.0
        safe_stems = [s for s in dict.fromkeys(q_stems_diag) if len(s) <= 32][:12] if q_stems_diag else None
        get_telemetry_sink().log_recall_skip(
            query=query, mode=mode_diag, pool_counts=ch_counts, gate_reason=gate.reason,
            threshold=gate.threshold, max_score=max_cand_score, top_rejected=top_rej_info,
            score_clause=score_clause, latency_ms=lat_ms, stems=safe_stems, spans=spans_bar,
            spans_ms=spans_ms, top_near_miss=top_near_miss, query_type="symbolic" if is_symbolic_or_identifier(query) else "prose", strict=True,
        )
        inq = build_epistemic_inquiry(
            query=query, decision_state="ABSTAIN_UNKNOWN", u_epist_nats=1.2, u_contra_nats=0.0,
            entities=[str(top_near_miss.get("subject", ""))] if top_near_miss is not None else (),
        )
        if inq is not None:
            PrefetchEngine._open_frontier_inquiry(inq, engine=engine)
        details: dict[str, Any] = {"top_near_miss": top_near_miss}
        if spans_bar is not None:
            details["spans_bar"] = spans_bar
        return RecallReceipt(
            status="ok",
            query=query,
            skipped=True,
            reason=str(gate.reason),
            decision_state="ABSTAIN_UNKNOWN",
            threshold=float(gate.threshold),
            threshold_selection_reason=str(gate.threshold_selection_reason or ""),
            max_score=float(max_cand_score),
            latency_ms=float(lat_ms or 0.0),
            spans_ms=dict(spans_ms or {}),
            epistemic_inquiry=inq,
            candidate_table=candidate_soa_to_arrow(scored),
            details=details,
        )

    @staticmethod
    def _materialize_selected(
        batch: CandidateSoABatch, sel_idx: Sequence[int], eff_scores: np.ndarray,
        junk: np.ndarray, cal_map: dict[int, float], rescue_set: set[int],
    ) -> list[dict[str, Any]]:
        selected = _materialize_rows(batch, sel_idx)
        for d, idx in zip(selected, (int(i) for i in sel_idx), strict=True):
            if len(junk) > idx and junk[idx]:
                raw_s = float(batch.fused_scores[idx])
                adj_s = float(eff_scores[idx])
                if raw_s != adj_s:
                    d["junk_rank_raw"], d["score"] = raw_s, adj_s
                    d.setdefault("metadata", {})["junk_rank_penalty"] = JUNK_RANK_PENALTY
            if idx in cal_map:
                d["calibrated_prob"] = cal_map[idx]
                d.setdefault("metadata", {})["calibrated_prob"] = cal_map[idx]
            if idx in rescue_set:
                d.setdefault("metadata", {})["lemma_bound_rescue"] = True
        return selected

    def _assemble_selection(
        self, query: str, scored: CandidateSoABatch, gate: Any, force: bool, limit: int, eff_cal: Any | None,
    ) -> tuple[list[int], np.ndarray, np.ndarray, dict[int, float], set[int], RecallReceipt | None]:
        """Selects winning SoA indices & vectorized junk penalty without allocating row dicts."""
        batch: CandidateSoABatch = scored
        n = len(batch)
        soa_cols = soa_arrow_columns(batch)
        if gate.reason.startswith("continuation") or gate.reason.startswith("empty_query_hot"):
            min_thresh = float(gate.threshold or 0.0) if gate.reason.startswith("continuation") else 0.0
            hot_pre = ((soa_cols["channel_mask"] & BIT_HOT) != 0) & (soa_cols["fused_scores"] >= min_thresh)
            hot_idx = [int(i) for i in np.nonzero(hot_pre)[0] if not batch.subjects[i].lower().startswith(PERSISTENT_KEY_PREFIXES)][:limit]
            eff_s = np.asarray(batch.fused_scores, dtype=np.float64)
            junk = junk_mask_soa(batch)
            if not hot_idx and not force:
                get_telemetry_sink().log_recall_skip(
                    query=query, mode="CONTINUATION", pool_counts={}, gate_reason="continuation_prompt", threshold=0.0,
                    max_score=0.0, score_clause="(empty active session buffer)", latency_ms=0.0,
                    query_type="symbolic" if is_symbolic_or_identifier(query) else "prose", strict=True,
                )
                return [], eff_s, junk, {}, set(), RecallReceipt(
                    status="ok", query=query, skipped=True, reason="continuation_prompt",
                    decision_state="ABSTAIN_UNKNOWN", threshold=0.0,
                    threshold_selection_reason="no_active_session_working_memory",
                    candidate_table=candidate_soa_to_arrow(batch),
                )
            return hot_idx, eff_s, junk, {}, set(), None
        if n == 0:
            return [], np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.bool_), {}, set(), None

        wi = np.asarray(batch.winner_indices[:limit], dtype=np.int64)
        wi_in = wi[(wi >= 0) & (wi < n)]
        if not force:
            floor_thresh = max(0.18, 0.55 * float(gate.threshold or 0.0))
            dead = (soa_cols["raw_dense"][wi_in] < 0.15) & (soa_cols["raw_bm25"][wi_in] <= 1e-6) & (soa_cols["raw_ppr"][wi_in] <= 1e-6)
            win_list = [int(i) for i in wi_in[(~dead) & (soa_cols["fused_scores"][wi_in] >= floor_thresh)]]
        else:
            win_list = [int(i) for i in wi_in]
            seen_w = set(win_list)
            for idx in np.argsort(-batch.fused_scores, kind="mergesort"):
                ii = int(idx)
                if ii not in seen_w:
                    win_list.append(ii)
                    seen_w.add(ii)
                if len(win_list) >= limit:
                    break
        if not win_list:
            return [], np.asarray(batch.fused_scores, dtype=np.float64), junk_mask_soa(batch), {}, set(), None

        junk = junk_mask_soa(batch)
        eff_scores = np.asarray(batch.fused_scores, dtype=np.float64).copy()
        if np.any(junk):
            eff_scores[junk] = np.round(eff_scores[junk] * JUNK_RANK_PENALTY, 6)
        win_list.sort(key=lambda idx: (1 if junk[idx] else 0, -float(eff_scores[idx])))
        win_idx = np.asarray(win_list, dtype=np.int64)

        cal_active = self._is_calibrator_active(eff_cal)
        cal_map = self._apply_calibrated_probs_soa(query, batch, win_idx, eff_scores, eff_cal) if cal_active else {}
        rescue_set: set[int] = set()
        if not force:
            thr = float(gate.threshold or 0.0)
            sel_idx = [int(i) for i in win_list if (cal_map[i] if cal_active else float(eff_scores[i])) >= thr][:limit]
            sel_idx, rescue_set = self._lemma_bound_expansion(batch, win_list, eff_scores, sel_idx, junk, gate, limit)
            if sel_idx:
                sel_arr = np.asarray(sel_idx, dtype=np.int64)
                rel_ok = self._relevant_mask_soa(soa_cols, batch.metadata_list, sel_arr, max(0.18, 0.55 * thr), batch.fused_scores)
                sel_idx = [int(sel_arr[pos]) for pos in np.nonzero(rel_ok)[0]]
        else:
            sel_idx = win_list[:limit]
        return sel_idx, eff_scores, junk, cal_map, rescue_set, None

    @staticmethod
    def _relevant_mask_soa(
        soa_cols: dict[str, Any], metadata_list: list[dict[str, Any]], idx_arr: np.ndarray, floor: float, score_vec: np.ndarray,
    ) -> np.ndarray:
        """Vectorized SoA relevance floor blocking no_match and dead zero-channel rows."""
        if len(idx_arr) == 0:
            return np.zeros(0, dtype=np.bool_)
        alive = ~((soa_cols["raw_dense"][idx_arr] < 0.15) & (soa_cols["raw_bm25"][idx_arr] <= 1e-6) & (soa_cols["raw_ppr"][idx_arr] <= 1e-6))
        above_floor = score_vec[idx_arr] >= floor
        n_meta = len(metadata_list)
        not_no_match = np.fromiter(
            ("no_match" not in str(metadata_list[int(i)].get("relevance_reason") or "") if int(i) < n_meta else True for i in idx_arr),
            dtype=np.bool_, count=len(idx_arr),
        )
        return alive & above_floor & not_no_match

    @staticmethod
    def _lemma_bound_expansion(
        batch: CandidateSoABatch, scored_idx: Sequence[int], eff_scores: np.ndarray,
        selected_idx: list[int], junk: np.ndarray, gate: Any, limit: int,
    ) -> tuple[list[int], set[int]]:
        """V273 T2 (F-114/F-115): SoA index-based lemma-bound rescue without dict materialization."""
        if len(selected_idx) >= min(3, limit) or not selected_idx:
            return selected_idx, set()
        top_score = max((float(eff_scores[i]) for i in scored_idx), default=0.0)
        if top_score <= 0.0 or top_score < float(gate.threshold or 0.0):
            return selected_idx, set()
        floor = CANONICAL_CONSTANTS.epistemic_gain_trigger * top_score
        win = np.asarray(scored_idx, dtype=np.int32)
        blocked = np.zeros(len(batch), dtype=bool)
        blocked[np.asarray(selected_idx, dtype=np.int32)] = True
        cand = win[(~blocked[win]) & (~junk[win]) & (eff_scores[win] >= floor)]
        n_meta, n_src = len(batch.metadata_list), len(batch.sources)
        rescue: list[int] = []
        for i in (int(v) for v in cand):
            if float(batch.raw_bm25[i]) <= 0.0 and float(batch.raw_ppr[i]) <= 0.0 \
                    and not ((batch.sources[i] == "kv" if i < n_src else False) or (i < n_meta and bool(batch.metadata_list[i].get("exact_kv_hit")))):
                continue
            rescue.append(i)
            if len(selected_idx) + len(rescue) >= limit:
                break
        if not rescue:
            return selected_idx, set()
        merged = sorted(selected_idx + rescue, key=lambda idx: float(eff_scores[idx]), reverse=True)[:limit]
        return merged, (set(rescue) & set(merged))

    def _topup_underfill_soa(
        self,
        sel_idx: list[int],
        scored: CandidateSoABatch,
        budget: int,
        tot: int,
        query: str = "",
        limit: int = 50,
        eff_scores: np.ndarray | None = None,
        junk_mask: np.ndarray | None = None,
    ) -> tuple[list[int], int]:
        """Top-up underfilled knapsack budget purely via SoA indices (zero dict materialization)."""
        eff_limit = max(1, int(limit))
        remaining = eff_limit - len(sel_idx)
        if remaining <= 0 or len(scored) == 0:
            return sel_idx[:eff_limit], tot
        n_subj, n_obj, n_keys = len(scored.subjects), len(scored.objects), len(scored.keys)
        taken = {str(scored.subjects[i] if i < n_subj else scored.keys[i]) for i in sel_idx if i < n_keys}
        stems_q = [s for s in _lemma_content_words(query) if s not in _TOOL_AND_FUNCTIONAL_META_STEMS] if query else []
        order = np.argsort(-scored.fused_scores, kind="mergesort")
        soa_cols = soa_arrow_columns(scored)
        junk = junk_mask if junk_mask is not None else junk_mask_soa(scored)
        rel_mask = self._relevant_mask_soa(soa_cols, scored.metadata_list, order, CANONICAL_CONSTANTS.quarter_weight, soa_cols["fused_scores"])
        accepted: list[int] = []
        for pos, idx in enumerate(order):
            i = int(idx)
            if float(soa_cols["fused_scores"][i]) < CANONICAL_CONSTANTS.quarter_weight:
                break
            if junk[i] or not rel_mask[pos] or i in sel_idx:
                continue
            subj = scored.subjects[i] if i < n_subj else scored.keys[i]
            if subj in taken:
                continue
            if stems_q:
                k_s = scored.keys[i] if i < n_keys else ""
                o_s = scored.objects[i] if i < n_obj else ""
                hay = f"{k_s} {subj} {o_s}".lower()
                if not any(st in hay for st in stems_q):
                    continue
            accepted.append(i)
            if len(accepted) >= remaining:
                break
        if not accepted:
            return sel_idx, tot
        ext_idx, tot_topup = pack_knapsack_01_soa(
            scored, list(sel_idx) + accepted, budget, query=query, eff_scores=eff_scores, junk_mask=junk,
        )
        if ext_idx and tot_topup > tot:
            return ext_idx[:eff_limit], tot_topup
        return sel_idx, tot

    @staticmethod
    def _max_cpof_severity(pool: Any) -> float:
        """Max CPoF severity: typed SoA column first, materialized boundary rows fallback.

        Single fused pass: one dict probe per row, ``metadata`` consulted only when the
        top-level column is absent — no per-row ``or {}`` allocations on the hot path.
        """
        if isinstance(pool, CandidateSoABatch):
            return float(np.max(pool.cpof_severities)) if len(pool.cpof_severities) else 0.0
        top = 0.0
        for r in pool:
            val = _row_cpof_severity(r)
            if val > top:
                top = val
        return top

    @staticmethod
    def _maybe_run_system2_precognition(
        query: str, selected: list, eff_engine: Any | None, voc_budget: VoCComputeBudget | None = None, query_vec: Any | None = None,
    ) -> Any | None:
        """V289/V339: Runs fast C++23 LatentMCTSPlanner under dynamic VoC allocation & early stopping."""
        if not selected or (voc_budget is not None and voc_budget.skip_mcts):
            return None
        max_sev = PrefetchEngine._max_cpof_severity(selected)
        # Config-dependent trigger scan runs ONLY on the budget-less branch that consumes it
        # (memoised, lowercased once per config identity) -- never on the VoC-budgeted hot path.
        if voc_budget is None and max_sev < CANONICAL_CONSTANTS.quarter_weight and not _mcts_query_is_causal(query):
            return None
        top_r = selected[0]
        top_ent = str(top_r.get("subject") or top_r.get("key") or "system_state")
        if voc_budget is not None:
            target_sims, target_depth = int(voc_budget.mcts_simulations), int(voc_budget.mcts_depth)
        else:
            target_sims = int(getattr(get_config(), "mcts_simulations", 128) or 128)
            target_depth = 3
        try:
            if eff_engine is not None and callable(getattr(eff_engine, "get_mcts_planner", None)):
                planner = eff_engine.get_mcts_planner()
            else:
                planner = getattr(eff_engine, "_mcts_planner", None) if eff_engine is not None else None
                if planner is None:
                    planner = LatentMCTSPlanner.create_unified(
                        latent_buffer=getattr(eff_engine, "latent", None) if eff_engine else None,
                        causal_engine=getattr(eff_engine, "causal_engine", None) if eff_engine else None,
                        vector_store=getattr(eff_engine, "vector_store", None) if eff_engine else None,
                        procedural_store=getattr(eff_engine, "procedural_store", None) if eff_engine else None,
                        kv_store=getattr(eff_engine, "kv", None) if eff_engine else None, engine=eff_engine,
                    )
                    if eff_engine is not None:
                        eff_engine._mcts_planner = planner
            act_key = query[:120]
            lat_buf = getattr(eff_engine, "latent", None) if eff_engine is not None else None
            lat_d = getattr(lat_buf, "__dict__", None) if lat_buf is not None else None
            act_cache = lat_d.get("_action_vec_cache") if lat_d is not None else None
            preselected_keys: list[str] = []
            for rec in selected[:6]:
                rk = str(rec.get("subject") or rec.get("key") or "").strip()
                if not rk:
                    continue
                preselected_keys.append(rk)
                if act_cache is None or rk in act_cache:
                    continue
                rvec = rec.get("vector")
                if rvec is not None and isinstance(rvec, (list, tuple, np.ndarray)) and len(rvec) >= 4:
                    a_dim = int(getattr(lat_buf, "action_dim", 16) or 16)
                    u_r, _ = spherical_normalize(planner.stiefel_projector.project(np.asarray(rvec, dtype=np.float64).ravel(), target_dim=a_dim))
                    act_cache[rk] = u_r.astype(np.float64)
            if query_vec is not None and act_cache is not None and act_key not in act_cache:
                a_dim = int(getattr(lat_buf, "action_dim", 16) or 16)
                u_a, _ = spherical_normalize(planner.stiefel_projector.project(np.asarray(query_vec, dtype=np.float64).ravel(), target_dim=a_dim))
                act_cache[act_key] = u_a.astype(np.float64)
            span_t0 = time.perf_counter()
            plan_res = planner.plan(
                entity=top_ent, action=act_key, depth=target_depth, n_sims=target_sims, direct_hazard=max_sev,
                engine=eff_engine, early_stop=bool(voc_budget is None and target_sims <= 64), fast_prefetch=True, preselected_candidates=preselected_keys,
            )
            # Honest dual timing: the planner's own kernel metric is never rewritten into
            # `latency_us` (and vice versa) — dict-plan results get the wrapper's real
            # full-call span alongside whatever kernel_us the planner measured itself;
            # MCTSPlanResult objects carry their own latency and are left untouched.
            span_mcts_ms = round((time.perf_counter() - span_t0) * 1000.0, 3)
            plan_get = getattr(plan_res, "get", None)
            if isinstance(plan_res, dict) and callable(plan_get):  # Boundary parse: planner.plan() returns a dict plan or an MCTSPlanResult
                plan_res.setdefault("kernel_us", 0.0)
                plan_res["span_mcts_ms"] = span_mcts_ms
            mcts_pulse = getattr(planner, "last_pulse_metrics", None)
            if mcts_pulse:
                get_telemetry_sink().log_cognitive_pulse("causal.latent_mcts", dict(mcts_pulse))
                mcts_pulse.clear()
            return plan_res
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            log_event("cognitive.retrieval.prefetch", "DEBUG", "LatentMCTSPlanner fallback skipped: %s", exc)
            return None

    @staticmethod
    def _should_skip_compact_sys2(
        *, selected: list, has_direct_conflict: bool, is_causal_voc: bool, cpof_cnt: int, max_sev_voc: float,
        u_contra_nats: float, u_epist_nats: float, top1_score: float, regime_label: str,
    ) -> bool:
        return bool(
            selected and not has_direct_conflict and not is_causal_voc and cpof_cnt == 0
            and max_sev_voc < CANONICAL_CONSTANTS.quarter_weight and u_contra_nats <= 0.0 and u_epist_nats < 1.00
            and top1_score >= 0.45 and regime_label != "DEEP_COUNTERFACTUAL"
        )

    @staticmethod
    def _emit_accepted(
        query: str, selected: list, scored: CandidateSoABatch | list, gate: Any, mode_diag: str,
        q_stems_diag: list, ch_counts: dict[str, int], budget: int, tot: int, tokens_pruned: int = 0,
        knapsack_efficiency: float = 0.0, tracker: Any | None = None, system2_plan: Any | None = None,
        ppr_stats: dict[str, Any] | None = None, suppressed_conflict_keys: list[str] | None = None,
        pre_coh_score: float | None = None, pre_coh_notes: list[str] | None = None, onnx_q_cache_hit: bool = False,
        unc_decomp: UncertaintyDecomposition | None = None, voc_budget: VoCComputeBudget | None = None,
        engine: Any | None = None, epistemic_regime: str = "CRYSTALLIZED",
    ) -> RecallReceipt:
        """Render context block + log accept + frozen RecallReceipt."""
        fmt_ctx = tracker.span("context_format") if tracker is not None and hasattr(tracker, "span") else contextlib.nullcontext()
        eff_decision = unc_decomp.decision_state if unc_decomp is not None else "ADMIT"
        if unc_decomp is not None:
            if float(unc_decomp.u_contra_nats) > 0.05:
                eff_decision = "CONFLICT_ESCALATE"
            elif float(unc_decomp.u_epist_nats) > 1.25 and eff_decision == "ADMIT":
                eff_decision = "ABSTAIN_UNKNOWN"
        with fmt_ctx:
            max_chars = max(4000, budget * 4)
            detail_mode = budget > 0 and (float(tot) / float(budget)) < 0.60
            context_block = render_context_block(
                records=selected, max_object_chars=1200, max_total_chars=max_chars, detail=detail_mode,
                system2_plan=system2_plan, epistemic_decision=eff_decision, pre_coherence_notes=pre_coh_notes,
            )
            matched = 0
            if q_stems_diag and selected:
                text_all = " ".join(str(r.get("subject", "")) + " " + str(r.get("object", "")) for r in selected).lower()
                matched = max(sum(1 for stem in q_stems_diag if stem.lower() in text_all), max((int(r.get("_matched_stems", 0)) for r in selected), default=0))
                lemma_cov = round(min(1.0, matched / max(1, len(q_stems_diag))), 4)
            else:
                lemma_cov = 1.0
            pool_diag = dict((selected[0].get("metadata") or {}).get("pool_diagnostics", {}) if selected else {})
            pool_diag["query_lemma_coverage"] = lemma_cov
            pool_diag["lemma_cov_threshold"] = CANONICAL_CONSTANTS.lemma_coverage_floor
            pool_diag["lemma_cov_margin"] = round(lemma_cov - CANONICAL_CONSTANTS.lemma_coverage_floor, 4)
            if pre_coh_score is not None:
                coherence_score, coherence_notes = float(pre_coh_score), list(pre_coh_notes or [])
            else:
                coherence_score, coherence_notes = EpistemicCoherenceWitness.inspect(selected)
            pool_diag["coherence_score"] = coherence_score
            if coherence_notes:
                pool_diag["coherence_notes"] = coherence_notes
            if suppressed_conflict_keys:
                pool_diag["suppressed_conflict_keys"] = list(suppressed_conflict_keys)
            pool_diag["conflict_count"] = len(suppressed_conflict_keys or [])
            if system2_plan is not None:
                pool_diag["mcts_latency_us"] = round(float(getattr(system2_plan, "mcts_latency_us", 0.0) or 0.0), 3)
                pool_diag["mcts_simulations"] = int(getattr(system2_plan, "tree_simulations", 0) or 0)
                pool_diag["mcts_max_depth"] = int(getattr(system2_plan, "tree_max_depth", 0) or 0)
                pool_diag["expected_free_energy_G"] = round(float(getattr(system2_plan, "expected_free_energy_G", 0.0) or 0.0), 6)
                pool_diag["hazard_cost"] = round(float(getattr(system2_plan, "hazard_cost", 0.0) or 0.0), 6)
            else:
                pool_diag.update({"mcts_simulations": 0, "mcts_max_depth": 0, "hazard_cost": 0.0})
            if voc_budget is not None:
                pool_diag["voc_regime"] = voc_budget.regime_label
                pool_diag["voc_expected_value_nats"] = voc_budget.expected_voc_nats
            pool_diag["cpof_severity_prob"] = round(PrefetchEngine._max_cpof_severity(selected), 6)
            if unc_decomp is not None:
                pool_diag.update(_unc_diag_dict(unc_decomp, eff_decision))
            if ppr_stats:
                pool_diag["ppr_degraded"] = bool(ppr_stats.get("degraded", False))
                if ppr_stats.get("degrade_reason"):
                    pool_diag["ppr_degrade_reason"] = str(ppr_stats["degrade_reason"])
            has_cc = any(r.get("channel_contributions") for r in selected)
            first_contrib = (
                {
                    k: round(sum(float((r.get("channel_contributions") or {}).get(k, 0.0)) for r in selected) / max(1, len(selected)), 4)
                    if k == "cpof_penalty" else round(max((float((r.get("channel_contributions") or {}).get(k, 0.0)) for r in selected), default=0.0), 4)
                    for k in ("dense", "bm25", "ppr", "jepa", "ttt", "cpof_penalty", "synergy")
                }
                if selected and has_cc else None
            )
        spans_bar = tracker.format_bar() if tracker is not None and hasattr(tracker, "format_bar") else None
        spans_ms = tracker.spans_ms if tracker is not None and hasattr(tracker, "spans_ms") else None
        lat_ms = float(tracker.total_elapsed_ms) if tracker is not None and hasattr(tracker, "total_elapsed_ms") else None
        safe_stems = [s for s in dict.fromkeys(q_stems_diag) if len(s) <= 32][:12] if q_stems_diag else None
        pool_diag["gate_prior_threshold"] = round(float(getattr(gate, "prior_threshold", 0.0) or 0.0), 6)
        pool_diag["gate_top_score"] = float(getattr(gate, "top_score", -1.0))
        qtype_val = "symbolic" if is_symbolic_or_identifier(query) else "prose"
        pool_diag["query_type"] = qtype_val
        winner_keys = [str(w.get("key") or w.get("subject") or "") for w in selected if w.get("key") or w.get("subject")]
        envelope = PrefetchTelemetryEnvelope(
            query_type=qtype_val, gate_threshold=float(gate.threshold), tokens_used=int(tot),
            token_budget=int(budget), tokens_pruned=int(tokens_pruned), knapsack_efficiency=float(knapsack_efficiency),
            winners_cnt=len(selected), query=query, mode=mode_diag, pool_counts=ch_counts,
            gate_reason=gate.reason, winners=selected, winner_keys=winner_keys, latency_ms=lat_ms,
            stems=safe_stems, spans=spans_bar, spans_ms=spans_ms, channel_contributions=first_contrib,
            pool_diagnostics=pool_diag, onnx_q_cache_hit=bool(onnx_q_cache_hit),
        )
        get_telemetry_sink().log_recall(envelope)
        reason_out = "conflict_escalate" if eff_decision == "CONFLICT_ESCALATE" else ("no_results" if (gate.reason == "accepted" and not selected) else gate.reason)
        stale_entities: list[str] = []
        for rec in selected:
            r_meta: dict[str, Any] = rec.get("metadata") or {}
            is_needs_reverify = record_epistemic_status(rec) is EpistemicStatus.NEEDS_REVERIFICATION
            claim_src = str(rec.get("claim_source") or r_meta.get("claim_source") or r_meta.get("source_type") or "").strip()
            if claim_src:
                rec["claim_source"] = claim_src
            if is_needs_reverify:
                stamp_epistemic_status(rec, EpistemicStatus.NEEDS_REVERIFICATION)
                rec["display_confidence"] = min(resolve_confidence(rec.get("confidence"), default=0.5), 0.65)
                stale_entities.append(str(rec.get("key") or rec.get("subject") or ""))
            else:
                prov_st = str(r_meta.get("provenance_status") or "")
                if prov_st in PROVENANCE_STATUSES:
                    rec["provenance_status"] = prov_st
                    rec["provenance_grade"] = resolve_provenance_grade(prov_st).value
        ctx_out = context_block
        if stale_entities and "[NEEDS_REVERIFICATION:" not in ctx_out:
            ctx_out = f"[NEEDS_REVERIFICATION: {', '.join(stale_entities[:4])}]\n{ctx_out}"
        inq_acc = None
        if eff_decision == "CONFLICT_ESCALATE" or stale_entities:
            inq_acc = build_epistemic_inquiry(
                query=query, decision_state=eff_decision, u_epist_nats=float(pool_diag.get("u_epist_nats", 0.0) or 0.0),
                u_contra_nats=float(pool_diag.get("u_contra_nats", 0.0) or 0.0), entities=winner_keys[:4], stale_entities=stale_entities,
            )
            if inq_acc is not None:
                PrefetchEngine._open_frontier_inquiry(inq_acc, engine=engine)
        max_cand_val = float(np.max(scored.fused_scores)) if isinstance(scored, CandidateSoABatch) and len(scored.fused_scores) else (float(selected[0].get("score", 0.0)) if selected else 0.0)
        cand_arrow = candidate_soa_to_arrow(scored) if isinstance(scored, CandidateSoABatch) else None
        details: dict[str, Any] = {"fields": {"onnx_q_cache_hit": bool(onnx_q_cache_hit)}}
        if spans_bar is not None:
            details["spans_bar"] = spans_bar
        receipt = RecallReceipt(
            status="ok",
            query=query,
            records=tuple(selected),
            context_block=ctx_out,
            count=len(selected),
            skipped=False,
            reason=str(reason_out),
            decision_state=str(eff_decision),
            threshold=float(gate.threshold),
            threshold_selection_reason=str(gate.threshold_selection_reason or ""),
            max_score=max_cand_val,
            u_epist_nats=float(pool_diag.get("u_epist_nats", 0.0) or 0.0),
            u_contra_nats=float(pool_diag.get("u_contra_nats", 0.0) or 0.0),
            u_alea_nats=float(pool_diag.get("u_alea_nats", 0.0) or 0.0),
            coherence_score=float(coherence_score),
            conflict_count=int(pool_diag.get("conflict_count", 0) or 0),
            mcts_simulations=int(pool_diag.get("mcts_simulations", 0) or 0),
            latency_ms=float(lat_ms or 0.0),
            spans_ms=dict(spans_ms or {}),
            pool_diagnostics=pool_diag,
            epistemic_inquiry=inq_acc,
            candidate_table=cand_arrow,
            details=details,
        )
        as_eng = (getattr(engine, "active_sensing", None) if engine is not None else None) or get_active_sensing_engine()
        return maybe_inject_oed_probe(
            receipt, sensing=as_eng, engine=engine, u_epist_nats=receipt.u_epist_nats,
            regime=epistemic_regime, token_budget=budget,
        )

    def _s2e_confirm(self, res: RecallReceipt, engine: Any) -> RecallReceipt:
        """V330-C S2 (F-12a) + C2-T2: skipped/CONFLICT_ESCALATE NIE chłodzi — delivered-with-contradiction ≠ potwierdzenie."""
        if res.skipped or str(res.decision_state or "").upper() == "CONFLICT_ESCALATE":
            return res
        self._s2e_record_recall_success(res.records, engine)
        return res

    @staticmethod
    def _s2e_record_recall_success(records: Any, engine: Any) -> None:
        """V330-C S2 (F-12a): admitted recall = potwierdzenie odczytu — chłodzi temperaturę encji (record_success)."""
        as_eng = getattr(engine, "active_sensing", None)
        if not isinstance(as_eng, ActiveSensingEngine):
            as_eng = get_active_sensing_engine()
        if not isinstance(as_eng, ActiveSensingEngine) or not records:
            return
        for rec in list(records)[:8]:
            if rec is None:
                continue
            raw_key = str(rec.get("key") or "").strip()
            ent = str(rec.get("subject") or raw_key or "").strip()
            if not ent or raw_key.lower().startswith("sense:temp:") or ent.lower().startswith("sense:temp:"):
                continue
            try:
                as_eng.record_success(ent, str(rec.get("predicate") or ""), persist=False)
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                log_event("cognitive.retrieval", "DEBUG", "S2E recall-success hook failed: %s", exc)
                return

    def _check_dedup(
        self,
        query: str,
        session_id: Any,
        limit: int,
        budget: int,
        force: bool,
        eff_kv: Any | None = None,
        regime: str = "",
    ) -> RecallReceipt | None:
        """DIRECTIVE 3: Sprawdza Sliding Dedup Buffer z weryfikacją unieważnienia (tombstone check w czasie rzeczywistym)."""
        if force or not query:
            return None
        curr_hippo = is_hipporag_enabled()
        eff_r = str(regime or "").strip().upper()
        dedup_key = f"{query.strip()}||{session_id or ''}||{limit}||{budget}||{eff_r}"
        now_ts = time.monotonic()
        entry = self._dedup_cache.get(dedup_key)
        if entry is not None:
            cached_time, cached_hippo, cached_res = entry
            if cached_hippo != curr_hippo:
                return None
            age = now_ts - cached_time
            if age < self.dedup_ttl_seconds:
                if eff_kv is not None and cached_res.records:
                    probe_keys = []
                    for r in cached_res.records:
                        pk = r.get("key") or r.get("subject") if callable(getattr(r, "get", None)) else (getattr(r, "key", None) or getattr(r, "subject", None))
                        if pk:
                            probe_keys.append(str(pk))
                    if probe_keys and hasattr(eff_kv, "get_sync"):
                        for pk in probe_keys:
                            st = eff_kv.get_sync(pk)
                            if st is None or _kv_state_is_superseded(st):
                                self._dedup_cache.pop(dedup_key, None)
                                return None
                log_event('cognitive.retrieval', 'INFO', "[RETRIEVAL:DEDUP_HIT] query='%s' session_id='%s' age=%.3fs (served from sliding buffer)", query[:64], session_id or '', age)  # Non-vector slice: log preview
                return msgspec.structs.replace(cached_res, details={**cached_res.details, "dedup_hit": True})
        return None

    def _store_dedup(
        self,
        query: str,
        session_id: Any,
        limit: int,
        budget: int,
        force: bool,
        result: RecallReceipt,
        regime: str = "",
    ) -> RecallReceipt:
        """DIRECTIVE 3: Zapisuje RecallReceipt do Sliding Dedup Buffer z ograniczeniem rozmiaru."""
        if not force and query:
            eff_r = str(regime or "").strip().upper()
            dedup_key = f"{query.strip()}||{session_id or ''}||{limit}||{budget}||{eff_r}"
            now_ts = time.monotonic()
            self._dedup_cache[dedup_key] = (now_ts, is_hipporag_enabled(), result)
            if len(self._dedup_cache) > 200:
                cutoff = now_ts - 10.0
                self._dedup_cache = {k: v for k, v in self._dedup_cache.items() if v[0] >= cutoff}
        return result

    async def _execute_uncached(
        self, query: str, session_id: Any, limit: int, budget: int, force: bool,
        eff_engine: Any, eff_cal: Any, eff_orch: Any, en_cal: bool, params: dict[str, Any],
        hot_buffer: Any | None, graph_store: Any | None, tracker: Any | None = None,
    ) -> RecallReceipt:
        """Wykonuje pełny rurociąg pobierania, punktacji i bramkowania bez użycia dedup cache."""
        with read_path_guard():
            exec_reg = str(params.get("epistemic_regime") or (getattr(eff_engine, "current_epistemic_regime", "") if eff_engine else "")).strip().upper()
            skip = self._fast_policy_skip(query, force)
            if skip is not None:
                return self._store_dedup(query, session_id, limit, budget, force, skip, regime=exec_reg)
            if not force and is_continuation_query(query):
                has_session_hot = False
                if hot_buffer is not None and hasattr(hot_buffer, "get_active"):
                    try:
                        has_session_hot = any(
                            not str(h.key or "").lower().startswith(PERSISTENT_KEY_PREFIXES)
                            for h in (hot_buffer.get_active(session_id=session_id) or [])
                        )
                    except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                        log_event("cognitive.retrieval.prefetch", "DEBUG", "hot_buffer continuation probe skipped: %s", exc)
                if not has_session_hot:
                    skip_cont = self._make_skip(query, "continuation_prompt", "policy_gate_fast_exit", "FAST_POLICY", "(short_circuit)")
                    return self._store_dedup(query, session_id, limit, budget, force, skip_cont, regime=exec_reg)
            tracker = tracker or PhaseSpanTracker()
            vec_store = getattr(eff_engine, "vector_store", None)
            query_vector: Sequence[float] | None = None
            onnx_q_cache_hit, onnx_task = False, None
            onnx_can_encode = bool(vec_store is not None and hasattr(vec_store, "_encode_query"))
            if onnx_can_encode:
                enc_cache = getattr(vec_store, "_encode_cache", None)
                if enc_cache is not None and hasattr(enc_cache, "__contains__") and normalize_stored_text(query) in enc_cache:
                    onnx_q_cache_hit = True
                else:
                    onnx_task = asyncio.create_task(asyncio.to_thread(vec_store._encode_query, query))
            try:
                with tracker.span("federation_fts"):
                    eff_kv = getattr(eff_engine, "kv", None) or getattr(eff_orch, "kv", None)
                    q_clean = query.strip()
                    kv_res: dict[str, Any] | None = None
                    if eff_kv is not None and q_clean:
                        raw_q_words = [w.lower().strip(".,!?:;\"'()[]{}") for w in q_clean.split() if len(w.strip(".,!?:;\"'()[]{}")) >= 3]
                        q_words = [w for w in raw_q_words if w not in QUERY_META_STOPWORDS and w not in _PHATIC_WORDS] or raw_q_words
                        q_stems = list(dict.fromkeys(normalize_token(w) for w in q_words if len(w) >= 3 and normalize_token(w)))
                        kv_res = search_kv_candidates(eff_kv, query=q_clean, words=q_words, stems=q_stems, limit=min(max(limit * 3, 20), 40))
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError):
                if onnx_task is not None and not onnx_task.done():
                    onnx_task.cancel()
                raise
            with tracker.span("onnx_q"):
                if onnx_can_encode:
                    try:
                        query_vector = (await onnx_task) if onnx_task is not None else vec_store._encode_query(query)
                    except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                        log_event("cognitive.retrieval.prefetch", "DEBUG", "query vector encoding skipped: %s", exc)
                        query_vector = None
            with tracker.span("gather_candidates"):
                candidates = await gather_candidates(
                    query=query, session_id=session_id, limit=limit, engine=eff_engine, orchestrator=eff_orch,
                    hot_buffer=hot_buffer, graph_store=graph_store, calibration_engine=eff_cal,
                    enable_calibrated_thresholds=en_cal, fallback_on_ppr_error=False,
                    query_vector=query_vector, precomputed_kv=kv_res, force=force,
                )
            scored = self._score_pool(query, params, candidates, eff_cal, eff_engine=eff_engine, query_vector=query_vector, tracker=tracker)
            with tracker.span("gate_diag"):
                gate, mode_diag, q_stems_diag, ch_counts = self._gate_diagnostics(
                    query, candidates, scored, eff_cal, eff_engine=eff_engine, params=params, prefetch_engine=self,
                )
            latent_eng = getattr(eff_engine, "latent", None) if eff_engine is not None else None
            q_novelty = float(getattr(latent_eng, "last_query_novelty", 0.0) or 0.0) if latent_eng is not None else 0.0
            n_scored = len(scored)
            scores_arr = scored.fused_scores if (n_scored > 0 and len(scored.fused_scores) == n_scored) else np.empty(0, dtype=np.float64)
            max_cand_score = float(np.max(scores_arr)) if len(scores_arr) > 0 else 0.0
            cov_diag = _lemma_coverage_soa(query, scored) if n_scored > 0 else 0.0
            is_sym_q = is_symbolic_or_identifier(query)
            has_strong_g = bool(np.any(scored.raw_ppr >= 0.70)) if n_scored > 0 else False
            pre_unc = decompose_retrieval_uncertainty(
                scores_arr, max_score=max_cand_score, lemma_cov=cov_diag, jepa_query_novelty=q_novelty,
                conflict_count=0, conflict_strength=0.0, gate_threshold=float(gate.threshold), is_symbolic=is_sym_q, has_strong_graph=has_strong_g,
            )
            if eff_engine is not None and hasattr(eff_engine, "_last_uncertainty"):
                eff_engine._last_uncertainty = {"u_alea_nats": pre_unc.u_alea_nats, "u_epist_nats": pre_unc.u_epist_nats, "u_contra_nats": pre_unc.u_contra_nats}
            skip = self._gate_skip_log(query, gate, force, ch_counts, scored, mode_diag, q_stems_diag, tracker=tracker, engine=eff_engine)
            if skip is not None:
                skip = msgspec.structs.replace(
                    skip,
                    pool_diagnostics=_unc_diag_dict(pre_unc, "ABSTAIN_UNKNOWN"),
                    u_epist_nats=float(pre_unc.u_epist_nats),
                )
                eff_reg = str(params.get("epistemic_regime") or (getattr(eff_engine, "current_epistemic_regime", "CRYSTALLIZED") if eff_engine else "CRYSTALLIZED"))
                skip = maybe_inject_oed_probe(skip, sensing=(getattr(eff_engine, "active_sensing", None) or get_active_sensing_engine()), engine=eff_engine, u_epist_nats=pre_unc.u_epist_nats, regime=eff_reg, token_budget=budget)
                return self._store_dedup(query, session_id, limit, budget, force, skip, regime=eff_reg)
            with tracker.span("assemble_select"):
                sel_idx, eff_scores, junk, cal_map, rescue_set, cont_skip = self._assemble_selection(query, scored, gate, force, limit, eff_cal)
                if cont_skip is not None:
                    return self._store_dedup(
                        query, session_id, limit, budget, force,
                        msgspec.structs.replace(cont_skip, decision_state="ABSTAIN_UNKNOWN"), regime=exec_reg,
                    )
            is_causal_voc = _mcts_query_is_causal(query)
            max_sev_pre = float(np.max(scored.cpof_severities[sel_idx])) if sel_idx and len(scored.cpof_severities) else 0.0
            has_meta_conflict = any(bool(scored.metadata_list[i].get("active_conflict")) for i in sel_idx if i < len(scored.metadata_list))
            prelim_voc = allocate_compute_voc(
                max_cpof_severity=max_sev_pre, is_causal_or_mod=is_causal_voc,
                decision_state=("CONFLICT_ESCALATE" if has_meta_conflict else pre_unc.decision_state),
                u_epist_nats=pre_unc.u_epist_nats, u_contra_nats=pre_unc.u_contra_nats, u_alea_nats=pre_unc.u_alea_nats,
                base_token_budget=budget, configured_mcts_sims=int(getattr(get_config(), "mcts_simulations", 128) or 128),
            )
            explicit_cap = any(params.get(k) is not None for k in ("token_budget", "budget", "max_tokens")) and budget < 1500
            def _resolve_pack_budget(vb: VoCComputeBudget) -> int:
                if explicit_cap:
                    return budget
                if vb.regime_label == "ROUTINE_FAST" and budget > 640:
                    return max(640, min(budget, vb.token_budget))
                if vb.regime_label == "DEEP_COUNTERFACTUAL":
                    return vb.token_budget
                return budget
            prelim_budget = _resolve_pack_budget(prelim_voc)
            with tracker.span("knapsack_render"):
                winners_tokens_total = sum(max(1, int(scored.token_counts[i])) for i in sel_idx if i < len(scored.token_counts))
                pool_tokens_total = int(scored.token_counts.sum()) if len(scored.token_counts) else winners_tokens_total
                if winners_tokens_total <= prelim_budget:
                    tot = winners_tokens_total
                else:
                    sel_idx, tot = pack_knapsack_01_soa(scored, sel_idx, prelim_budget, query=query, eff_scores=eff_scores, junk_mask=junk)
                if sel_idx and tot < prelim_budget and len(scored) > len(sel_idx):
                    sel_idx, tot = self._topup_underfill_soa(sel_idx, scored, prelim_budget, tot, query=query, limit=limit, eff_scores=eff_scores, junk_mask=junk)
                selected = self._materialize_selected(scored, sel_idx, eff_scores, junk, cal_map, rescue_set)
            suppressed_conflict_keys, pre_coh_notes, pre_coh_score = [], [], None
            witness_pool: list[dict[str, Any]] = []
            for rec in selected:
                witness_pool.append(rec)
                rmeta: dict[str, Any] = rec.get("metadata") or {}
                ac: dict[str, Any] | None = rmeta.get("active_conflict")
                if ac is not None:
                    comp_val = str(ac.get("competing_value") or "").strip()
                    cur_val = str(rec.get("value") or rec.get("object") or "").strip()
                    if comp_val and comp_val != cur_val:
                        comp_key = str(ac.get("conflicting_key") or rec.get("key") or rec.get("subject") or "")
                        comp_meta = {**rmeta, "conflict_origin": "active_conflict_witness"}
                        stamp_epistemic_status(comp_meta, EpistemicStatus.SUSPENDED)
                        comp_meta.pop("active_conflict", None)
                        witness_pool.append({
                            "key": comp_key, "subject": comp_key, "value": comp_val, "object": comp_val,
                            "confidence": resolve_confidence(ac.get("competing_confidence"), default=0.5),
                            "score": resolve_score(rec.get("score"), default=0.5),
                            "dense_score": float(rec.get("dense_score") or rec.get("vector_score") or 0.0),
                            "sparse_score": float(rec.get("sparse_score") or 0.0),
                            "source_type": rec.get("source_type") or rmeta.get("source_type") or "user_fact",
                            "metadata": comp_meta,
                        })
            pre_conflict_pool = list(witness_pool)
            if witness_pool:
                eff_arbiter = getattr(getattr(eff_engine, "write_path", None), "conflict_arbiter", None) if eff_engine else None
                if eff_arbiter is None and eff_engine is not None and getattr(eff_engine, "precision_tensor", None) is not None:
                    eff_arbiter = ConflictArbiter(precision_tensor=eff_engine.precision_tensor)
                selected, pre_coh_score, pre_coh_notes, suppressed_conflict_keys = EpistemicCoherenceWitness.admit_coherent_winners(witness_pool, arbiter=eff_arbiter)
            has_direct_conflict = bool(suppressed_conflict_keys)
            if has_direct_conflict:
                selected = pre_conflict_pool[: max(limit, 2)]
                pre_coh_notes.append("CONFLICT_ESCALATE: competing beliefs surfaced without silent winner selection")
            unc_decomp = decompose_retrieval_uncertainty(
                scores_arr, max_score=max_cand_score, lemma_cov=cov_diag, jepa_query_novelty=q_novelty,
                conflict_count=len(suppressed_conflict_keys),
                conflict_strength=max((resolve_score(r.get("score"), default=0.5) for r in pre_conflict_pool), default=0.5),
                gate_threshold=float(gate.threshold), is_symbolic=is_sym_q, has_strong_graph=has_strong_g,
            )
            if eff_engine is not None and hasattr(eff_engine, "_last_uncertainty"):
                eff_engine._last_uncertainty = {"u_alea_nats": unc_decomp.u_alea_nats, "u_epist_nats": unc_decomp.u_epist_nats, "u_contra_nats": unc_decomp.u_contra_nats}
            if not force and unc_decomp.decision_state == "ABSTAIN_UNKNOWN":
                spans_bar_abs = tracker.format_bar() if hasattr(tracker, "format_bar") else None
                spans_ms_abs = getattr(tracker, "spans_ms", None)
                lat_ms_abs = float(getattr(tracker, "total_elapsed_ms", 0.0) or 0.0)
                get_telemetry_sink().log_recall_skip(
                    query=query, mode=mode_diag, pool_counts=ch_counts, gate_reason=unc_decomp.abstain_reason,
                    threshold=gate.threshold, max_score=max_cand_score, latency_ms=lat_ms_abs,
                    stems=q_stems_diag[:12] if q_stems_diag else None, spans=spans_bar_abs, spans_ms=spans_ms_abs,
                    query_type="symbolic" if is_sym_q else "prose", strict=True,
                )
                inq_abs = build_epistemic_inquiry(
                    query=query, decision_state="ABSTAIN_UNKNOWN", u_epist_nats=unc_decomp.u_epist_nats,
                    u_contra_nats=unc_decomp.u_contra_nats, entities=[str(k) for k in list(scored.keys)[:4]],
                )
                if inq_abs is not None:
                    self._open_frontier_inquiry(inq_abs, engine=eff_engine)
                eff_reg = str(params.get("epistemic_regime") or (getattr(eff_engine, "current_epistemic_regime", "CRYSTALLIZED") if eff_engine else "CRYSTALLIZED"))
                abs_details: dict[str, Any] = {"spans_bar": spans_bar_abs} if spans_bar_abs is not None else {}
                abstain_res = RecallReceipt(
                    status="ok", query=query, skipped=True, reason="abstain_unknown", decision_state="ABSTAIN_UNKNOWN",
                    threshold=float(gate.threshold), threshold_selection_reason=str(unc_decomp.abstain_reason),
                    max_score=float(max_cand_score), u_epist_nats=float(unc_decomp.u_epist_nats),
                    u_contra_nats=float(unc_decomp.u_contra_nats), u_alea_nats=float(unc_decomp.u_alea_nats),
                    latency_ms=float(lat_ms_abs),
                    spans_ms=dict(spans_ms_abs or {}),
                    pool_diagnostics=_unc_diag_dict(unc_decomp, "ABSTAIN_UNKNOWN"),
                    epistemic_inquiry=inq_abs, candidate_table=candidate_soa_to_arrow(scored), details=abs_details,
                )
                abstain_res = maybe_inject_oed_probe(abstain_res, sensing=(getattr(eff_engine, "active_sensing", None) or get_active_sensing_engine()), engine=eff_engine, u_epist_nats=unc_decomp.u_epist_nats, regime=eff_reg, token_budget=budget)
                return self._store_dedup(query, session_id, limit, budget, force, abstain_res, regime=eff_reg)
            max_sev_voc = self._max_cpof_severity(selected)
            voc_budget = allocate_compute_voc(
                max_cpof_severity=max_sev_voc, is_causal_or_mod=is_causal_voc, decision_state=unc_decomp.decision_state,
                u_epist_nats=unc_decomp.u_epist_nats, u_contra_nats=unc_decomp.u_contra_nats, u_alea_nats=unc_decomp.u_alea_nats,
                base_token_budget=budget, configured_mcts_sims=int(getattr(get_config(), "mcts_simulations", 128) or 128),
            )
            eff_pack_budget = _resolve_pack_budget(voc_budget)
            if selected:
                tot = sum(estimate_tokens(r) for r in selected)
                if eff_pack_budget < tot and not has_direct_conflict:
                    selected = pack_knapsack_01(selected, budget=eff_pack_budget, query=query)
                selected = apply_junk_rank_penalty(selected)
                if not has_direct_conflict and len(selected) > limit:
                    selected = selected[:limit]
                tot = sum(estimate_tokens(r) for r in selected)
            else:
                tot = 0
            tokens_pruned = max(0, pool_tokens_total - tot)
            eff_budget = min(eff_pack_budget, max(128, pool_tokens_total))
            knapsack_efficiency = min(1.0, round(float(tot / max(1, eff_budget)), 4)) if eff_budget > 0 else 0.0
            eff_gs = graph_store or (getattr(eff_engine, "graph", None) if eff_engine else None)
            with tracker.span("graph_enrich"):
                enrich_winners_with_causal_links(selected, eff_gs)
            if selected and eff_kv is not None and callable(getattr(eff_kv, "touch_access_batch_sync", None)):
                winner_keys = [str(r.get("key") or r.get("subject")) for r in selected if r.get("key") or r.get("subject")]
                with tracker.span("touch_access"):
                    if winner_keys:
                        try:
                            fut = asyncio.get_running_loop().run_in_executor(None, eff_kv.touch_access_batch_sync, winner_keys)
                            fut.add_done_callback(lambda f: log_event("cognitive.retrieval.prefetch", "DEBUG", "touch_access bg note: %s", f.exception()) if not f.cancelled() and f.exception() is not None else None)
                        except RuntimeError as loop_exc:
                            log_event("cognitive.retrieval.prefetch", "DEBUG", "touch_access enqueue skipped: %s", loop_exc)
            cpof_cnt = sum(1 for r in selected if _row_cpof_severity(r) >= CANONICAL_CONSTANTS.quarter_weight)
            top1_score = float(selected[0].get("score", 0.0)) if selected else 0.0
            skip_compact_sys2 = self._should_skip_compact_sys2(
                selected=selected, has_direct_conflict=has_direct_conflict, is_causal_voc=is_causal_voc, cpof_cnt=cpof_cnt,
                max_sev_voc=max_sev_voc, u_contra_nats=float(unc_decomp.u_contra_nats), u_epist_nats=float(unc_decomp.u_epist_nats),
                top1_score=top1_score, regime_label=str(voc_budget.regime_label or ""),
            )
            if skip_compact_sys2:
                sys2_plan = None
            else:
                with tracker.span("mcts_plan"):
                    sys2_plan = self._maybe_run_system2_precognition(query, selected, eff_engine, voc_budget=voc_budget, query_vec=query_vector)
            res = self._emit_accepted(
                query, selected, scored, gate, mode_diag, q_stems_diag, ch_counts, eff_pack_budget, tot,
                tokens_pruned=tokens_pruned, knapsack_efficiency=knapsack_efficiency, tracker=tracker, system2_plan=sys2_plan,
                ppr_stats=getattr(eff_gs, "_last_ppr_stats", None), suppressed_conflict_keys=suppressed_conflict_keys,
                pre_coh_score=pre_coh_score, pre_coh_notes=pre_coh_notes, onnx_q_cache_hit=onnx_q_cache_hit,
                unc_decomp=unc_decomp, voc_budget=voc_budget, engine=eff_engine,
                epistemic_regime=str(params.get("epistemic_regime") or (getattr(eff_engine, "current_epistemic_regime", "CRYSTALLIZED") if eff_engine else "CRYSTALLIZED")),
            )
            return self._store_dedup(query, session_id, limit, budget, force, self._s2e_confirm(res, eff_engine), regime=exec_reg)
    async def execute(
        self, params: Mapping[str, str | float | int | bool | list[str] | None], engine: Any | None = None, orchestrator: Any | None = None,
        hot_buffer: Any | None = None, graph_store: Any | None = None,
        calibration_engine: Any | None = None, check_sync_callback: Any | None = None,
    ) -> RecallReceipt:
        """Główna metoda prefetchu wywoływana przez UDS i in-process z pojedynczym coalescingiem in-flight."""
        tracker = PhaseSpanTracker()
        with tracker.span("resolve_ctx"):
            query, session_id, limit, budget, force, eff_engine, eff_cal, eff_orch, en_cal = self._resolve_context(
                params, engine, calibration_engine, orchestrator,
            )
        # V362-T2: sygnal aktywnosci odczytu dla quiescence-gate sleep-watchera (pierwszy await w try).
        mark_read_activity()
        sid_token = set_current_session_id(str(session_id)) if session_id else None
        try:
            with tracker.span("query_core"):
                core_q, _ = extract_semantic_query_core(query)
                query = core_q.strip() or query.strip()
            with tracker.span("sync_dedup"):
                params = dict(params or {})
                params["query"] = query
                eff_reg = str(params.get("epistemic_regime") or (getattr(eff_engine, "current_epistemic_regime", "") if eff_engine else "")).strip().upper()
                self._check_sync(check_sync_callback)
                eff_kv = getattr(eff_engine, "kv", None)
                if eff_kv is None and eff_orch is not None:
                    orch_eng = getattr(eff_orch, "engine", None)
                    eff_kv = getattr(eff_orch, "kv", None) or (orch_eng and getattr(orch_eng, "kv", None))
                # V273 T3 (F-116): fala zapisu -> dedup cache dirty; bypass => inkrementalny
                # recompute (delta_queue+cap_ppr), pełny PPR raz na falę, potem tani dedup.
                write_wave_dirty = bool(pending_delta_keys())
                dedup_hit = None if write_wave_dirty else self._check_dedup(query, session_id, limit, budget, force, eff_kv=eff_kv, regime=eff_reg)
            if dedup_hit is not None:
                return dedup_hit
            if write_wave_dirty and not force and query:
                log_event('cognitive.retrieval', 'INFO', "[RETRIEVAL:DEDUP_DIRTY] write-wave pending — dedup bypass, incremental delta refresh")
            # In-flight request coalescing (Single-Flight pattern)
            async def call_uncached() -> RecallReceipt:
                return await self._execute_uncached(
                    query=query, session_id=session_id, limit=limit, budget=budget, force=force,
                    eff_engine=eff_engine, eff_cal=eff_cal, eff_orch=eff_orch, en_cal=en_cal,
                    params=params, hot_buffer=hot_buffer, graph_store=graph_store, tracker=tracker,
                )
            dedup_key = f"{query.strip()}||{session_id or ''}||{limit}||{budget}||{eff_reg}" if (not force and query) else None
            if dedup_key is not None:
                in_flight = self._in_flight
                if dedup_key in in_flight:
                    try:
                        res = await asyncio.shield(in_flight[dedup_key])
                        hit_res = msgspec.structs.replace(res, details={**res.details, "dedup_hit": True})
                        log_event('cognitive.retrieval', 'INFO', "[RETRIEVAL:IN_FLIGHT_COALESCE] query='%s' session_id='%s' (joined in-flight execution)", query[:64], session_id or '')  # Non-vector slice: log preview
                        return hit_res
                    except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                        log_event("cognitive.retrieval", "DEBUG", "In-flight coalesce fallback for '%s': %s", query[:64], exc)  # Non-vector slice: log preview
                loop = asyncio.get_running_loop()
                fut: asyncio.Future[RecallReceipt] = loop.create_future()
                in_flight[dedup_key] = fut
                try:
                    res = await call_uncached()
                    if not fut.done():
                        fut.set_result(res)
                    return res
                except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                    if not fut.done():
                        fut.set_exception(exc)
                    raise
                finally:
                    in_flight.pop(dedup_key, None)
            return await call_uncached()
        finally:
            mark_read_complete()
            if sid_token is not None:
                reset_current_session_id(sid_token)
    async def prefetch(
        self, query: str, limit: int = 50, token_budget: int = 1500, force: bool = True, **kwargs: Any,
    ) -> list[dict[str, str | float | int | bool | list[str] | dict[str, str | float | int | bool | list[str] | None] | None]]:
        """Convenience method returning list of retrieved hit records."""
        params: dict[str, Any] = {"query": query, "limit": limit, "token_budget": token_budget, "force": force}
        params.update(kwargs)
        res = await self.execute(params)
        return list(res.records)

