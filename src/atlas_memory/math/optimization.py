"""Ring 1 (math): BM25/DBSF Retrieval Fusion, Knapsack Packing, Salience Decay & Fiber Clustering."""
from __future__ import annotations

import math
import re
import time
import zlib
from collections import Counter
from collections.abc import Mapping, Sequence
from functools import lru_cache
from typing import Any, TypedDict

import numpy as np
import rustworkx as rx
import xxhash

from atlas_memory.math import tier0
from atlas_memory.math.cpp23.bridge import cpp23_soa_tensor_fuse, cpp23_stiefel_project_batch
from atlas_memory.math.inference import BayesianPrecisionTensor, calibrate_gibbs_distribution
from atlas_memory.math.manifolds import get_stiefel_projector
from atlas_memory.spec.bus import is_record_active
from atlas_memory.spec.constants import (
    CANONICAL_CONSTANTS,
    PERSISTENT_KEY_PREFIXES,
    PLATT_BETA,
    PLATT_HINGE,
    PLATT_MU,
    PLATT_ZERO_FLOOR,
    RESONANCE_FLOOR,
    SALIENCE_DECAY_PER_DAY,
    SECONDS_PER_DAY,
    TAU_DENSE,
    TAU_GRAPH,
    TAU_LEX,
)
from atlas_memory.spec.events import DiagnosticNote
from atlas_memory.spec.models import MISSING_CONFIDENCE_DEFAULT, CandidateSoABatch, MemoryRecord, resolve_confidence, resolve_score
from atlas_memory.spec.paths import get_config
from atlas_memory.spec.text import (
    QUERY_META_STOPSTEMS,
    QUERY_META_STOPWORDS,
    EpistemicCoordinate,
    LanguageAssetManager,
    entity_root,
    is_non_salient_key_token,
    is_pathological_token,
    normalize_family,
    normalize_token,
)
from atlas_memory.spec.text import (
    bilingual_stem as _bilingual_stem,
)

"""Columnar BM25 Lexical Scoring, Platt Dense Normalization, Authority & Junk Rank Helpers."""





DBSF_DENSE_MU: float = PLATT_MU
DBSF_DENSE_BETA: float = PLATT_BETA

BM25_K1: float = 1.2
BM25_B: float = 0.0
LEX_EXACT_PHRASE_BONUS: float = 1.0


def _sigmoid_vec(z: np.ndarray) -> np.ndarray:
    """Vectorized sigmoid clipped to +/-40 for numerical stability."""
    z = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))




def platt_normalize_vec(
    vs: np.ndarray,
    mu: float = DBSF_DENSE_MU,
    beta: float = DBSF_DENSE_BETA,
) -> np.ndarray:
    """Vectorized Platt scaling with isotropic dead-zone <= 0.06 and Hermite ramp."""
    v = np.asarray(vs, dtype=np.float32)
    s_boundary = float(1.0 / (1.0 + np.exp(-np.clip(beta * (PLATT_HINGE - mu), -40.0, 40.0))))
    t = np.clip((v - PLATT_ZERO_FLOOR) / (PLATT_HINGE - PLATT_ZERO_FLOOR), 0.0, 1.0)
    ramp = (3.0 * t * t - 2.0 * t * t * t) * s_boundary
    platt = _sigmoid_vec(beta * (v - mu))
    out = np.where(v <= PLATT_ZERO_FLOOR, 0.0, np.where(v < PLATT_HINGE, ramp, platt))
    return out.astype(np.float32)


@lru_cache(maxsize=16384)
def _query_stems_cached(query: str, stopword_count: int) -> tuple[str, ...]:
    pl_filtered_words = LanguageAssetManager.get_instance().get_stopwords("pl")
    all_stop_stems = frozenset(pl_filtered_words) | frozenset(QUERY_META_STOPSTEMS)
    raw_words = [
        w.lower()
        for w in re.findall(r"[^\W_]+", query)
        if 3 <= len(w) <= 64 and not is_pathological_token(w)
    ]
    q_words = [
        w
        for w in raw_words
        if w not in pl_filtered_words
        and w not in QUERY_META_STOPWORDS
        and not (normalize_family(w) & all_stop_stems)
    ]
    return tuple(normalize_token(w) or w for w in (q_words or raw_words))


def query_stems(query: str) -> list[str]:
    """Stems for query terms after filtering stopwords, interrogatives, and pathological tokens."""
    sw_count = len(LanguageAssetManager.get_instance().get_stopwords("pl"))
    return list(_query_stems_cached(str(query or ""), sw_count))


_query_stems = query_stems


def _record_field(record: Any, name: str, default: Any = None) -> Any:
    """Jedna kanoniczna projekcja pola domeny (wiersz KV `dict` | struct `MemoryRecord`).

    Zastępuje rozlane pary `record.get(k, ...) if isinstance(record, dict) else getattr(...)`
    jednym choke-pointem; semantyka identyczna (dict -> `.get`, obiekt -> statyczne
    `getattr` z dosłowną nazwą i defaultem). Brak kaskad atrybutów.
    """
    if hasattr(record, "get"):
        return record.get(name, default)
    return getattr(record, name, default)


def _extract_cand_so(c: Any) -> tuple[str, str]:
    s = str(_record_field(c, "subject", "")).lower()[:256]
    o = str(_record_field(c, "object", "")).lower()
    val = _record_field(c, "value", None)
    if hasattr(val, "get"):
        vs = val.get("subject")
        vo = val.get("object")
        if isinstance(vs, str) and vs and not s.startswith("sop:procedure:"):
            s = vs.lower()[:256]
        if isinstance(vo, str) and vo:
            o = vo.lower()
    if '"steps":' in o or "'steps':" in o or s.startswith("sop:procedure:"):
        o = o.split('"steps":', 1)[0].split("'steps':", 1)[0][:300]
    else:
        o = o[:1500]
    return s, o


@lru_cache(maxsize=16384)
def _tokenize_single_candidate(s: str, o: str) -> tuple[str, ...]:
    cand_text = f"{s} {o}".replace("_", " ").replace(":", " ").replace("-", " ")
    return tuple(normalize_token(w) or w for w in re.findall(r"[^\W_]+", cand_text) if len(w) >= 3)


class Bm25LexicalStrategy:
    """Okapi BM25 Lexical Scorer with single-pass DF calculation and phrase boost."""

    def __init__(self, k1: float = BM25_K1, b: float = BM25_B) -> None:
        self.k1 = k1
        self.b = b

    @staticmethod
    def tokenize_candidates(candidates: list[Any]) -> list[list[str]]:
        doc_tokens: list[list[str]] = []
        for c in candidates:
            s, o = _extract_cand_so(c)
            doc_tokens.append(list(_tokenize_single_candidate(s, o)))
        return doc_tokens

    @staticmethod
    def calculate_scores(
        q_stems: list[str],
        doc_tokens: list[list[str]],
        k1: float = BM25_K1,
        b: float = BM25_B,
        total_corpus_size: int | None = None,
    ) -> list[float]:
        if not doc_tokens:
            return []
        unique_stems = list(dict.fromkeys(q_stems))
        if not unique_stems:
            return [0.0] * len(doc_tokens)
        doc_counters = [Counter(terms) for terms in doc_tokens]
        df: dict[str, int] = {qt: 0 for qt in unique_stems}
        wanted = set(unique_stems)
        for counts in doc_counters:
            for qt in wanted & counts.keys():
                df[qt] += 1
        n_docs = total_corpus_size if total_corpus_size is not None else len(doc_tokens)
        idf: dict[str, float] = {
            qt: math.log(1.0 + (n_docs - nq + 0.5) / (nq + 0.5)) for qt, nq in df.items() if nq > 0
        }
        scores: list[float] = []
        for counts in doc_counters:
            total = 0.0
            for qt in unique_stems:
                term_idf = idf.get(qt)
                if term_idf is None:
                    continue
                tf = counts.get(qt, 0)
                if tf <= 0:
                    continue
                total += term_idf * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b))
            scores.append(total)
        return scores

    @staticmethod
    def apply_phrase_boost(q_lower: str, candidates: list[Any], raw_bm25_scores: list[float]) -> None:
        q_clean = q_lower.strip()
        if not q_clean or len(q_clean) < 3:
            return
        pattern = re.compile(rf"(?:\b|_){re.escape(q_clean)}(?:\b|_)", re.IGNORECASE)
        for i, c in enumerate(candidates):
            s, o = _extract_cand_so(c)
            if pattern.search(s) or pattern.search(o):
                raw_bm25_scores[i] += LEX_EXACT_PHRASE_BONUS

    def score(
        self,
        query: str,
        candidates: list[Any],
        q_stems: list[str] | None = None,
        **kwargs: Any,
    ) -> list[float]:
        q_lower = query.strip().lower()
        if q_stems is None:
            q_stems = query_stems(query)
        doc_tokens = self.tokenize_candidates(candidates)
        raw_bm25_scores = self.calculate_scores(q_stems, doc_tokens)
        self.apply_phrase_boost(q_lower, candidates, raw_bm25_scores)
        max_bm25 = max(raw_bm25_scores, default=0.0)
        for i, c in enumerate(candidates):
            raw_bm25 = raw_bm25_scores[i] if i < len(raw_bm25_scores) else 0.0
            norm_bm25 = (raw_bm25 / max_bm25) if max_bm25 > 0.0 else 0.0
            tokens_set: set[str] = set(doc_tokens[i]) if i < len(doc_tokens) else set()
            if hasattr(c, "get"):
                c["_raw_bm25"] = raw_bm25
                c["_lex_score"] = norm_bm25
                c["_doc_tokens_set"] = tokens_set
                c["bm25_score"] = round(norm_bm25, 4)
                c["sparse_score"] = round(norm_bm25, 4)
            else:
                if hasattr(c, "bm25_score"):
                    c.bm25_score = round(norm_bm25, 4)
                if hasattr(c, "features"):
                    c.features.raw_bm25 = raw_bm25
                    c.features.bm25_score = round(norm_bm25, 4)
                    c.features.lexical_score = round(norm_bm25, 4)
                    c.features.doc_tokens = tokens_set
        return raw_bm25_scores


_XXH_READY = True


@lru_cache(maxsize=8192)
def compute_content_fingerprint(text: str, value: str | None = None) -> str:
    """Compute content fingerprint for candidate deduplication with anti-collision hash."""
    t = str(text)[:4096].strip()
    if ":" in t and len(t.split(":", 1)[0].split()) <= 3:
        t = t.split(":", 1)[1].strip()
    t = re.sub(r":stated_memory\b", "", t, flags=re.I)
    t_clean = " ".join(t.lower().split())
    if value is not None and str(value).strip():
        v_clean = " ".join(str(value)[:4096].lower().split())
        t_clean = f"{t_clean}|{v_clean}"
    tokens = [w for w in re.findall(r"\w+", t_clean[:256]) if len(w) >= 3 or w.isdigit()]
    prefix = "_".join(tokens[:8])
    if _XXH_READY:
        content_hash = str(xxhash.xxh3_64_hexdigest(t_clean.encode("utf-8")))
    else:  # pragma: no cover
        content_hash = format(zlib.crc32(t_clean.encode("utf-8")), "08x")
    return f"{prefix}::{content_hash}" if prefix else content_hash


def get_record_authority_score(subj: str) -> int:
    """Returns integer authority score in [0, 110] based on subject namespace."""
    s = str(subj).lower()
    if s.startswith(("rule:", "user_rule:", "user:rule:", "preference:", "constraint:")) or ":rule:" in s:
        return 110
    if s.startswith(("hermes:user_md:", "hermes:memory_md:")):
        return 100
    if s.startswith("mnemosyne:canonical_facts:"):
        return 70
    if s.startswith("mnemosyne:mnemosyne_working_memory:"):
        return 30
    return 80 if s.startswith("fact:") else (90 if (s.startswith("database_") or ":" not in s) else 50)


def get_authority_score(subj: str) -> float:
    """Returns float authority multiplier for record ranking."""
    s = str(subj).lower()
    if s.startswith(("rule:", "user_rule:", "user:rule:", "preference:", "constraint:")) or ":rule:" in s:
        return 1.10
    if s.startswith(("hermes:user_md:", "hermes:memory_md:")):
        return 1.00
    return 0.70 if s.startswith("fact:") else 0.50


def compute_record_rank(record: Any, query: str = "", now: float | None = None) -> float:
    """Computes base epistemic priority score for a record."""
    if not is_record_active(record, allow_reverification=True):
        return -5.0
    sc_val = float(_record_field(record, "score", 0.0) or 0.0)
    rel_reason = str(_record_field(record, "relevance_reason", "") or "")
    vs = float(_record_field(record, "dense_score", 0.0) or 0.0)
    ls = float(_record_field(record, "sparse_score", 0.0) or 0.0)
    gs = float(_record_field(record, "graph_score", 0.0) or 0.0)
    if "no_match" in rel_reason or (vs < 0.15 and ls <= 1e-6 and gs <= 1e-6):
        return round(min(sc_val, 0.05), 4)
    st = str(_record_field(record, "source_type", "user_explicit")).lower()
    vw = {"user_explicit": 1.0, "tool_output": 0.85, "external_doc": 0.65, "agent_inference": 0.50}.get(st, 0.5)
    c = float(_record_field(record, "confidence", 1.0))
    ts = float(_record_field(record, "timestamp", 0.0))
    age = max(0.0, (now if now is not None else time.time()) - ts) if ts > 0.0 else 0.0
    subj = _record_field(record, "subject", "")
    s_low = str(subj).lower()
    rank = (
        CANONICAL_CONSTANTS.similarity_weight_default * (vw * c)
        + CANONICAL_CONSTANTS.quarter_weight * get_authority_score(s_low)
    )
    if (s_low.startswith(("rule:", "user_rule:", "user:rule:", "preference:", "constraint:")) or ":rule:" in s_low) and (st == "user_explicit" or c >= 0.99):
        rank += 1.0 / (1.0 + 0.15 * math.log1p(age / SECONDS_PER_DAY))
    else:
        rank += (0.20 * (vw * c)) / (1.0 + 0.05 * (age / 3600.0))
    return round(rank, 4)


@lru_cache(maxsize=8192)
def _extract_subject_entities_and_stems(s_cand: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    subject_raw_parts = re.findall(r"[a-z0-9]+", s_cand)
    subject_entities = tuple(p for p in subject_raw_parts if not is_non_salient_key_token(p))
    subject_stems = tuple(_bilingual_stem(e) for e in subject_entities)
    return subject_entities, subject_stems


@lru_cache(maxsize=8192)
def _cached_doc_stems(subj: str, obj_snippet: str, stopword_count: int) -> tuple[str, ...]:
    return _query_stems_cached(f"{subj} {obj_snippet}", stopword_count)


_DOMAIN_STEM_EQUIVALENCES: dict[str, set[str]] = {
    "zasad": {"zasad", "regul", "reguł", "rule", "topolog", "doktryn", "inwariant"},
    "zasada": {"zasada", "reguła", "regula", "rule", "topologia", "topolog", "doktryna", "inwariant"},
    "dzialan": {"dzialan", "działan", "serwer", "serwuj", "daemon", "nasluch", "nasłuch", "uds", "operacj"},
    "działanie": {"działanie", "dzialanie", "serwer", "serwować", "serwowac", "daemon", "nasłuch", "nasłuchiwać", "uds", "operacja"},
    "modul": {"modul", "moduł", "module", "projekt", "project", "topolog", "kuzu", "kùzu", "ladybug"},
    "moduł": {"moduł", "module", "projekt", "project", "topologia", "topolog", "kuzu", "kùzu", "ladybug"},
}
_FUNCTIONAL_META_STEMS: set[str] = {
    "pełny", "pełna", "pełne", "cały", "cała", "całe", "przeczytać", "przeczytaj",
    "czytać", "móc", "możesz", "zrobić", "plik", "read", "omitted", "middl", "middle",
    "fila", "file", "read_file", "offset", "limit", "skil", "skill", "użyć",
    "sprawdzić", "pokazać", "zobaczyć", "otworzyć", "uruchomić", "napisać",
}
_UBIQUITOUS_CORPUS_STEMS: set[str] = {"atlas", "hermes"} | _FUNCTIONAL_META_STEMS


def score_bm25_soa(query: str, batch: Any) -> np.ndarray:
    """Computes vectorized BM25 + phrase boost directly into batch.raw_bm25 (zero dict allocation)."""
    n = len(batch)
    if n == 0:
        return batch.raw_bm25
    q_stems = query_stems(query)
    q_lower = query.lower().strip()
    sw_count = len(LanguageAssetManager.get_instance().get_stopwords("pl"))
    doc_tokens: list[list[str]] = []
    for i in range(n):
        subj = batch.subjects[i] if i < len(batch.subjects) else batch.keys[i]
        obj = batch.objects[i] if i < len(batch.objects) else ""
        doc_tokens.append(list(_cached_doc_stems(str(subj), str(obj)[:512], sw_count)))
    raw_bm25 = Bm25LexicalStrategy.calculate_scores(q_stems, doc_tokens)
    bm25_arr = np.asarray(raw_bm25, dtype=np.float32)
    q_stems_count = len(q_stems)
    if q_stems_count > 0:
        for i in range(n):
            cand_set = set(doc_tokens[i])
            equiv_bonus = 0.0
            for qs in q_stems:
                eq_set = _DOMAIN_STEM_EQUIVALENCES.get(qs)
                if eq_set and qs not in cand_set and (cand_set & eq_set):
                    equiv_bonus += 0.85
            if equiv_bonus > 0.0:
                bm25_arr[i] += equiv_bonus
    exact_key_matches: set[int] = set()
    if len(q_lower) >= 6:
        for i in range(n):
            k_low = (batch.keys[i] if i < len(batch.keys) else "").lower()
            subj = (batch.subjects[i] if i < len(batch.subjects) else k_low).lower()
            obj = (batch.objects[i] if i < len(batch.objects) else "").lower()
            if q_lower == k_low or q_lower == subj:
                exact_key_matches.add(i)
                bm25_arr[i] += 2.0
            elif q_lower in subj or q_lower in obj:
                bm25_arr[i] += 2.0
    max_b = float(np.max(bm25_arr)) if n > 0 else 0.0
    if max_b > 1e-6:
        bm25_arr = np.clip(bm25_arr / (max_b + 0.5), 0.0, 1.0).astype(np.float32)
        if q_stems_count >= 2:
            q_stems_set = set(q_stems)
            ubiq_stems = set(_UBIQUITOUS_CORPUS_STEMS)
            specific_q = [qs for qs in q_stems if qs not in ubiq_stems]
            for i in range(n):
                if i in exact_key_matches or bm25_arr[i] <= 1e-6:
                    continue
                cand_set = set(doc_tokens[i])
                matched = sum(1 for qs in q_stems if cand_set & _DOMAIN_STEM_EQUIVALENCES.get(qs, {qs}))
                matched_spec = sum(1 for qs in specific_q if cand_set & _DOMAIN_STEM_EQUIVALENCES.get(qs, {qs}))
                subj_low = (batch.subjects[i] if i < len(batch.subjects) else batch.keys[i]).lower()
                subj_ents, subj_stems = _extract_subject_entities_and_stems(subj_low)
                has_subj = any(e in q_lower for e in subj_ents if e not in ubiq_stems) or any(
                    st in q_stems_set for st in subj_stems if st not in ubiq_stems
                )
                no_vec_or_graph = float(batch.raw_dense[i]) < 0.15 and float(batch.raw_ppr[i]) <= 1e-6
                if specific_q and matched_spec == 0 and not has_subj:
                    bm25_arr[i] *= 0.08 if no_vec_or_graph else 0.15
                elif no_vec_or_graph and matched_spec < 2 and not has_subj and q_stems_count >= 2:
                    cov = float(max(matched_spec, 1)) / float(max(len(specific_q), q_stems_count))
                    bm25_arr[i] *= min(0.45, cov * 1.1)
                elif matched <= 1 and not has_subj and q_stems_count >= 3:
                    cov = float(matched) / float(q_stems_count)
                    bm25_arr[i] *= min(1.0, cov * 1.5)
    batch.raw_bm25[:] = bm25_arr
    return batch.raw_bm25


_JUNK_SUBJECT_PREFIXES: tuple[str, ...] = (
    "test:", "probe:", "bench:", "agi:test:", "test:agi:", "dummy:", "mnemosyne:wm:test:",
)
JUNK_RANK_PENALTY: float = 0.3


class MetabolismBatchResult(TypedDict):
    """Typed batch retention decision output from MDL + Rate-Distortion metabolism."""

    decisions: list[str]
    mdl_scores: np.ndarray
    salience_scores: np.ndarray
    keep_count: int
    consolidate_count: int
    prune_count: int
    compression_ratio: float


def is_junk_record(c: MemoryRecord | Mapping[str, str | float | int | bool | None], /) -> bool:
    """Identifies test/probe/scratch junk records so ranking can demote them lexicographically."""
    subj = str(_record_field(c, "subject", "") or "").strip().lower()
    key = str(_record_field(c, "key", "") or "").strip().lower()
    src_type = str(_record_field(c, "source_type", "") or "").strip().lower()
    val = str(_record_field(c, "value", "") or _record_field(c, "object", "") or "").strip()
    if subj.startswith(_JUNK_SUBJECT_PREFIXES) or key.startswith(_JUNK_SUBJECT_PREFIXES):
        return True
    if ":test:" in key:
        return True
    if len(val) < 10 and (src_type in ("test", "probe", "bench") or ":test:" in key or subj.startswith("test")):
        return True
    return False


_is_junk_record = is_junk_record


def junk_mask_soa(batch: CandidateSoABatch) -> np.ndarray:
    """Vectorized boolean mask (shape=(N,), dtype=bool) identifying test/probe/scratch rows in CandidateSoABatch.

    Columnar numpy: string kolumny są materializowane raz do ``<U`` ndarray, a test
    prefiksów/ długości jest liczony kernelami ``np.char`` (zero pętli per wiersz).
    Semantyka identyczna z ``is_junk_record`` (dyscyplina "value" -> fallback "object").
    """
    n = len(batch.keys)
    if n == 0:
        return np.zeros(0, dtype=np.bool_)
    subjects = batch.subjects if len(batch.subjects) >= n else list(batch.subjects) + list(batch.keys[len(batch.subjects):])
    objects = batch.objects if len(batch.objects) >= n else list(batch.objects) + [""] * (n - len(batch.objects))
    source_types = (
        batch.source_types if len(batch.source_types) >= n else list(batch.source_types) + [""] * (n - len(batch.source_types))
    )
    keys_v = np.char.lower(np.char.strip(np.asarray(list(batch.keys)[:n], dtype=str)))
    subj_v = np.char.lower(np.char.strip(np.asarray(list(subjects)[:n], dtype=str)))
    val_v = np.char.strip(np.asarray(list(objects)[:n], dtype=str))
    src_v = np.char.lower(np.char.strip(np.asarray(list(source_types)[:n], dtype=str)))

    prefix_hit = np.zeros(n, dtype=np.bool_)
    for prefix in _JUNK_SUBJECT_PREFIXES:
        prefix_hit |= np.char.startswith(subj_v, prefix) | np.char.startswith(keys_v, prefix)
    test_key = np.char.find(keys_v, ":test:") >= 0
    short_val = np.char.str_len(val_v) < 10
    junk_source = np.isin(src_v, ("test", "probe", "bench")) | test_key | np.char.startswith(subj_v, "test")
    return np.asarray(prefix_hit | test_key | (short_val & junk_source), dtype=np.bool_)


def apply_junk_rank_penalty(scored: list[Any]) -> list[Any]:
    """Lexicographically partitions junk records after non-junk winners with idempotent score penalty."""
    for c in [c for c in scored if hasattr(c, "get") and is_junk_record(c)]:
        if (cur := float(c.get("score", 0.0))) != round(float(c.get("junk_rank_raw", cur)) * JUNK_RANK_PENALTY, 6):
            c["junk_rank_raw"], c["score"], c.setdefault("metadata", {})["junk_rank_penalty"] = (
                cur,
                round(cur * JUNK_RANK_PENALTY, 6),
                JUNK_RANK_PENALTY,
            )
    scored.sort(
        key=lambda c: (
            (1 if hasattr(c, "get") and ("junk_rank_penalty" in (c.get("metadata") or {}) or is_junk_record(c)) else 0),
            -(float(c.get("score", 0.0)) if hasattr(c, "get") else 0.0),
        )
    )
    return scored



"""Vectorized Columnar C++23 SoA Fuser: DBSF, JEPA Trajectory Coupling, CPoF Damping & 0/1 Knapsack."""



try:
    import simsimd as _simsimd
    HAS_SIMSIMD = True
except ImportError:
    _simsimd = None
    HAS_SIMSIMD = False


_RESONANCE_FLOOR: float = RESONANCE_FLOOR
CHANNEL_TAUS = (TAU_LEX, TAU_DENSE, TAU_GRAPH, 1.0)




class TensorRetrievalFuser:
    """Single Columnar C++23 SoA Fusion Engine (DBSF + JEPA + TTT + CPoF + 0/1 Knapsack)."""

    DEFAULT_CHANNEL_WEIGHTS = np.array([CANONICAL_CONSTANTS.quarter_weight] * 4, dtype=np.float64)
    _stiefel_f32_cache: tuple[Any, ...] | None = None

    @staticmethod
    def _platt_scalar(v: float, mu: float = PLATT_MU, beta: float = PLATT_BETA) -> float:
        if v <= PLATT_ZERO_FLOOR:
            return 0.0
        if v < PLATT_HINGE:
            xb = max(-40.0, min(40.0, beta * (PLATT_HINGE - mu)))
            sb = 1.0 / (1.0 + math.exp(-xb))
            t = max(0.0, min(1.0, (v - PLATT_ZERO_FLOOR) / (PLATT_HINGE - PLATT_ZERO_FLOOR)))
            return float((3.0 * t * t - 2.0 * t * t * t) * sb)
        x = max(-40.0, min(40.0, beta * (v - mu)))
        return float(1.0 / (1.0 + math.exp(-x)))

    @classmethod
    def compute_channel_entropy_precisions(
        cls,
        raw_bm25: np.ndarray,
        raw_dense: np.ndarray,
        raw_ppr: np.ndarray,
        channel_mask: np.ndarray,
        prior_weights: np.ndarray | None = None,
    ) -> np.ndarray:
        """Adaptacyjne wagi precyzji kanałów pi_c z znormalizowanej entropii Shannona (izomorficzne z C++23)."""
        n = int(len(raw_bm25))
        w_prior = np.asarray(
            prior_weights if prior_weights is not None else cls.DEFAULT_CHANNEL_WEIGHTS,
            dtype=np.float64,
        )
        if n <= 0:
            return w_prior.copy()
        s1 = np.fromiter((cls._platt_scalar(float(v)) for v in raw_dense), dtype=np.float64, count=n)
        s3 = np.where((np.asarray(channel_mask, dtype=np.uint8) & 8) != 0, 1.0, 0.0)
        channels = (
            np.asarray(raw_bm25, dtype=np.float64),
            s1,
            np.asarray(raw_ppr, dtype=np.float64),
            s3,
        )
        log_n = math.log(n) if n > 1 else 1.0
        w_eff = np.zeros(4, dtype=np.float64)
        for c, (sc, tau) in enumerate(zip(channels, CHANNEL_TAUS, strict=True)):
            c_max = float(np.max(sc))
            c_min = float(np.min(sc))
            alpha_c = math.tanh(max(0.0, c_max) / tau)
            if n <= 1:
                neg_ent = 1.0 if c_max > 1e-9 else 0.0
            else:
                span = c_max - c_min
                if span > 1e-9:
                    s_tilde = (sc - c_min) / span
                    logits = 4.0 * s_tilde
                    logits = logits - float(np.max(logits))
                    exp_l = np.exp(logits)
                    probs = exp_l / max(float(np.sum(exp_l)), 1e-30)
                    pos = probs[probs > 1e-30]
                    h_c = -float(np.sum(pos * np.log(pos)))
                    h_norm = max(0.0, min(1.0, h_c / log_n))
                    neg_ent = 1.0 - h_norm
                else:
                    neg_ent = 0.0
            pi_c = alpha_c * (neg_ent + CANONICAL_CONSTANTS.epistemic_gain_trigger)
            w_eff[c] = float(w_prior[c]) * max(1e-6, pi_c)
        w_sum = float(np.sum(w_eff))
        if w_sum > 1e-9:
            w_eff *= float(np.sum(w_prior)) / w_sum
        return w_eff

    @classmethod
    def compute_ttt_resonance(
        cls,
        ttt: Any,
        q: Sequence[float] | np.ndarray,
        candidates: Sequence[Any],
    ) -> np.ndarray:
        """TTT plasticity resonance r_i^TTT = relu(<z_q, z_i> / (||z_q|| * ||z_i||))."""
        if not candidates:
            return np.zeros(0, dtype=np.float32)
        q_arr = np.asarray(q, dtype=np.float32)
        input_dim = int(getattr(ttt, "input_dim", 64))
        q_slice = q_arr[:input_dim]
        if len(q_slice) < input_dim:
            q_slice = np.pad(q_slice, (0, input_dim - len(q_slice)))
        z_q = np.asarray(ttt.forward(q_slice) if hasattr(ttt, "forward") else q_slice, dtype=np.float32).reshape(-1)
        z_q_norm = float(np.linalg.norm(z_q))
        if z_q_norm < 1e-9:
            return np.zeros(len(candidates), dtype=np.float32)
        # Tier 0 (SALVAGE SA3 na RC): forward per kandydat zostaje sekwencyjny,
        # ale kosinusy to JEDEN BLAS gemv (macierz znormalizowanych z_i @ u_q)
        # zamiast skalarnego np.dot w pętli (atol=1e-5 vs ścieżka skalarna).
        out = np.zeros(len(candidates), dtype=np.float32)
        zs: list[Any] = []
        valid_indices: list[int] = []
        for idx, c in enumerate(candidates):
            cand_vec = c.get("vector") if hasattr(c, "get") else c
            if cand_vec is None and hasattr(c, "get") and "metadata" in c and hasattr(c["metadata"], "get"):
                cand_vec = c["metadata"].get("vector")
            if cand_vec is None:
                continue
            c_arr = np.asarray(cand_vec, dtype=np.float32).reshape(-1)
            c_slice = c_arr[:input_dim]
            if len(c_slice) < input_dim:
                c_slice = np.pad(c_slice, (0, input_dim - len(c_slice)))
            zs.append(np.asarray(ttt.forward(c_slice) if hasattr(ttt, "forward") else c_slice, dtype=np.float32).reshape(-1))
            valid_indices.append(idx)
        if not valid_indices:
            return out
        Z = tier0.stack_vectors(zs, int(z_q.shape[0]), dtype=np.float64)
        u_q = (z_q / z_q_norm).astype(np.float64).reshape(-1)
        valid_sims = np.maximum(0.0, tier0.sims_blas(tier0.row_normalized(Z, eps=1e-9), u_q)).astype(np.float32)
        out[valid_indices] = valid_sims
        return out

    @staticmethod
    def _compute_pool_diagnostics_dict(u_arr: np.ndarray, n: int) -> dict[str, float]:
        calib = calibrate_gibbs_distribution(u_arr)
        return {
            "shannon_entropy_bits": calib.shannon_entropy_bits,
            "snr_ratio": calib.snr_ratio,
            "gibbs_beta_star": calib.beta_star,
            "effective_pool_n_eff": calib.n_eff,
        }

    @classmethod
    def fuse_soa(
        cls,
        batch: CandidateSoABatch,
        jepa_predicted_state: Sequence[float] | None = None,
        jepa_divergence: float = 0.0,
        regime: str = "CRYSTALLIZED",
        token_budget: int = 1500,
        channel_weights: np.ndarray | None = None,
        precision_tensor: Any | None = None,
        ttt_zq_proto: np.ndarray | None = None,
    ) -> np.ndarray:
        """Executes C++23 SoA fusion directly on CandidateSoABatch arrays, writing fused_scores and returning winner_indices."""
        n = len(batch)
        if n == 0:
            batch.winner_indices = np.zeros(0, dtype=np.int32)
            return batch.winner_indices
        if len(batch.fused_scores) != n:
            batch.fused_scores = np.zeros(n, dtype=np.float32)
        if len(batch.platt_dense) != n:
            batch.platt_dense = np.zeros(n, dtype=np.float32)
        if len(batch.b_jepa) != n:
            batch.b_jepa = np.zeros(n, dtype=np.float32)
        if len(batch.b_ttt) != n:
            batch.b_ttt = np.zeros(n, dtype=np.float32)
        if len(batch.cpof_pen) != n:
            batch.cpof_pen = np.zeros(n, dtype=np.float32)
        if len(batch.delta_syn) != n:
            batch.delta_syn = np.zeros(n, dtype=np.float32)

        w_ch = np.asarray(channel_weights if channel_weights is not None else cls.DEFAULT_CHANNEL_WEIGHTS, dtype=np.float32)
        regime_mult = 2.0 if regime in ("EXPLORING", "EXPLORATION") else (0.5 if regime == "CRYSTALLIZED" else 1.0)
        jepa_arr = np.asarray(jepa_predicted_state, dtype=np.float32) if jepa_predicted_state is not None else None
        ttt_arr = np.asarray(ttt_zq_proto, dtype=np.float32).reshape(-1) if ttt_zq_proto is not None else None
        if ttt_arr is not None:
            if ttt_arr.shape != (64,):
                raise ValueError(f"ttt_zq_proto must be a 64-D vector (shape=(64,)), got shape={ttt_arr.shape}")
            if not np.all(np.isfinite(ttt_arr)):
                raise ValueError("ttt_zq_proto must contain finite values (no NaN/Inf)")
        pi_mult = None
        if precision_tensor is not None and hasattr(precision_tensor, "get_precision"):
            if len(batch.source_types) == n:
                srcs = batch.source_types
            elif len(batch.metadata_list) == n:
                srcs = [
                    str(m.get("source_type") or (batch.sources[idx] if idx < len(batch.sources) else "user_explicit"))
                    for idx, m in enumerate(batch.metadata_list)
                ]
            else:
                srcs = batch.sources if len(batch.sources) == n else ["user_explicit"] * n
            pi_mult = np.fromiter(
                (max(0.55, min(1.30, 0.72 + 0.14 * float(precision_tensor.get_precision(s)))) for s in srcs),
                dtype=np.float32,
                count=n,
            )

        vecs = batch.vectors if batch.vectors.ndim == 2 and batch.vectors.shape[0] == n and batch.vectors.shape[1] > 0 else None
        vecs_jepa = vecs
        vecs_ttt = vecs
        if vecs is not None and vecs.shape[1] == 512 and (jepa_arr is not None or ttt_arr is not None):
            proj = get_stiefel_projector()
            cache_key = (id(proj), int(getattr(proj, "adaptation_count", 0)))
            cached = cls._stiefel_f32_cache
            if cached is None or cached[0] != cache_key:
                p1 = np.ascontiguousarray(proj.p_512_64, dtype=np.float32)
                p2 = np.ascontiguousarray(proj.p_64_32, dtype=np.float32)
                cls._stiefel_f32_cache = (cache_key, p1, p2)
            else:
                _, p1, p2 = cached
            if ttt_arr is not None and ttt_arr.shape[0] == 64:
                v64 = cpp23_stiefel_project_batch(vecs, p1)
                if v64 is not None:
                    vecs_ttt = v64
            if jepa_arr is not None and jepa_arr.shape[0] == 32:
                v32 = cpp23_stiefel_project_batch(vecs, p1, p2)
                if v32 is not None:
                    vecs_jepa = v32

        winners = cpp23_soa_tensor_fuse(
            raw_bm25=batch.raw_bm25,
            raw_dense=batch.raw_dense,
            raw_ppr=batch.raw_ppr,
            channel_mask=batch.channel_mask,
            confidences=batch.confidences,
            cpof_severities=batch.cpof_severities,
            token_counts=batch.token_counts,
            vectors=vecs,
            jepa_pred=jepa_arr,
            jepa_divergence=float(jepa_divergence),
            regime_mult=float(regime_mult),
            ttt_proto=ttt_arr,
            channel_weights=w_ch,
            pi_mult=pi_mult,
            token_budget=int(token_budget),
            out_fused_scores=batch.fused_scores,
            out_b_jepa=batch.b_jepa,
            out_b_ttt=batch.b_ttt,
            out_cpof_pen=batch.cpof_pen,
            out_delta_syn=batch.delta_syn,
            out_platt_dense=batch.platt_dense,
            vectors_jepa=vecs_jepa,
            vectors_ttt=vecs_ttt,
        )
        if winners is not None:
            batch.winner_indices = winners
        else:
            order = np.argsort(-batch.raw_dense, kind="mergesort")
            batch.fused_scores[:] = np.clip(batch.raw_dense, 0.0, 1.0)
            batch.winner_indices = order[: min(n, 16)].astype(np.int32)

        u_arr = np.asarray(batch.fused_scores, dtype=np.float64)
        batch.pool_diagnostics = cls._compute_pool_diagnostics_dict(u_arr, n)
        return batch.winner_indices






class SalienceDecayEngine:
    """
    Moduł A: Silnik Wagowania i Zapominania (Salience & Recency Decay).

    Wylicza dynamiczną ważność faktu:
        S(f) = w_sim * Sim(q, f) + w_imp * I(f) + w_rec * e^(-lambda * (t - t0)) + w_freq * log(1 + N_access)
    """

    def __init__(
        self,
        weight_similarity: float = CANONICAL_CONSTANTS.similarity_weight_default,
        weight_importance: float = 0.30,
        weight_recency: float = 0.20,
        weight_frequency: float = 0.10,
        decay_lambda: float | None = None,  # V324 P1-11: None = wspólny zegar salience z render/config (per-day -> sekundy)
        prune_threshold: float = 0.15,
        active_sensing_engine: Any | None = None,
        precision_tensor: Any | None = None,
    ):
        # V158 FIX-6: wire weights from Active Sensing (closed-loop) when a
        # live engine is provided; otherwise log a WARNING naming the
        # static-default fallback so the open-loop is invisible in telemetry.
        self.w_sim = float(weight_similarity)
        self.w_imp = float(weight_importance)
        self.w_rec = float(weight_recency)
        self.w_freq = float(weight_frequency)
        # V324 (P1-11): jeden zegar salience — lambda pochodna z render._salience_lambda()
        # (config salience_decay_per_day, dzien -> sekundy). Stara 1e-4/s (~2h half-life)
        # byla stala testowa w niespojna z fusion/render.
        if decay_lambda is None:
            # V324 (P1-11): JEDEN kanoniczny zegar salience — ten sam config-key
            # (salience_decay_per_day) i ta sama kanoniczna stale z core.constants,
            # ktore czyta cognitive.retrieval.render._salience_lambda(). Layering:
            # extensions -> core (zero importow cognitive). dzien -> sekundy.
            decay_lambda = float(getattr(
                get_config(), "salience_decay_per_day", SALIENCE_DECAY_PER_DAY)) / SECONDS_PER_DAY
        self.decay_lambda = float(decay_lambda)
        self.prune_threshold = prune_threshold
        self.active_sensing_engine = active_sensing_engine
        self.precision_tensor = precision_tensor
        self._freq_half_scale = math.log1p(4.0)
        # V180 (Filar II: Causal Closed-Loop):
        # Wagi bazowe (self.w_sim, self.w_rec, self.w_imp, self.w_freq) są BEZWZGLĘDNIE NIEMUTOWALNE
        # (frozen read-only baseline). Eliminacja mutacji w __init__ zapobiega podwójnej akumulacji
        # kary/premii i desynchronizacji stanu. Wszelka modulacja temperaturowa jest wyliczana
        # czysto funkcyjnie i bezstanowo w _effective_weights(record).
        self.using_static_defaults: bool = active_sensing_engine is None and precision_tensor is None
        self._last_error: str = ""
        self._diagnostics: list[DiagnosticNote] = []


    def _effective_weights(self, record: MemoryRecord) -> tuple[float, float]:
        """V158.1 (PILLAR II): per-call effective (w_sim, w_rec) pair.

        Cognitive temperature T is re-read from the wired Active Sensing
        engine (or precision tensor) at *every* scoring call — the closed
        loop, not the state frozen at construction.  Returns the effective
        pair: high T ⇒ w_rec rises as `0.15·T·funding` while w_sim drops
        concretely (sum preserved ≈1.0).  Without a live sensing source,
        falls back to the static configured baseline (documented fallback,
        never a lie).
        """
        baseline_sim = self.w_sim
        baseline_rec = self.w_rec
        t: float | None = None
        as_engine = self.active_sensing_engine
        if as_engine is not None:
            getter = getattr(as_engine, "get_entity_temperature", None)
            if callable(getter):
                try:
                    # V163: GETTER musi identyfikować encję wg kanonicznego subject.
                    # `MemoryRecord` nie posiada pola `key` — placeholder zwracał "" pusty
                    # identyfikator, więc adaptacja wagowa była fikcją.
                    entity_id = (
                        getattr(record, "effective_subject", None)
                        or getattr(record, "subject", None)
                        or ""
                    )
                    probe = getter(entity_id) if entity_id else None
                except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
                    self._last_error = str(exc)
                    self._diagnostics.append(
                        DiagnosticNote(code="precision_getter_failed", severity="warning", detail=str(exc))
                    )
                    probe = None
                try:
                    t = float(probe)  # type: ignore[arg-type]
                except (TypeError, ValueError) as exc:
                    self._last_error = str(exc)
                    self._diagnostics.append(
                        DiagnosticNote(code="precision_probe_cast_failed", severity="warning", detail=str(exc))
                    )
                    t = None
        if t is None and self.precision_tensor is not None:
            pt = self.precision_tensor
            if hasattr(pt, "get_precision_t"):
                try:
                    t = float(pt.get_precision_t())
                except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
                    self._last_error = str(exc)
                    self._diagnostics.append(
                        DiagnosticNote(code="precision_tensor_lookup_failed", severity="warning", detail=str(exc))
                    )
                    t = None
            elif hasattr(pt, "temperature"):
                try:
                    t = float(pt.temperature)
                except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
                    self._last_error = str(exc)
                    self._diagnostics.append(
                        DiagnosticNote(code="precision_temperature_lookup_failed", severity="warning", detail=str(exc))
                    )
                    t = None
        if t is None:
            return baseline_sim, baseline_rec
        t = max(0.0, min(1.0, float(t)))
        boost = 0.15 * t
        rec = min(CANONICAL_CONSTANTS.similarity_weight_default, baseline_rec + boost)
        sim = max(0.1, baseline_sim - boost)
        return sim, rec

    def calculate_salience(
        self,
        record: MemoryRecord,
        similarity_score: float = 0.0,
        current_time: float | None = None,
    ) -> float:
        """
        Oblicza łączną wagę ważności faktu w danym momencie czasu.
        """
        sim_val = float(similarity_score)
        imp_val = float(record.importance_score)
        rec_ts = float(record.timestamp)
        now = float(current_time) if current_time is not None else time.time()
        if not (math.isfinite(sim_val) and math.isfinite(imp_val) and math.isfinite(rec_ts) and math.isfinite(now)):
            raise ValueError(
                f"SalienceDecayEngine.calculate_salience: non-finite input sim={similarity_score!r} imp={record.importance_score!r} ts={record.timestamp!r}"
            )
        time_delta_seconds = max(0.0, now - rec_ts)

        # 1. Składnik semantyczny Sim(q, f) — per-call waga (V158.1 closed-loop)
        sim_w, rec_w = self._effective_weights(record)
        sim_part = sim_w * max(0.0, min(1.0, sim_val))  # clamp01 scope: nie-confidence (waga/penalty)

        # 2. Składnik wewnętrznej ważności I(f)
        imp_part = self.w_imp * max(0.0, min(1.0, imp_val))  # clamp01 scope: nie-confidence (waga/penalty)

        # 3. Składnik świeżości (Recency Decay) e^(-lambda * dt) modulowany wyuczoną precyzją źródła
        eff_lambda = self.decay_lambda
        if self.precision_tensor is not None and hasattr(self.precision_tensor, "get_precision"):
            st = getattr(record, "source_type", None) or getattr(record, "source", "user_explicit")
            pi_val = max(0.1, float(self.precision_tensor.get_precision(st)))
            eff_lambda = self.decay_lambda / pi_val
        rec_decay = math.exp(-min(700.0, eff_lambda * time_delta_seconds))
        rec_part = rec_w * rec_decay

        # 4. Składnik częstotliwości scale-free rational log(1 + N) / (log(1 + N) + half_scale)
        log_c = math.log1p(max(0.0, float(record.access_count)))
        freq_normalized = log_c / (log_c + self._freq_half_scale) if log_c > 0.0 else 0.0
        freq_part = self.w_freq * freq_normalized

        score = sim_part + imp_part + rec_part + freq_part
        return float(score)


    def compute_salience_batch(
        self,
        timestamps: np.ndarray | list[float],
        confidences: np.ndarray | list[float],
        access_counts: np.ndarray | list[int | float],
        importances: np.ndarray | list[float],
        current_time: float | None = None,
        similarities: np.ndarray | list[float] | None = None,
    ) -> np.ndarray:
        """Natywne wektorowe obliczanie istotności z surowych kolumn numerycznych bez instancji MemoryRecord."""
        ts = np.asarray(timestamps, dtype=np.float64)
        if len(ts) == 0:
            return np.empty(0, dtype=np.float32)
        confs_raw = np.asarray(confidences, dtype=np.float64)
        accs_raw = np.asarray(access_counts, dtype=np.float64)
        imps_raw = np.asarray(importances, dtype=np.float64)
        sims_raw = (
            np.asarray(similarities, dtype=np.float64)
            if similarities is not None
            else np.zeros(len(ts), dtype=np.float64)
        )
        if not (
            bool(np.all(np.isfinite(ts)))
            and bool(np.all(np.isfinite(confs_raw)))
            and bool(np.all(np.isfinite(accs_raw)))
            and bool(np.all(np.isfinite(imps_raw)))
            and bool(np.all(np.isfinite(sims_raw)))
        ):
            raise ValueError("SalienceDecayEngine.compute_salience_batch: non-finite column values")
        now = float(current_time) if current_time is not None else time.time()
        dts = np.maximum(0.0, now - ts)
        sims = np.clip(sims_raw.astype(np.float32), 0.0, 1.0)
        accs = np.maximum(0.0, accs_raw)
        imps = np.clip(imps_raw.astype(np.float32), 0.0, 1.0)

        sim_part = self.w_sim * sims
        imp_part = self.w_imp * imps
        rec_decay = np.exp(-np.minimum(700.0, self.decay_lambda * dts), dtype=np.float64)
        rec_part = (self.w_rec * rec_decay).astype(np.float32)
        log_accs = np.log1p(accs)
        freq_normalized = (log_accs / (log_accs + self._freq_half_scale)).astype(np.float32)
        freq_part = self.w_freq * freq_normalized

        return (sim_part + imp_part + rec_part + freq_part).astype(np.float32)


    def should_prune(
        self,
        record: MemoryRecord,
        current_time: float | None = None,
    ) -> bool:
        """
        Decyduje czy fakt uległ zapomnieniu i powinien zostać usunięty w fazie Sleep Cycle.
        Zmienne stanu (is_state_variable) oraz fakty o maksymalnej ważności (I=1.0) nigdy nie są usuwane.
        """
        if record.is_state_variable or record.importance_score >= CANONICAL_CONSTANTS.importance_pin_threshold:
            return False

        # Wycena bazowa bez dopasowania zapytania (Sim=0)
        base_salience = self.calculate_salience(record, similarity_score=0.0, current_time=current_time)
        return base_salience < self.prune_threshold

    def compute_mdl_retention_value(
        self,
        *,
        salience: float,
        confidence: float,
        access_count: int | float,
        token_count: int | float,
        redundancy: float = 0.0,
    ) -> float:
        """Minimum Description Length (MDL / Rate-Distortion) net utility for memory retention.

        U_i - lambda_mdl * L_i, balancing future log-predictive gain (salience, confidence,
        access frequency) against token-length and redundant overlap cost.
        """
        sal = max(0.0, min(1.0, float(salience)))
        conf = max(0.0, min(1.0, float(confidence)))
        acc = max(0.0, float(access_count))
        toks = max(1.0, float(token_count))
        red = max(0.0, min(1.0, float(redundancy)))

        utility_bits = sal * (0.65 + CANONICAL_CONSTANTS.epistemic_gain_trigger * math.log1p(acc)) * (0.50 + 0.50 * conf)
        desc_cost_bits = (toks / 512.0) + 0.45 * red
        return round(float(utility_bits - CANONICAL_CONSTANTS.quarter_weight * desc_cost_bits), 6)

    def evaluate_metabolism_batch(
        self,
        candidates: Sequence[MemoryRecord | Mapping[str, str | float | int | bool | list[str] | dict[str, str | float | int | bool] | None]],
        *,
        current_time: float | None = None,
        protect_persistent: bool = True,
        recent_grace_seconds: float = 3600.0,
        keep_threshold: float = 0.14,
        prune_threshold: float = 0.05,
    ) -> MetabolismBatchResult:
        """Evaluates keep / consolidate / prune actions via MDL + Rate-Distortion with strict guards."""
        n = len(candidates)
        if n == 0:
            return {
                "decisions": [],
                "mdl_scores": np.empty(0, dtype=np.float32),
                "salience_scores": np.empty(0, dtype=np.float32),
                "keep_count": 0,
                "consolidate_count": 0,
                "prune_count": 0,
                "compression_ratio": 0.0,
            }

        now = float(current_time if current_time is not None else time.time())
        confs = np.array([resolve_confidence(c.get("confidence"), default=MISSING_CONFIDENCE_DEFAULT) for c in candidates], dtype=np.float32)
        imps = np.array([resolve_score(c.get("importance_score"), default=0.5) for c in candidates], dtype=np.float32)
        accs = np.array([float(c.get("access_count", 0) or 0) for c in candidates], dtype=np.float32)
        last_accs = np.array([float(c.get("last_accessed", c.get("timestamp", now)) or now) for c in candidates], dtype=np.float64)
        salience_scores = self.compute_salience_batch(
            timestamps=last_accs,
            confidences=confs,
            access_counts=accs,
            importances=imps,
            current_time=now,
        )

        # Count shared stem/root cluster occupancy as redundancy proxy in [0, 1].
        root_counts: dict[str, int] = {}
        roots: list[str] = []
        tokens_arr = np.zeros(n, dtype=np.float32)
        for idx, c in enumerate(candidates):
            k_str = str(c.get("key") or c.get("subject") or "").lower().strip()
            v_str = str(c.get("value") or c.get("object") or "")
            root = k_str.split(":", 1)[0] if ":" in k_str else k_str.split("_", 1)[0]
            roots.append(root)
            if root:
                root_counts[root] = root_counts.get(root, 0) + 1
            tokens_arr[idx] = max(4.0, float(len(v_str) + len(k_str)) / 4.0)

        decisions: list[str] = []
        mdl_scores = np.zeros(n, dtype=np.float32)
        total_tokens = float(np.sum(tokens_arr))
        removed_tokens = 0.0
        keep_cnt = consolid_cnt = prune_cnt = 0

        for idx, c in enumerate(candidates):
            key_low = str(c.get("key") or "").lower().strip()
            src_low = str(c.get("source_type") or "").lower()
            is_persistent_key = protect_persistent and any(key_low.startswith(p) for p in PERSISTENT_KEY_PREFIXES)
            is_state_pinned = bool(c.get("is_pinned") or c.get("is_axiom") or float(imps[idx]) >= CANONICAL_CONSTANTS.importance_pin_threshold)
            is_user_high = (src_low == "user_explicit") and float(confs[idx]) >= 0.99
            is_recent = (now - float(last_accs[idx])) < float(recent_grace_seconds)

            occ = max(1, root_counts.get(roots[idx], 1))
            redundancy = min(1.0, float(occ - 1) / 4.0)
            mdl_val = self.compute_mdl_retention_value(
                salience=float(salience_scores[idx]),
                confidence=float(confs[idx]),
                access_count=float(accs[idx]),
                token_count=float(tokens_arr[idx]),
                redundancy=redundancy,
            )
            mdl_scores[idx] = mdl_val

            if is_persistent_key or is_state_pinned or is_user_high or (is_recent and float(confs[idx]) >= 0.30):
                action = "keep"
                keep_cnt += 1
            elif float(confs[idx]) < 0.30 or float(salience_scores[idx]) < self.prune_threshold or mdl_val < float(prune_threshold):
                action = "prune"
                prune_cnt += 1
                removed_tokens += float(tokens_arr[idx])
            elif mdl_val < float(keep_threshold) and redundancy >= CANONICAL_CONSTANTS.quarter_weight:
                action = "consolidate"
                consolid_cnt += 1
                removed_tokens += 0.50 * float(tokens_arr[idx])
            else:
                action = "keep"
                keep_cnt += 1
            decisions.append(action)

        comp_ratio = round(removed_tokens / max(1.0, total_tokens), 4)
        return {
            "decisions": decisions,
            "mdl_scores": mdl_scores,
            "salience_scores": salience_scores,
            "keep_count": keep_cnt,
            "consolidate_count": consolid_cnt,
            "prune_count": prune_cnt,
            "compression_ratio": comp_ratio,
        }

"""ATLAS L3 Procedural: Fiber Bundle Clustering, Vector Cosine Pairs & Canonical Selection (V205).

Extracted from `l3_procedural/declarative_consolidator.py` to enforce Single Responsibility Principle (SRP),
strict <= 850 LOC modularity, and zero inner imports.
"""



def are_orthogonal_slots(
    coord_a: EpistemicCoordinate,
    coord_b: EpistemicCoordinate,
) -> bool:
    """Identity-First Supersession Algebra: distinct canonical (entity_root, slot) coordinates are always orthogonal."""
    return (coord_a.entity_root.lower(), coord_a.slot.lower()) != (
        coord_b.entity_root.lower(),
        coord_b.slot.lower(),
    )


class CandidateFact:
    """A single declarative candidate extracted from verified KV state."""

    __slots__ = ("key", "value", "text", "confidence", "timestamp", "metadata")

    def __init__(
        self,
        key: str,
        value: Any,
        text: str,
        confidence: float,
        timestamp: float,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.key = key
        self.value = value
        self.text = text
        self.confidence = confidence
        self.timestamp = timestamp
        self.metadata = metadata or {}

    @property
    def root(self) -> str:
        return entity_root(self.key)


def numpy_cosine_pairs(
    vectors: Sequence[Sequence[float]],
    threshold: float,
) -> list[tuple[int, int, float]]:
    """Vectorized `(i, j, cosine)` pairs >= threshold (fail-loud on NaN/Inf or zero-norm vectors)."""
    matrix = np.asarray(vectors, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != len(vectors) or matrix.shape[1] == 0:
        raise ValueError("wektory kandydatów nie tworzą regularnej macierzy")
    if not bool(np.all(np.isfinite(matrix))):
        raise ValueError("numpy_cosine_pairs: matrix contains NaN/Inf")
    norms = np.linalg.norm(matrix, axis=1)
    if bool(np.any(norms <= CANONICAL_CONSTANTS.numerical_eps)):
        raise ValueError("numpy_cosine_pairs: degenerate zero-norm vector")
    unit = matrix / norms[:, None]
    if HAS_SIMSIMD and _simsimd is not None and len(vectors) > 1:
        unit_f32 = unit.astype(np.float32)
        dists = np.asarray(_simsimd.cdist(unit_f32, unit_f32, metric="cos"))
        sim_matrix = 1.0 - dists
    else:
        sim_matrix = unit @ unit.T
    iu, ju = np.triu_indices(len(vectors), k=1)
    vals = sim_matrix[iu, ju]
    keep = vals >= threshold
    return [(int(i), int(j), float(v)) for i, j, v in zip(iu[keep], ju[keep], vals[keep], strict=True)]


def connected_components_fiber_bundle(
    nodes: Sequence[str],
    pairs: Sequence[tuple[str, str, float]],
) -> list[list[str]]:
    """Fiber Bundle Clustering using native rustworkx.PyGraph connected components."""
    if not nodes or not pairs:
        return []

    fibers: dict[tuple[str, str], list[str]] = {}
    for n in nodes:
        coord = EpistemicCoordinate.from_key(n)
        fibers.setdefault((coord.entity_root.lower(), coord.slot.lower()), []).append(n)

    clusters: list[list[str]] = []

    for _f_key, fiber_nodes in fibers.items():
        if len(fiber_nodes) < 2:
            continue

        fiber_set = set(fiber_nodes)
        fiber_edges = [(a, b) for a, b, _sim in pairs if a in fiber_set and b in fiber_set]
        if not fiber_edges:
            continue

        g = rx.PyGraph()
        node_to_idx = {n: g.add_node(n) for n in fiber_nodes}
        g.add_edges_from_no_data([(node_to_idx[a], node_to_idx[b]) for a, b in fiber_edges if a in node_to_idx and b in node_to_idx])
        native_components = rx.connected_components(g)

        for c_indices in native_components:
            if len(c_indices) < 2:
                continue
            comp = [g[idx] for idx in c_indices]
            clusters.append(sorted(comp))

    return clusters


def pick_canonical_fact(
    members: list[CandidateFact],
    precision_tensor: Any | None = None,
) -> CandidateFact:
    """Canonical member selection by Friston precision potential Lambda = Pi_channel * confidence,
    breaking ties by newer timestamp and lexicographical key."""
    if not members:
        raise ValueError("members cannot be empty")
    tensor = precision_tensor if precision_tensor is not None else BayesianPrecisionTensor()

    def _sort_key(c: CandidateFact) -> tuple[float, float, str]:
        source = str(c.metadata.get("source_type") or c.metadata.get("source") or "agent_inference")
        lambda_val = tensor.compute_lambda(source, float(c.confidence))
        return (lambda_val, float(c.timestamp), str(c.key))

    return max(members, key=_sort_key)


def compute_two_part_mdl(cluster_texts: Sequence[str], summary_text: str) -> dict[str, float]:
    """Computes two-part MDL(D) = L(M) + L(D|M) in bits vs raw compressed L(D)."""
    non_empty = [str(t or "").strip() for t in cluster_texts if str(t or "").strip()]
    n_items = len(non_empty)
    if n_items < 2 or not str(summary_text or "").strip():
        return {
            "raw_bits": 0.0,
            "model_bits": 0.0,
            "residual_bits": 0.0,
            "mdl_bits": 0.0,
            "delta_mdl_bits": 0.0,
            "bits_saved": 0.0,
        }
    raw_bits = float(sum(8 * len(zlib.compress(t.encode("utf-8"), level=6)) for t in non_empty))
    model_bits = float(8 * len(zlib.compress(str(summary_text).encode("utf-8"), level=6)))
    residual_bits = float(16 * n_items)
    mdl_bits = model_bits + residual_bits
    delta_mdl = mdl_bits - raw_bits
    return {
        "raw_bits": raw_bits,
        "model_bits": model_bits,
        "residual_bits": residual_bits,
        "mdl_bits": mdl_bits,
        "delta_mdl_bits": delta_mdl,
        "bits_saved": float(max(0.0, -delta_mdl)),
    }


def verify_schema_query_mi(
    member_vectors: np.ndarray,
    schema_vector: np.ndarray,
    min_retention: float = 0.70,
) -> dict[str, float]:
    """Verifies mutual-information retention I(schema; query) >= min_retention across clustered instances."""
    m_arr = np.asarray(member_vectors, dtype=np.float64)
    s_vec = np.asarray(schema_vector, dtype=np.float64).reshape(-1)
    if m_arr.ndim != 2 or m_arr.shape[0] < 2 or s_vec.size != m_arr.shape[1]:
        return {"mi_nats": 0.0, "mean_cos": 1.0, "retention": 1.0, "passed": True}
    eps = float(np.finfo(np.float64).eps)
    m_norms = np.linalg.norm(m_arr, axis=1, keepdims=True)
    m_unit = np.divide(m_arr, np.maximum(m_norms, eps))
    s_norm = float(np.linalg.norm(s_vec))
    if s_norm <= eps:
        return {"mi_nats": 0.0, "mean_cos": 0.0, "retention": 0.0, "passed": False}
    s_unit = s_vec / s_norm
    cos_vals = np.clip(m_unit @ s_unit, -1.0, 1.0)
    mean_cos = float(np.mean(cos_vals))
    centroid = np.mean(m_unit, axis=0)
    c_norm = float(np.linalg.norm(centroid))
    centroid_cos = float(np.mean(np.clip(m_unit @ (centroid / max(c_norm, eps)), -1.0, 1.0))) if c_norm > eps else mean_cos
    denom_floor = max(eps, float(min_retention) * 0.5)
    retention = float(min(1.0, max(0.0, mean_cos / max(denom_floor, centroid_cos))))
    mi_nats = float(-0.5 * math.log(max(1e-6, 1.0 - min(0.9999, max(0.0, mean_cos) ** 2))))
    passed = bool(mean_cos >= float(min_retention) and retention >= float(min_retention))
    return {
        "mi_nats": round(mi_nats, 6),
        "mean_cos": round(mean_cos, 6),
        "retention": round(retention, 6),
        "passed": passed,
    }


