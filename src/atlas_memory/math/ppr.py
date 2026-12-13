"""Ring 1 (math): HippoRAG 2 Personalized PageRank & Tunneled Seed Selector."""
from __future__ import annotations

import math
import re
import threading
import time
import zlib
from collections import OrderedDict, deque
from collections.abc import Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, TypedDict

import ahocorasick
import numpy as np
import rustworkx as rx
from rapidfuzz import distance as _rf_distance
from rapidfuzz import process as _rf_process

from atlas_memory.math.inference import BayesianPrecisionTensor
from atlas_memory.spec.bus import CausalEdge
from atlas_memory.spec.constants import CANONICAL_CONSTANTS
from atlas_memory.spec.errors import HippoRAGPPRUnavailable, InvariantViolation
from atlas_memory.spec.models import MISSING_CONFIDENCE_DEFAULT, first_non_none, metrics, resolve_confidence, resolve_score
from atlas_memory.spec.paths import get_config
from atlas_memory.spec.protocols import get_encoder_provider
from atlas_memory.spec.text import PPR_META_STOPSTEMS, PPR_META_STOPWORDS, LanguageAssetManager, is_valid_graph_entity, normalize_token
from atlas_memory.spec.text import prime_pos_batch as _prime_pos_batch

"""V204 (HippoRAG 2 Seed Selection & Graph Anchoring): Extracted query tokenization,
triple indexing, 2-hop seed expansion, and Friston tunnel masking.
"""





_AHO_READY = True
_RAPIDFUZZ_READY = True
_MORPH_READY = True
PPR_BETA_TUNNEL_DEFAULT: float = 0.10

_IDENT_SPLIT_RE = re.compile(r"[A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż0-9]{2,}")
_TOKEN_CHAR_RE = re.compile(r"[A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż0-9]")

_PPR_STOP_SET: frozenset[str] | None = None
_LAST_PPR_ERROR: str = ""

def _ppr_stop_set() -> frozenset[str]:
    """V220 W2: memoized PL+meta stopwords — dawniej unia setowa liczona per token."""
    global _PPR_STOP_SET, _LAST_PPR_ERROR
    if _PPR_STOP_SET is None:
        try:
            _PPR_STOP_SET = frozenset(
                (LanguageAssetManager.get_instance().get_stopwords("pl") | PPR_META_STOPWORDS) - {"other"}
            )
        except (AttributeError, KeyError, TypeError, OSError) as exc:
            _LAST_PPR_ERROR = str(exc)
            _PPR_STOP_SET = frozenset(PPR_META_STOPWORDS)
    return _PPR_STOP_SET

def _aho_token_hits(automaton: Any, padded: str) -> set[str]:
    """V220 W2: trafienia whole-token przez automat Aho-Corasick (granica = nieznak tokenu)."""
    hits: set[str] = set()
    n = len(padded)
    for _end, key in automaton.iter(padded):
        end = _end + 1
        start = end - len(key)
        before_ok = start <= 0 or not _TOKEN_CHAR_RE.fullmatch(padded[start - 1])
        after_ok = end >= n or not _TOKEN_CHAR_RE.fullmatch(padded[end])
        if before_ok and after_ok:
            hits.add(key)
    return hits

def _rapidfuzz_stem_extension(needles: AbstractSet[str], corpus: Sequence[str]) -> set[str]:
    """V220 W2: rapidfuzz.process.cdist(Levenshtein, score_cutoff=1) dla tokenów bez
    trafienia dokładnego. Tokeny czyczysto liczbowe (ID encji) NIE fuzzują — tożsamość
    ``entity_13`` vs ``entity_10`` musi pozostać co do znaku."""
    if not _RAPIDFUZZ_READY or not needles or not corpus:
        return set()
    alpha = [t for t in needles if len(t) >= 4 and any(ch.isalpha() for ch in t)]
    if not alpha:
        return set()
    try:
        matrix = _rf_process.cdist(
            alpha,
            list(corpus),
            scorer=_rf_distance.Levenshtein.distance,
            score_cutoff=1,
            workers=1)
        out: set[str] = set()
        corpus_list = list(corpus)
        for row in matrix:
            for j in np.flatnonzero(row <= 1):
                out.add(str(corpus_list[int(j)]))
        return out
    except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
  # pragma: no cover - fuzz jest dodatnim recall boostem
        global _LAST_PPR_ERROR
        _LAST_PPR_ERROR = str(exc)
        return set()

def is_recognition_memory_enabled(explicit_flag: bool | None = None) -> bool:
    """Runtime flag `ATLAS_HIPPORAG_RM` resolved via canonical AtlasConfig."""
    if explicit_flag is not None:
        return bool(explicit_flag)
    return get_config().hipporag_rm_enabled

@lru_cache(maxsize=65536)
def _tokenize_and_stem(text: str) -> tuple[frozenset[str], frozenset[str]]:
    """Fast word-cached stemmer with stopword & meta-verb filtering so generic framing words never become graph seeds."""
    clean = str(text or "").strip()
    if not clean:
        return frozenset(), frozenset()
    low = clean.lower()
    stop_set = _ppr_stop_set()
    parts = [
        m.group(0) for m in _IDENT_SPLIT_RE.finditer(low)
        if m.group(0) not in stop_set and (len(m.group(0)) >= 3 or any(ch.isdigit() for ch in m.group(0)))
    ]
    surface = set(parts)
    if " " not in low and ("_" in low or ":" in low or any(ch.isdigit() for ch in low)) and low not in stop_set:
        surface.add(low)
    stems = set()
    # V273 T1 (F-112/F-113): lematy Morfeusza zamiast heurystycznego pnia — nasiona PPR
    # muszą pochodzić z tego samego normalizera co indeks grafu (OpenIE).
    for p in parts:
        if p.isdigit():
            st = p
        else:
            st = normalize_token(p) or p
        if st not in PPR_META_STOPSTEMS and st not in stop_set:
            stems.add(st)
    stems |= surface
    return frozenset(surface), frozenset(stems)

def _is_meta_entity(ent_str: str) -> bool:
    """V217 W2: meta-węzeł (przestrzeń reguł/hub infrastruktury) — waga ziarna -70%."""
    low = str(ent_str or "").strip().lower()
    return low.startswith(("rule:", "policy:", "meta:", "atlas", "hermes:", "system:"))

def seed_weight_by_degree(match: float, degree: Any, *, meta: bool = False) -> float:
    """V217 W2: inverse-degree IDF — waga ziarna PPR = match / ln(2 + deg). Hub (deg > 50) jest dodatkowo tłumiony (x0.35); wezly meta (przestrzenie"""
    deg_f = max(0.0, float(degree if degree is not None else 0))
    w = float(match) / math.log(2.0 + deg_f)
    if deg_f > 50.0:
        w *= float(CANONICAL_CONSTANTS.epistemic_gain_trigger)
    if meta:
        w *= 0.30
    return w

def compute_graph_scaled_ppr_budget(num_nodes: int) -> float:
    """V315: Graph-scaled PPR budget in ms: 12.0ms for N < 2000, 2.5 * log2(N) for N >= 2000."""
    n = max(2, int(num_nodes))
    if n < 2000:
        return 12.0
    return float(max(12.0, 2.5 * math.log2(float(n))))


def adaptive_ppr_budget(
    n_nodes: int,
    n_edges: int,
    tau_base: float | None = None,
    gamma: float | None = None,
    floor_ms: float | None = None) -> float:
    """V151.4 (WEKTOR II) + V291: adaptacyjny budżet PPR z podłogą 6.0 ms dla grafów >= 1k/2k."""
    cfg = get_config()
    base = float(cfg.ppr_tau_base if tau_base is None else tau_base)
    g = float(cfg.ppr_gamma if gamma is None else gamma)
    floor = float(cfg.ppr_budget_floor_ms) if floor_ms is None else float(floor_ms)
    if floor_ms is None and (int(n_nodes) >= 1000 or int(n_edges) >= 2000):
        floor = max(floor, 6.0)
        scale = max(1, int(n_nodes) + int(n_edges))
        adaptive = base + max(g, 0.65) * math.log(float(scale))
        return min(12.0, max(floor, adaptive))
    scale = max(1, int(n_nodes) + int(n_edges))
    adaptive = base + g * math.log(float(scale))
    return min(25.0, max(floor, adaptive))

_AXIOM_ENC_CACHE_MAX: int = 512
_AXIOM_ENC_CACHE: OrderedDict[str, np.ndarray | None] = OrderedDict()

class DirectionalFristonTunnel:
    """Filar III-2 (V153): Bi-procesualny rzut kierunkowy sterowany precyzją Fristona w HippoRAG 2."""
    def __init__(
        self,
        encoder: Any | None = None,
        precision_tensor: Any | None = None,
        theta_base: float | None = None,
        tau: float = 0.08) -> None:
        self.encoder = encoder
        self.theta_base = float(get_config().axiom_theta_min if theta_base is None else theta_base)
        self.tau = float(tau)
        self.precision_tensor = precision_tensor if precision_tensor is not None else BayesianPrecisionTensor()
        self._last_error: str = ""
    def _get_encoder(self) -> Any | None:
        if self.encoder is None:
            try:
                enc_prov = get_encoder_provider()
                be_fn = enc_prov.get("load_vector_backend")
                bd_fn = enc_prov.get("build_encoder")
                self.encoder = bd_fn(be_fn()) if (callable(be_fn) and callable(bd_fn)) else None
            except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
                self._last_error = str(exc)
        return self.encoder
    def encode(self, text: str) -> np.ndarray | None:
        clean = str(text or "").strip()
        if not clean:
            return None
        if clean in _AXIOM_ENC_CACHE:
            _AXIOM_ENC_CACHE.move_to_end(clean)
            return _AXIOM_ENC_CACHE[clean]
        enc = self._get_encoder()
        if enc is not None and hasattr(enc, "encode"):
            try:
                v = enc.encode(clean)
                if v is not None:
                    arr = np.asarray(v, dtype=np.float64)
                    arr = arr[0] if arr.ndim == 2 and arr.shape[0] > 0 else arr.reshape(-1)
                    norm = float(np.linalg.norm(arr))
                    res = arr / norm if norm > 1e-9 else arr
                    _AXIOM_ENC_CACHE[clean] = res
                    if len(_AXIOM_ENC_CACHE) > _AXIOM_ENC_CACHE_MAX:
                        _AXIOM_ENC_CACHE.popitem(last=False)
                    return res
            except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
                self._last_error = str(exc)
        return None
    def compute_tunnel_conductance(
        self,
        query: str,
        axiom_names: Sequence[str],
        axiom_confidences: Sequence[float] | None = None,
        axiom_channels: Sequence[str] | None = None,
        query_vector: Any | None = None) -> np.ndarray:
        n = len(axiom_names)
        if n == 0:
            return np.zeros(0, dtype=np.float64)
        confs = list(axiom_confidences) if axiom_confidences is not None else [1.0] * n
        channels = list(axiom_channels) if axiom_channels is not None else ["user_explicit"] * n
        if query_vector is not None:
            e_q = np.asarray(query_vector, dtype=np.float64).reshape(-1)
            norm = np.linalg.norm(e_q)
            e_q = e_q / norm if norm > 1e-9 else e_q
        else:
            e_q = self.encode(query)
        conductances = np.zeros(n, dtype=np.float64)
        for i, name in enumerate(axiom_names):
            lambda_r = self.precision_tensor.compute_lambda(channels[i] if i < len(channels) else "user_explicit", confs[i] if i < len(confs) else 1.0)
            e_name = self.encode(str(name or ""))
            cos_sim: float | None = float(np.dot(e_q, e_name)) if (e_q is not None and e_name is not None) else None
            if cos_sim is None:
                qw, qs = _tokenize_and_stem(query or "")
                aw, a_s = _tokenize_and_stem(str(name or ""))
                qt, at = (qw | qs), (aw | a_s)
                cos_sim = float(len(qt & at)) / float(len(qt | at)) if (qt and (qt | at)) else 0.0
            if cos_sim >= self.theta_base:
                conductances[i] = (1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, (cos_sim - self.theta_base) / self.tau))))) * lambda_r
        return conductances

def compute_axiom_tunnel_mask(
    query: str,
    axiom_node_names: list[str],
    theta_min: float | None = None,
    query_vector: Any | None = None) -> list[float]:
    """V153 (FILAR III-2): Maska ugruntowania tunelowania aksjomatów Fristona."""
    theta = float(get_config().axiom_theta_min if theta_min is None else theta_min)
    tunnel = DirectionalFristonTunnel(theta_base=theta)
    conductances = tunnel.compute_tunnel_conductance(query, axiom_node_names, query_vector=query_vector)
    return [1.0 if c > 0.0 else 0.0 for c in conductances]

@dataclass(slots=True)
class _GraphTripleIndex:
    """O(E) inverted token/stem index over `nx_graph` so `score_query_to_triples` runs in <5ms."""
    sig: tuple[int, int, int]
    passage_entries: list[tuple[str, str, str, frozenset[str]]]
    stem_to_passages: dict[str, list[int]]
    edge_entries: list[
        tuple[str, str, str, float, str, str, frozenset[str], frozenset[str], frozenset[str], frozenset[str]]
    ]
    stem_to_edges: dict[str, list[int]]
    automaton: Any | None = None  # V220 W2: automat Aho-Corasick (wszystkie tokeny indeksu).
    auto_sig: tuple[int, int, int] | None = None  # V220 W2: sig ostatniego rebuildu automatu.
    auto_keys: list[str] | None = None  # V220 W2: unikalne klucze indeksu (rapidfuzz choices).
    auto_keys_set: set[str] | None = None
    pending_auto_tokens: set[str] | None = None
    passage_node_set: set[str] | None = None
    _delta_token_index: dict[str, set[int]] = field(default_factory=dict)
    def build_automaton(self) -> None:
        """V220 W2: (re)build automatu Aho-Corasick — tylko przy zmianie sig grafu."""
        if self.auto_sig == self.sig:
            return
        self.auto_sig = self.sig
        max_aho_len = 128
        keys = [tok for tok in {*self.stem_to_edges, *self.stem_to_passages} if tok and len(tok) <= max_aho_len]
        self.auto_keys = keys
        self.auto_keys_set = set(keys)
        self.pending_auto_tokens = set()
        self._delta_token_index.clear()
        if not _AHO_READY or not keys:
            self.automaton = None
            return
        auto = ahocorasick.Automaton()
        for tok in keys:
            auto.add_word(tok, tok)
        auto.make_automaton()
        self.automaton = auto

def _prime_index_lemmas(nx_graph: Any) -> None:
    """V220 W2: batched `prime_pos_batch` (jeden nlp.pipe) zamiast per-tokenowych
    wywołań spaCy w pętli budowy indeksu — zimny build 2k grafu płaci ~1× batch."""
    if not _MORPH_READY:  # pragma: no cover - morphology opcjonalna
        return
    try:
        tokens: set[str] = set()
        for node, ndata in nx_graph.nodes(data=True):
            for value in (node, ndata.get("source_key"), ndata.get("text")):
                if value:
                    tokens.update(
                        t for t in _IDENT_SPLIT_RE.findall(str(value).lower())
                        if len(t) >= 4 and any(ch.isalpha() for ch in t)
                    )
        for _u, _v, edata in nx_graph.edges(data=True):
            pred = edata.get("predicate") or edata.get("relation")
            if pred:
                tokens.update(
                    t for t in _IDENT_SPLIT_RE.findall(str(pred).lower())
                    if len(t) >= 4 and any(ch.isalpha() for ch in t)
                )
        if tokens:
            _prime_pos_batch(tokens)
    except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
  # pragma: no cover - priming to tylko optymalizacja
        global _LAST_PPR_ERROR
        _LAST_PPR_ERROR = str(exc)

def _apply_incremental_triple_updates(
    cached: _GraphTripleIndex, nx_graph: Any, pending_add: Any, sig: tuple[int, int, int]
) -> _GraphTripleIndex:
    new_tokens: set[str] = set()
    for item in list(pending_add):
        u_str, v_str = str(item[0]), str(item[1])
        edata = item[-1] if hasattr(item[-1], "get") else {}
        pred = str(edata.get("predicate") or edata.get("relation") or "related_to")
        u_node_type = nx_graph.nodes[u_str].get("type", "entity") if u_str in nx_graph.nodes else "entity"
        if pred == "CONTAINS" and u_node_type == "passage":
            skey = str(nx_graph.nodes[u_str].get("source_key") or u_str)
            triple_text = f"{skey} {v_str}"
            u_words, u_stems = _tokenize_and_stem(skey)
        else:
            triple_text = f"{u_str} {pred} {v_str}"
            u_words, u_stems = _tokenize_and_stem(u_str)
        v_words, v_stems = _tokenize_and_stem(v_str)
        p_words, p_stems = _tokenize_and_stem(pred)
        t_words = u_words | v_words | p_words
        t_stems = u_stems | v_stems | p_stems
        t_low = triple_text.lower()
        t_norm = re.sub(r"[\s_\-:/]+", "", t_low)
        conf = resolve_score(first_non_none(edata.get("confidence"), edata.get("sim"), edata.get("weight")), default=MISSING_CONFIDENCE_DEFAULT, unit_interval=True)
        e_idx = len(cached.edge_entries)
        cached.edge_entries.append((u_str, pred, v_str, conf, t_low, t_norm, u_words | u_stems, v_words | v_stems, t_words, t_stems))
        for tok in (t_words | t_stems):
            cached.stem_to_edges.setdefault(tok, []).append(e_idx)
            cached._delta_token_index.setdefault(tok, set()).add(e_idx)
            new_tokens.add(tok)
        if u_str in nx_graph.nodes and nx_graph.nodes[u_str].get("type") == "passage":
            if cached.passage_node_set is None:
                cached.passage_node_set = {p[0] for p in cached.passage_entries}
            if u_str not in cached.passage_node_set:
                skey = str(nx_graph.nodes[u_str].get("source_key") or "")
                txt = str(nx_graph.nodes[u_str].get("text") or "")
                all_tokens = set().union(*_tokenize_and_stem(skey), *_tokenize_and_stem(txt))
                p_idx = len(cached.passage_entries)
                cached.passage_entries.append((u_str, skey, skey.lower(), frozenset(all_tokens)))
                cached.passage_node_set.add(u_str)
                for tok in all_tokens:
                    cached.stem_to_passages.setdefault(tok, []).append(p_idx)
                    new_tokens.add(tok)
    cached.sig = sig
    if cached.auto_keys_set is None:
        cached.auto_keys_set = set(cached.auto_keys or ())
    if cached.pending_auto_tokens is None:
        cached.pending_auto_tokens = set()
    unseen = new_tokens - cached.auto_keys_set
    if unseen:
        cached.pending_auto_tokens.update(unseen)
        cached.auto_keys_set.update(unseen)
        if cached.auto_keys is not None:
            cached.auto_keys.extend(unseen)
        if len(cached.pending_auto_tokens) > 256:
            cached.build_automaton()
    if hasattr(nx_graph, "clear_pending_index_deltas"):
        nx_graph.clear_pending_index_deltas()
    elif pending_add is not None:
        pending_add.clear()
    return cached

def _build_index_from_scratch(nx_graph: Any, sig: tuple[int, int, int]) -> _GraphTripleIndex:
    _prime_index_lemmas(nx_graph)
    passage_entries: list[tuple[str, str, str, frozenset[str]]] = []
    stem_to_passages: dict[str, list[int]] = {}
    for node, ndata in nx_graph.nodes(data=True):
        if ndata.get("type") == "passage":
            skey = str(ndata.get("source_key") or "")
            txt = str(ndata.get("text") or "")
            all_tokens = set().union(*_tokenize_and_stem(skey), *_tokenize_and_stem(txt))
            p_idx = len(passage_entries)
            passage_entries.append((str(node), skey, skey.lower(), frozenset(all_tokens)))
            for tok in all_tokens:
                stem_to_passages.setdefault(tok, []).append(p_idx)
    edge_entries: list[tuple[str, str, str, float, str, str, frozenset[str], frozenset[str], frozenset[str], frozenset[str]]] = []
    stem_to_edges: dict[str, list[int]] = {}
    for u, v, edata in nx_graph.edges(data=True):
        u_str, v_str = str(u), str(v)
        pred = str(edata.get("predicate") or edata.get("relation") or "related_to")
        nodes_attr = getattr(nx_graph, "nodes", {})
        has_node = (u in nodes_attr) if not callable(nodes_attr) else False
        u_node_type = nodes_attr[u].get("type", "entity") if has_node else "entity"
        if pred == "CONTAINS" and u_node_type == "passage":
            skey = str(nx_graph.nodes[u].get("source_key") or u_str)
            triple_text = f"{skey} {v_str}"
            u_words, u_stems = _tokenize_and_stem(skey)
        else:
            triple_text = f"{u_str} {pred} {v_str}"
            u_words, u_stems = _tokenize_and_stem(u_str)
        v_words, v_stems = _tokenize_and_stem(v_str)
        p_words, p_stems = _tokenize_and_stem(pred)
        t_words, t_stems = u_words | v_words | p_words, u_stems | v_stems | p_stems
        t_low = triple_text.lower()
        t_norm = re.sub(r"[\s_\-:/]+", "", t_low)
        conf = resolve_score(first_non_none(edata.get("confidence"), edata.get("sim"), edata.get("weight")), default=MISSING_CONFIDENCE_DEFAULT, unit_interval=True)
        e_idx = len(edge_entries)
        edge_entries.append((u_str, pred, v_str, conf, t_low, t_norm, u_words | u_stems, v_words | v_stems, t_words, t_stems))
        for tok in (t_words | t_stems):
            stem_to_edges.setdefault(tok, []).append(e_idx)
    built = _GraphTripleIndex(sig=sig, passage_entries=passage_entries, stem_to_passages=stem_to_passages, edge_entries=edge_entries, stem_to_edges=stem_to_edges)
    built.build_automaton()  # V220 W2: automat z WSZYSTKICH tokenów indeksu, rebuild przy zmianie sig
    try:
        nx_graph._hipporag_triple_idx = built
    except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
        global _LAST_PPR_ERROR
        _LAST_PPR_ERROR = str(exc)
    if hasattr(nx_graph, "clear_pending_index_deltas"):
        nx_graph.clear_pending_index_deltas()
    return built

def _get_or_build_triple_index(nx_graph: Any) -> _GraphTripleIndex:
    rev = int(getattr(nx_graph, "_graph_revision", 0) or getattr(nx_graph, "revision", 0) or getattr(nx_graph, "_revision", 0))
    sig = (int(nx_graph.number_of_nodes()), int(nx_graph.number_of_edges()), rev)
    cached: _GraphTripleIndex | None = getattr(nx_graph, "_hipporag_triple_idx", None)
    if cached is not None and cached.sig == sig:
        return cached
    # V228/V258: Inkrementalna aktualizacja indeksu potrójnego gdy delta < 64 krawędzie (< 0.2 ms)
    pending_add = getattr(nx_graph, "_pending_index_added_edges", None)
    if pending_add is None:
        pending_add = getattr(nx_graph, "_pending_added_edges", None)
    pending_rem = getattr(nx_graph, "_pending_index_removed_edges", None)
    if pending_rem is None:
        pending_rem = getattr(nx_graph, "_pending_removed_edges", None)
    if (
        cached is not None
        and pending_add is not None
        and (pending_rem is None or len(pending_rem) == 0)
        and len(pending_add) == 0
    ):
        cached.sig = sig
        return cached
    if (
        cached is not None
        and pending_add is not None
        and (pending_rem is None or len(pending_rem) <= 64)
        and 0 < len(pending_add) < 512
    ):
        return _apply_incremental_triple_updates(cached, nx_graph, pending_add, sig)
    return _build_index_from_scratch(nx_graph, sig)

def _score_passage_seeds(
    idx: _GraphTripleIndex, matched_tokens: set[str], q_low: str, q_stems: set[str]
) -> dict[str, float]:
    passage_seeds: dict[str, float] = {}
    cand_p_indices: set[int] = set()
    for tok in sorted((t for t in matched_tokens if t in idx.stem_to_passages), key=lambda t: len(idx.stem_to_passages[t])):
        postings = idx.stem_to_passages[tok]
        if cand_p_indices and len(postings) > 128:
            continue
        cand_p_indices.update(postings[:128])
        if len(cand_p_indices) >= 64:
            break
    if not cand_p_indices and len(idx.passage_entries) <= 250:
        cand_p_indices = set(range(len(idx.passage_entries)))
    for p_i in cand_p_indices:
        node_str, _skey, skey_low, p_all_tokens = idx.passage_entries[p_i]
        sim = 0.0
        if skey_low == q_low:
            sim = 1.0
        elif skey_low and len(q_low) >= 4 and (q_low in skey_low or (len(skey_low) >= 6 and skey_low in q_low)):
            sim = 0.85
        elif q_stems and p_all_tokens:
            overlap = len(q_stems & p_all_tokens)
            if overlap >= 2 or (overlap == 1 and len(q_stems) <= 2):
                sim = min(float(CANONICAL_CONSTANTS.importance_pin_threshold), overlap / max(1, len(q_stems)))
        if sim > 0.0:
            passage_seeds[node_str] = float(sim)
    return passage_seeds

def _score_single_edge(
    edge_tuple: Any, q_low: str, q_padded: str, q_norm: str,
    q_words: set[str], q_stems: set[str], q_all_lookup: set[str]
) -> tuple[float, bool, bool]:
    del q_norm
    u_str, pred, v_str, conf, _t_low, _t_norm, u_toks, v_toks, t_words, t_stems = edge_tuple
    u_low, v_low = u_str.lower(), v_str.lower()
    u_exact = len(u_str) >= 3 and (u_low == q_low or (len(u_low) >= 4 and f" {u_low} " in q_padded))
    v_exact = len(v_str) >= 3 and (v_low == q_low or (len(v_low) >= 4 and f" {v_low} " in q_padded))
    u_match = u_exact or bool(q_all_lookup & u_toks)
    v_match = v_exact or bool(q_all_lookup & v_toks)
    score = 0.0
    if v_low == q_low or u_low == q_low:
        score = 1.0
    elif u_exact or v_exact:
        score = float(CANONICAL_CONSTANTS.importance_pin_threshold)
    else:
        word_hits = len(q_words & t_words)
        stem_hits = len(q_stems & t_stems)
        if word_hits > 0 or stem_hits > 0:
            score = max(word_hits / max(1, len(q_words)), stem_hits / max(1, len(q_stems)))
    eff_score = round(float(score * min(1.0, max(0.0, conf))), 4) if score > 0.0 else 0.0
    return eff_score, u_match, v_match

def _score_edge_triples(
    idx: _GraphTripleIndex, matched_tokens: set[str], q_low: str,
    q_words: set[str], q_stems: set[str], q_all_lookup: set[str], q_norm: str
) -> list[tuple[str, str, str, float, bool, bool]]:
    cand_e_indices: set[int] = set()
    for tok in sorted((t for t in matched_tokens if t in idx.stem_to_edges), key=lambda t: len(idx.stem_to_edges[t])):
        postings = idx.stem_to_edges[tok]
        if cand_e_indices and len(postings) > 256:
            continue
        cand_e_indices.update(postings[:256])
        if len(cand_e_indices) >= 256:
            break
    if not cand_e_indices and len(idx.edge_entries) <= 500:
        cand_e_indices = set(range(len(idx.edge_entries)))
    q_padded = f" {q_low} "
    scored_triples: list[tuple[str, str, str, float, bool, bool]] = []
    for e_i in cand_e_indices:
        tup = idx.edge_entries[e_i]
        eff_score, u_match, v_match = _score_single_edge(tup, q_low, q_padded, q_norm, q_words, q_stems, q_all_lookup)
        if eff_score > 0.0:
            scored_triples.append((tup[0], tup[1], tup[2], eff_score, u_match, v_match))
    return scored_triples

def _select_phrase_seeds(
    selected_with_flags: list[tuple[str, str, str, float, bool, bool]], nx_graph: Any
) -> dict[str, float]:
    phrase_seeds: dict[str, float] = {}
    for u_str, pred, v_str, t_score, u_match, v_match in selected_with_flags:
        if t_score <= 0.0:
            continue
        for ent_str, matched in [(u_str, u_match), (v_str, v_match)]:
            t_ent = nx_graph.nodes[ent_str].get("type", "entity") if ent_str in nx_graph.nodes else "entity"
            if t_ent != "passage" and matched and is_valid_graph_entity(ent_str):
                deg = nx_graph.degree(ent_str) if hasattr(nx_graph, "degree") and ent_str in nx_graph else 1
                idf = seed_weight_by_degree(math.log(5.0), deg, meta=_is_meta_entity(ent_str))
                phrase_seeds[ent_str] = max(phrase_seeds.get(ent_str, 0.0), round(t_score * min(1.0, idf), 4))
        if pred not in ("SYNONYM", "CONTAINS"):
            for src_e, tgt_e, src_m, tgt_m in [(u_str, v_str, u_match, v_match), (v_str, u_str, v_match, u_match)]:
                if src_m and not tgt_m and is_valid_graph_entity(tgt_e):
                    tgt_type = nx_graph.nodes[tgt_e].get("type", "entity") if tgt_e in nx_graph.nodes else "entity"
                    if tgt_type != "passage":
                        deg_t = nx_graph.degree(tgt_e) if hasattr(nx_graph, "degree") and tgt_e in nx_graph else 1
                        idf_t = 1.0 if deg_t <= 3 else (1.0 / (1.0 + float(CANONICAL_CONSTANTS.lemma_coverage_floor) * (deg_t - 3)))
                        phrase_seeds[tgt_e] = max(phrase_seeds.get(tgt_e, 0.0), round(phrase_seeds.get(src_e, t_score) * 0.45 * idf_t, 4))
    return phrase_seeds

def score_query_to_triples(
    query: str, nx_graph: Any, top_k: int = 15, recognition_memory: bool | None = None, rm_threshold: float = 0.45,
) -> tuple[dict[str, float], dict[str, float], list[CausalEdge]]:
    """W3 & W6: Scores graph triples `(u, pred, v)` against `query` using the O(E) inverted lemma index."""
    q_clean = str(query or "").strip()
    if not q_clean or nx_graph is None:
        return {}, {}, []
    q_low = q_clean.lower()
    q_words, q_stems = _tokenize_and_stem(q_clean)
    q_all_lookup = q_words | q_stems
    q_norm = re.sub(r"[\s_\-:/]+", "", q_low)
    use_rm = is_recognition_memory_enabled(recognition_memory)
    idx = _get_or_build_triple_index(nx_graph)
    if idx.automaton is not None:
        matched_tokens = _aho_token_hits(idx.automaton, f" {q_low} ")
        matched_tokens |= _aho_token_hits(idx.automaton, f" {' '.join(sorted(q_all_lookup))} ")
        if idx.pending_auto_tokens:
            matched_tokens |= (idx.pending_auto_tokens & q_all_lookup)
        if not matched_tokens and q_all_lookup and idx.auto_keys and not (top_k <= 8 and len(idx.auto_keys) > 500):
            matched_tokens |= _rapidfuzz_stem_extension(q_all_lookup, idx.auto_keys)
    else:
        matched_tokens = q_all_lookup
    if top_k <= 8 and matched_tokens:
        long_toks = [t for t in matched_tokens if len(t) >= 4] or [t for t in matched_tokens if len(t) >= 3]
        if long_toks:
            matched_tokens = set(sorted(long_toks, key=len, reverse=True)[:5])
    passage_seeds = _score_passage_seeds(idx, matched_tokens, q_low, q_stems)
    scored_triples = _score_edge_triples(idx, matched_tokens, q_low, q_words, q_stems, q_all_lookup, q_norm)
    scored_triples.sort(key=lambda x: (x[3], x[0], x[2]), reverse=True)
    if use_rm:
        scored_triples = [t for t in scored_triples if t[3] >= rm_threshold]
    selected_with_flags = scored_triples[: min(16, max(1, top_k))]
    phrase_seeds = _select_phrase_seeds(selected_with_flags, nx_graph)
    if len(phrase_seeds) > 16:
        phrase_seeds = dict(sorted(phrase_seeds.items(), key=lambda kv: kv[1], reverse=True)[:16])
    if len(passage_seeds) > 16:
        passage_seeds = dict(sorted(passage_seeds.items(), key=lambda kv: kv[1], reverse=True)[:16])
    selected_triples = [
        CausalEdge(source=u, predicate=p, target=v, weight=max(0.0, min(1.0, float(s))))
        for (u, p, v, s, _um, _vm) in selected_with_flags
        if u and v
    ]
    return phrase_seeds, passage_seeds, selected_triples

def _bridge_passage_seeds(nx_graph: Any, passage_seeds: dict[str, float] | None) -> dict[str, float]:
    active: dict[str, float] = {}
    if not passage_seeds:
        return active
    for p_node, p_sim in passage_seeds.items():
        if float(p_sim) < 0.70:
            continue
        p_str = str(p_node)
        for fn in (getattr(nx_graph, "out_edges", None), getattr(nx_graph, "in_edges", None)):
            if not callable(fn):
                continue
            try:
                for u, v, data in fn(p_str, data=True):
                    nbr = v if str(u) == p_str else u
                    rel = str((data or {}).get("relation") or (data or {}).get("type") or (data or {}).get("predicate") or "RELATED").upper()
                    if rel == "CONTAINS" and not str(nbr).startswith("passage:"):
                        active[str(nbr)] = max(active.get(str(nbr), 0.0), float(p_sim) * 0.85)
            except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
                global _LAST_PPR_ERROR
                _LAST_PPR_ERROR = str(exc)
    return active

def _iter_neighbors(nx_graph: Any, node: str) -> list[tuple[str, str, float]]:
    out = []
    for fn in (getattr(nx_graph, "out_edges", None), getattr(nx_graph, "in_edges", None)):
        if callable(fn):
            try:
                for u, v, d in fn(node, data=True):
                    nbr = str(v if str(u) == str(node) else u)
                    rel = str((d or {}).get("relation") or (d or {}).get("type") or (d or {}).get("predicate") or "RELATED").upper()
                    w = resolve_score(first_non_none((d or {}).get("weight"), (d or {}).get("confidence")), default=1.0)
                    out.append((nbr, rel, max(0.05, min(1.0, w))))
            except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
                global _LAST_PPR_ERROR
                _LAST_PPR_ERROR = str(exc)
    return out

def expand_associative_seeds_2hop(
    nx_graph: Any,
    phrase_seeds: dict[str, float],
    passage_seeds: dict[str, float] | None = None,
    max_expanded: int = 24) -> dict[str, float]:
    """V109 Pillar 2 / v145.0: 2-Hop Associative Seed Expansion with Bidirectional Passage Bridging."""
    if nx_graph is None:
        return dict(phrase_seeds or {})
    active_phrase_seeds: dict[str, float] = dict(phrase_seeds or {})
    if not active_phrase_seeds and passage_seeds:
        active_phrase_seeds = _bridge_passage_seeds(nx_graph, passage_seeds)
    if not active_phrase_seeds:
        return {}
    expanded: dict[str, float] = dict(active_phrase_seeds)
    curr_cands = dict(active_phrase_seeds)
    for hop_idx, (base_mult, max_cap) in enumerate([(0.42, float(CANONICAL_CONSTANTS.importance_pin_threshold)), (0.45, 0.85)]):
        next_cands: dict[str, float] = {}
        for s_node, s_w in sorted(curr_cands.items(), key=lambda x: (-x[1], x[0]))[:16]:
            if s_w <= 0.0:
                continue
            for nbr, rel, edge_w in _iter_neighbors(nx_graph, s_node):
                if nbr == s_node or rel == "SUPERSEDED_BY" or (hop_idx == 1 and nbr in active_phrase_seeds):
                    continue
                deg_nbr = nx_graph.degree(nbr) if hasattr(nx_graph, "degree") and nbr in nx_graph else 1
                w_damped = edge_w * (1.0 / math.sqrt(max(1.0, deg_nbr / 8.0)))
                reg_boost = (1.25 if hop_idx == 0 else 1.35) if (rel == "REGULATES" or nbr.lower().startswith(("rule:", "constraint:"))) else 1.0
                syn_boost = 1.15 if rel in ("SYNONYM", "CONTAINS", "REGULATES") else 1.0
                w = float(s_w) * base_mult * w_damped * reg_boost * syn_boost
                if w > next_cands.get(nbr, 0.0):
                    next_cands[nbr] = min(max_cap, w)
        for k, v in sorted(next_cands.items(), key=lambda x: (-x[1], x[0])):
            if str(k).startswith("passage:"):
                continue
            if k not in expanded or v > expanded[k]:
                expanded[k] = round(float(v), 6)
                if len(expanded) - len(phrase_seeds) >= max_expanded:
                    break
        curr_cands = next_cands
    return expanded

"""W3, W4 & W6 (HippoRAG 2): O(E) Personalized PageRank, Query-to-Triple Seeding & Telemetry."""


def _on_ppr_metric_inc(name: str, amount: int) -> None:
    if name in ("hipporag_error", "hipporag_ppr_error", "ladybug_write_error"):
        record_hipporag_error(int(amount))

metrics.on_inc_hook = _on_ppr_metric_inc

_HYBRID_CHANNELS_LOG: dict[str, deque[str]] = {}
_HYBRID_CHANNELS_LOG_MAX: int = 32
_HYBRID_KNOWN_CHANNELS: frozenset = frozenset({"kv", "vector_dense", "hot_ppr", "graph_ppr", "graph"})
_SEED_HIT_HISTORY: deque[float] = deque(maxlen=100)
_HIPPORAG_ERROR_COUNT: int = 0
_PPR_TELEMETRY_LOCK = threading.Lock()

def record_channel_query(channel: str, query_id: str) -> None:
    """Records `query_id` in the 20-element ring buffer for `channel`. V118 channel cap: unknown (dynamic) channels are bounded at"""
    ch = str(channel or "").strip()
    qid = str(query_id or "").strip()
    if not ch or not qid:
        return
    with _PPR_TELEMETRY_LOCK:
        buf = _HYBRID_CHANNELS_LOG.get(ch)
        if buf is None:
            if ch not in _HYBRID_KNOWN_CHANNELS:
                dyn = [k for k in _HYBRID_CHANNELS_LOG if k not in _HYBRID_KNOWN_CHANNELS]
                while len(dyn) >= _HYBRID_CHANNELS_LOG_MAX:
                    _HYBRID_CHANNELS_LOG.pop(dyn.pop(0), None)
            buf = deque(maxlen=20)
            _HYBRID_CHANNELS_LOG[ch] = buf
        if not buf or buf[-1] != qid:
            buf.append(qid)

def record_seed_hit(ratio: float) -> None:
    """Records query seed-hit ratio in the 100-query rolling window."""
    with _PPR_TELEMETRY_LOCK:
        _SEED_HIT_HISTORY.append(max(0.0, min(1.0, float(ratio))))

def record_hipporag_error(inc: int = 1) -> int:
    """Increments the `hipporag_error` counter (FIX-2)."""
    global _HIPPORAG_ERROR_COUNT
    with _PPR_TELEMETRY_LOCK:
        _HIPPORAG_ERROR_COUNT += int(inc)
        return _HIPPORAG_ERROR_COUNT

def get_ppr_backend(explicit_backend: str | None = None) -> str:
    """Returns active PPR backend (`'igraph'` or `'numpy'`)."""
    raw = (explicit_backend or get_config().ppr_backend).strip().lower()
    return "numpy" if raw == "numpy" else "igraph"

def compute_dual_node_coverage(graph_store: Any | None = None) -> float:
    """Computes fraction of Passage nodes possessing at least one CONTAINS edge (`0.0` before migration, `1.0` when fully covered)."""
    if graph_store is None:
        return 0.0
    cov_fn = getattr(graph_store, "get_dual_node_coverage", None)
    if callable(cov_fn):
        return float(cov_fn())
    nx_g = getattr(graph_store, "nx_graph", graph_store)
    if nx_g is None or not hasattr(nx_g, "nodes"):
        return 0.0
    passage_nodes = [
        n for n, d in nx_g.nodes(data=True) if d and d.get("type") == "passage"
    ]
    if not passage_nodes:
        return 0.0
    with_contains = 0
    for p_node in passage_nodes:
        has_c = False
        for _, _, edata in nx_g.edges(p_node, data=True):
            if edata and edata.get("predicate") == "CONTAINS":
                has_c = True
                break
        if has_c:
            with_contains += 1
    return round(float(with_contains) / float(len(passage_nodes)), 4)

class HippoRagTelemetrySnapshot(TypedDict):
    """Typed HippoRAG 2 PPR telemetry snapshot for runtime stats."""

    hybrid_channels_log: dict[str, list[str]]
    seed_hit_ratio: float
    ppr_backend: str
    hipporag_error: int
    dual_node_coverage: float


class PPRCandidateRecord(TypedDict, total=False):
    """Typed graph PPR retrieval candidate row."""

    key: str
    value: str
    score: float
    confidence: float
    source: str
    backend: str
    entity: str
    metadata: dict[str, str | float | int | bool | None]


def get_hipporag_telemetry(graph_store: Any | None = None) -> HippoRagTelemetrySnapshot:
    """Returns V104.5 telemetry snapshot for `get_stats` (`hybrid_channels_log`, `seed_hit_ratio`, `ppr_backend`, `hipporag_error`, `dual_node_coverage`)."""
    enabled = is_hipporag_enabled()
    with _PPR_TELEMETRY_LOCK:
        channels_snapshot: dict[str, list[str]] = {
            ch: list(buf)
            for ch, buf in _HYBRID_CHANNELS_LOG.items()
            if len(buf) > 0 and (enabled or ch != "graph_ppr")
        }
        if enabled and "graph_ppr" not in channels_snapshot:
            channels_snapshot["graph_ppr"] = list(_HYBRID_CHANNELS_LOG.get("graph_ppr", []))
        seed_ratio = (
            round(float(sum(_SEED_HIT_HISTORY) / len(_SEED_HIT_HISTORY)), 4)
            if len(_SEED_HIT_HISTORY) > 0
            else 0.0
        )
        err_cnt = int(_HIPPORAG_ERROR_COUNT)
    return {
        "hybrid_channels_log": channels_snapshot,
        "seed_hit_ratio": seed_ratio,
        "ppr_backend": get_ppr_backend(),
        "hipporag_error": err_cnt,
        "dual_node_coverage": compute_dual_node_coverage(graph_store),
    }
@dataclass(frozen=True, slots=True)
class PPRResult:
    """Output of a HippoRAG 2 PPR execution on the dual-node graph."""

    candidates: list[dict[str, Any]]
    node_scores: dict[str, float]
    seed_nodes: dict[str, float]
    iterations: int
    latency_ms: float
    deterministic_seed: int
    seed_hit_ratio: float = 0.0
    backend: str = "igraph"
    # V163.1: budżet przekroczony => wynik przybliżony zamiast twardego wyjątku
    # (status ze struktury kontraktu, nie z zgadywania konsumenta)
    degraded: bool = False
    degrade_reason: str = ""

def is_hipporag_enabled(explicit_flag: bool | None = None) -> bool:
    """Runtime flag `ATLAS_HIPPORAG` resolved via canonical AtlasConfig."""
    if explicit_flag is not None:
        return bool(explicit_flag)
    return get_config().hipporag_enabled

def try_incremental_graph_update(
    ppr_engine: Any,
    nx_graph: Any,
    sig: tuple[int, int, int, float, float],
    revision: int,
) -> bool:
    """Incrementally updates ppr_engine's cached rustworkx graph when delta < 64 edges."""
    if ppr_engine._cached_ig_graph is None or not ppr_engine._cached_node_to_idx:
        return False

    pending_add = getattr(nx_graph, "_pending_ppr_added_edges", None)
    if pending_add is None:
        pending_add = getattr(nx_graph, "_pending_added_edges", None)
    pending_rem = getattr(nx_graph, "_pending_ppr_removed_edges", None)
    if pending_rem is None:
        pending_rem = getattr(nx_graph, "_pending_removed_edges", None)
    if pending_add is None or pending_rem is None:
        return False
    if len(pending_rem) > 0 or not (0 < len(pending_add) < 512):
        return False

    with ppr_engine._build_lock:
        new_nodes: list[str] = []
        for item in pending_add:
            u_s, v_s = str(item[0]), str(item[1])
            if u_s not in ppr_engine._cached_node_to_idx and u_s not in new_nodes:
                new_nodes.append(u_s)
            if v_s not in ppr_engine._cached_node_to_idx and v_s not in new_nodes:
                new_nodes.append(v_s)

        rx_graph = ppr_engine._cached_ig_graph
        added_rule_node = False
        if new_nodes:
            start_idx = len(ppr_engine._cached_nodes)
            new_mask = np.ones(len(new_nodes), dtype=bool)
            existing_passages = getattr(ppr_engine, "_cached_passage_set", None)
            if existing_passages is None:
                existing_passages = {item[3] for item in ppr_engine._cached_passage_indices}
                ppr_engine._cached_passage_set = existing_passages
            for k_n, n_name in enumerate(new_nodes):
                low_name = str(n_name).lower()
                if low_name.startswith(("rule:", "user_rule:", "user:rule:", "preference:", "constraint:")) or ":rule:" in low_name:
                    added_rule_node = True
                idx_val = len(ppr_engine._cached_nodes)
                ppr_engine._cached_nodes.append(n_name)
                ppr_engine._cached_node_to_idx[n_name] = idx_val
                ndata = nx_graph.nodes[n_name] if n_name in nx_graph.nodes else {}
                if ndata.get("type") == "passage":
                    new_mask[k_n] = False
                    if n_name not in existing_passages:
                        ppr_engine._cached_passage_indices.append((
                            idx_val,
                            str(ndata.get("source_key") or n_name),
                            str(ndata.get("text") or ""),
                            n_name,
                            ndata.get("session_id"),
                        ))
                        existing_passages.add(n_name)
            if ppr_engine._cached_entity_mask.size == start_idx:
                ppr_engine._cached_entity_mask = np.concatenate([ppr_engine._cached_entity_mask, new_mask])
            else:
                full_mask = np.ones(len(ppr_engine._cached_nodes), dtype=bool)
                for idx_p, _, _, _, _ in ppr_engine._cached_passage_indices:
                    if 0 <= idx_p < len(full_mask):
                        full_mask[idx_p] = False
                ppr_engine._cached_entity_mask = full_mask
            rx_graph.add_nodes_from(list(range(start_idx, start_idx + len(new_nodes))))

        updated_edges: dict[tuple[int, int], float] = {}
        for item in list(pending_add):
            u_s, v_s = str(item[0]), str(item[1])
            edata = item[-1] if hasattr(item[-1], "get") else {}
            if u_s == v_s:
                continue
            i = ppr_engine._cached_node_to_idx.get(u_s)
            j = ppr_engine._cached_node_to_idx.get(v_s)
            if i is None or j is None:
                continue

            pred = str(edata.get("predicate") or "RELATION")
            if pred == "CONTAINS":
                if ppr_engine.contains_weight > 0.0:
                    w = resolve_score(edata.get("weight"), default=1.0) * ppr_engine.contains_weight
                    w_fwd = CANONICAL_CONSTANTS.quarter_weight * w
                    if w_fwd > ppr_engine._cached_edge_weights.get((i, j), 0.0):
                        ppr_engine._cached_edge_weights[(i, j)] = w_fwd
                        updated_edges[(i, j)] = max(updated_edges.get((i, j), 0.0), w_fwd)
                    if w > ppr_engine._cached_edge_weights.get((j, i), 0.0):
                        ppr_engine._cached_edge_weights[(j, i)] = w
                        updated_edges[(j, i)] = max(updated_edges.get((j, i), 0.0), w)
            elif pred == "SYNONYM":
                if ppr_engine.synonym_weight > 0.0:
                    sim_val = resolve_score(first_non_none(edata.get("sim"), edata.get("confidence")), default=0.85, unit_interval=True)
                    w = sim_val * ppr_engine.synonym_weight
                    if w > ppr_engine._cached_edge_weights.get((i, j), 0.0):
                        ppr_engine._cached_edge_weights[(i, j)] = w
                        updated_edges[(i, j)] = max(updated_edges.get((i, j), 0.0), w)
                    if w > ppr_engine._cached_edge_weights.get((j, i), 0.0):
                        ppr_engine._cached_edge_weights[(j, i)] = w
                        updated_edges[(j, i)] = max(updated_edges.get((j, i), 0.0), w)
            else:
                conf = resolve_confidence(edata.get("confidence"), default=MISSING_CONFIDENCE_DEFAULT)
                deg_u = max(1, nx_graph.degree(u_s)) if hasattr(nx_graph, "degree") and u_s in nx_graph else 1
                deg_v = max(1, nx_graph.degree(v_s)) if hasattr(nx_graph, "degree") and v_s in nx_graph else 1
                laplace_w = conf / math.sqrt(float(deg_u * deg_v))
                u_nd = nx_graph.nodes[u_s] if u_s in nx_graph.nodes else {}
                v_nd = nx_graph.nodes[v_s] if v_s in nx_graph.nodes else {}
                sev_uv = max(
                    float(u_nd.get("cpof_severity", 0.0) or 0.0) if u_nd else 0.0,
                    float(v_nd.get("cpof_severity", 0.0) or 0.0) if v_nd else 0.0,
                    float(edata.get("cpof_severity", 0.0) or 0.0),
                )
                if sev_uv > 0.0:
                    laplace_w *= max(0.15, 1.0 - 0.75 * sev_uv)
                rev_w = 0.5 * laplace_w
                if laplace_w > ppr_engine._cached_edge_weights.get((i, j), 0.0):
                    ppr_engine._cached_edge_weights[(i, j)] = laplace_w
                    updated_edges[(i, j)] = max(updated_edges.get((i, j), 0.0), laplace_w)
                if rev_w > ppr_engine._cached_edge_weights.get((j, i), 0.0):
                    ppr_engine._cached_edge_weights[(j, i)] = rev_w
                    updated_edges[(j, i)] = max(updated_edges.get((j, i), 0.0), rev_w)
                ppr_engine._cached_entity_rel_edges.append((i, u_s, pred, v_s, conf, edata.get("session_id")))

        if updated_edges:
            for u_i, v_i in updated_edges:
                while rx_graph.has_edge(u_i, v_i):
                    rx_graph.remove_edge(u_i, v_i)
            rx_graph.add_edges_from([(u_i, v_i, float(w_e)) for (u_i, v_i), w_e in updated_edges.items()])
        if added_rule_node:
            ppr_engine._cached_axiom_rev = None

        ppr_engine._cached_ig_graph = rx_graph
        ppr_engine._cached_rx_graph = rx_graph
        ppr_engine._cached_sig = sig
        ppr_engine._built_revision = revision
        if hasattr(nx_graph, "clear_pending_ppr_deltas"):
            nx_graph.clear_pending_ppr_deltas()
        elif hasattr(nx_graph, "clear_pending_edge_deltas"):
            nx_graph.clear_pending_edge_deltas()
        else:
            pending_add.clear()
            pending_rem.clear()
        return True

PPR_DAMPING_DEFAULT: float = 0.85
PPR_MAX_ITER_DEFAULT: int = 10
PPR_TOL_DEFAULT: float = 1e-6
PASSAGE_SEED_WEIGHT_DEFAULT: float = 0.05
SYNONYM_WEIGHT_DEFAULT: float = 1.0
CONTAINS_WEIGHT_DEFAULT: float = 1.0

class HippoRAG2PPR:
    """W4: O(E) Personalized PageRank engine over LadybugDB Dual-Node Graph (`rustworkx` primary + `numpy` parity backend)."""
    def __init__(
        self,
        damping: float = PPR_DAMPING_DEFAULT,
        max_iter: int = PPR_MAX_ITER_DEFAULT,
        tol: float = PPR_TOL_DEFAULT,
        passage_seed_weight: float = PASSAGE_SEED_WEIGHT_DEFAULT,
        synonym_weight: float = SYNONYM_WEIGHT_DEFAULT,
        contains_weight: float = CONTAINS_WEIGHT_DEFAULT,
        backend: str | None = None,
        graph_store: Any | None = None,
        **kwargs: Any,
    ) -> None:
        self.damping = float(damping)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.passage_seed_weight = float(passage_seed_weight)
        self.synonym_weight = float(synonym_weight)
        self.contains_weight = float(contains_weight)
        self.backend = backend
        self.graph_store = graph_store
        self._cached_sig: tuple[int, int, int, float, float] | None = None
        self._cached_nodes: list[str] = []
        self._cached_node_to_idx: dict[str, int] = {}
        self._cached_edge_weights: dict[tuple[int, int], float] = {}
        self._cached_ig_graph: Any | None = None
        self._cached_passage_indices: list[tuple[int, str, str, str, str | None]] = []
        self._cached_entity_mask: np.ndarray = np.zeros(0, dtype=bool)
        self._cached_entity_rel_edges: list[tuple[int, str, str, str, float, str | None]] = []
        self._built_revision: int = -1
        self._build_lock = threading.Lock()
        self._cached_triple_idx: Any | None = None
        self._cached_axiom_rev: int | None = None
        self._cached_axiom_indices: list[int] = []
    def _extract_cpof_severities(self, nx_graph: Any, graph_store: Any, nodes: list[str]) -> dict[str, float]:
        cpof_severities: dict[str, float] = {}
        for node_name in nodes:
            nd = nx_graph.nodes[node_name] if node_name in nx_graph else {}
            if nd and nd.get("cpof_severity") is not None:
                cpof_severities[node_name] = max(0.0, min(1.0, float(nd["cpof_severity"])))
            elif nx_graph.has_node(node_name):
                for _u, _v, ed_cp in (nx_graph.out_edges(node_name, data=True) if hasattr(nx_graph, "out_edges") else ()):
                    if ed_cp and ed_cp.get("predicate") == "CPOF_BOTTLENECK":
                        cpof_severities[node_name] = max(cpof_severities.get(node_name, 0.0), resolve_confidence(ed_cp.get("confidence"), default=0.5))
        detect_fn = getattr(graph_store, "detect_cpof", None)
        if callable(detect_fn):
            for node_name in nodes[:64]:  # Non-vector slice: cap CPoF node batch
                if nx_graph.degree(node_name) >= 12:
                    try:
                        res_cp = detect_fn(node_name)
                        if isinstance(res_cp, (int, float)) and not isinstance(res_cp, bool):
                            cpof_severities[node_name] = max(cpof_severities.get(node_name, 0.0), float(res_cp))
                        elif isinstance(res_cp, list) and res_cp:
                            sev = max((float(getattr(x, "severity", x.get("severity", 0.6667) if hasattr(x, "get") else 0.6667)) for x in res_cp), default=0.6667)
                            cpof_severities[node_name] = max(cpof_severities.get(node_name, 0.0), sev)
                    except (ValueError, TypeError, AttributeError, KeyError):
                        record_hipporag_error()
        return cpof_severities
    def _accumulate_edge_weights(
        self, nx_graph: Any, node_to_idx: dict[str, int], cpof_severities: dict[str, float]
    ) -> dict[tuple[int, int], float]:
        edge_map: dict[tuple[int, int], float] = {}
        for u, v, edata in nx_graph.edges(data=True):
            u_s, v_s = str(u), str(v)
            if u_s == v_s:
                continue
            i, j = node_to_idx.get(u_s), node_to_idx.get(v_s)
            if i is None or j is None:
                continue
            pred = str(edata.get("predicate") or "RELATION")
            if pred == "CONTAINS":
                if self.contains_weight <= 0.0:
                    continue
                w = resolve_score(edata.get("weight"), default=1.0) * self.contains_weight
                p_to_e = CANONICAL_CONSTANTS.quarter_weight * w
                if p_to_e > edge_map.get((i, j), 0.0):
                    edge_map[(i, j)] = p_to_e
                if w > edge_map.get((j, i), 0.0):
                    edge_map[(j, i)] = w
            elif pred == "SYNONYM":
                if self.synonym_weight <= 0.0:
                    continue
                sim_val = resolve_score(first_non_none(edata.get("sim"), edata.get("confidence")), default=0.85, unit_interval=True)
                w = sim_val * self.synonym_weight
                if w > edge_map.get((i, j), 0.0):
                    edge_map[(i, j)] = w
                if w > edge_map.get((j, i), 0.0):
                    edge_map[(j, i)] = w
            else:
                conf = resolve_confidence(edata.get("confidence"), default=MISSING_CONFIDENCE_DEFAULT)
                deg_u = max(1, nx_graph.degree(u_s)) if hasattr(nx_graph, "degree") and u_s in nx_graph else 1
                deg_v = max(1, nx_graph.degree(v_s)) if hasattr(nx_graph, "degree") and v_s in nx_graph else 1
                laplace_w = conf / math.sqrt(float(deg_u * deg_v))
                sev_uv = max(
                    cpof_severities.get(u_s, 0.0),
                    cpof_severities.get(v_s, 0.0),
                    float(edata.get("cpof_severity", 0.0) or 0.0),
                )
                if sev_uv > 0.0:
                    laplace_w *= max(0.15, 1.0 - 0.75 * sev_uv)
                if laplace_w > edge_map.get((i, j), 0.0):
                    edge_map[(i, j)] = laplace_w
                rev_w = 0.5 * laplace_w
                if rev_w > edge_map.get((j, i), 0.0):
                    edge_map[(j, i)] = rev_w
        return edge_map
    def _extract_node_categories(
        self, nx_graph: Any, nodes: list[str], cpof_severities: dict[str, float]
    ) -> tuple[list[tuple[int, str, str, str, str | None]], np.ndarray, list[tuple[int, str, str, str, float, str | None]]]:
        n = len(nodes)
        passage_indices: list[tuple[int, str, str, str, str | None]] = []
        entity_mask = np.zeros(n, dtype=bool)
        entity_rel_edges: list[tuple[int, str, str, str, float, str | None]] = []
        for idx_n, node_name in enumerate(nodes):
            ndata = nx_graph.nodes[node_name]
            if ndata and ndata.get("type") == "passage":
                skey = str(ndata.get("source_key") or node_name.removeprefix("passage:"))
                txt = str(ndata.get("text") or "")
                if skey and txt:
                    passage_indices.append((idx_n, skey, txt, node_name, ndata.get("session_id")))
            else:
                entity_mask[idx_n] = True
                node_edges = []
                deg_u = max(1, nx_graph.degree(node_name)) if hasattr(nx_graph, "degree") and node_name in nx_graph else 1
                # Boundary probe: networkx DiGraph exposes out_edges, plain Graph only edges; single-level.
                edge_fn = getattr(nx_graph, "out_edges", None) or getattr(nx_graph, "edges", None)
                for _u, tgt, ed in (edge_fn(node_name, data=True) if callable(edge_fn) else ()):
                    ed_dict = ed or {}
                    pred = ed_dict.get("predicate") or ed_dict.get("relation") or ed_dict.get("type")
                    if pred not in ("CONTAINS", "SYNONYM", "SUPERSEDED_BY"):
                        pred_str = str(pred or "related_to")
                        conf_val = resolve_confidence(ed_dict.get("confidence"), default=0.85)
                        deg_v = max(1, nx_graph.degree(tgt)) if hasattr(nx_graph, "degree") and tgt in nx_graph else 1
                        laplace_w = conf_val / math.sqrt(float(deg_u * deg_v))
                        sev_rel = max(
                            cpof_severities.get(node_name, 0.0),
                            cpof_severities.get(str(tgt), 0.0),
                            float(ed_dict.get("cpof_severity", 0.0) or 0.0),
                        )
                        if sev_rel > 0.0:
                            laplace_w *= max(0.15, 1.0 - 0.75 * sev_rel)
                        node_edges.append((idx_n, node_name, pred_str, str(tgt), laplace_w, ed_dict.get("session_id")))
                node_edges.sort(key=lambda x: -x[4])
                entity_rel_edges.extend(node_edges)
        return passage_indices, entity_mask, entity_rel_edges
    def _build_graph_structures(
        self, graph_store: Any
    ) -> tuple[list[str], dict[str, int], dict[tuple[int, int], float], Any | None]:
        """Builds O(E) deduplicated edge map and native rustworkx graph WITHOUT allocating O(N^2) dense arrays."""
        nx_graph = graph_store.nx_graph if hasattr(graph_store, "nx_graph") else graph_store
        n_nodes = int(nx_graph.number_of_nodes())
        n_edges = int(nx_graph.number_of_edges())
        revision = int(getattr(graph_store, "_graph_revision", 0) or getattr(nx_graph, "_graph_revision", 0) or getattr(nx_graph, "revision", 0) or getattr(graph_store, "revision", 0))
        if revision == 0 and n_edges > 0:
            edge_hash_xor = 0
            edge_hash_sum = 0
            mask64 = 0xFFFFFFFFFFFFFFFF
            for u, v, edata in nx_graph.edges(data=True):
                w_val = round(resolve_score(first_non_none(edata.get("confidence"), edata.get("weight")), default=1.0), 4)
                pred_val = str(edata.get("predicate", ""))
                h_u32 = zlib.crc32(f"{u}|{v}|{w_val}|{pred_val}".encode("utf-8"))
                edge_hash_xor ^= h_u32
                edge_hash_sum = (edge_hash_sum + h_u32 * 2654435761) & mask64
            revision = int((edge_hash_xor ^ edge_hash_sum) & 0x7FFFFFFF) or 1
        sig = (n_nodes, n_edges, revision, self.synonym_weight, self.contains_weight)
        if self._cached_sig == sig and self._cached_ig_graph is not None:
            return self._cached_nodes, self._cached_node_to_idx, self._cached_edge_weights, self._cached_ig_graph
        if try_incremental_graph_update(self, nx_graph, sig, revision):
            return self._cached_nodes, self._cached_node_to_idx, self._cached_edge_weights, self._cached_ig_graph
        with self._build_lock:
            if self._cached_sig == sig and self._cached_ig_graph is not None:
                return self._cached_nodes, self._cached_node_to_idx, self._cached_edge_weights, self._cached_ig_graph
            nodes = sorted(str(n) for n in nx_graph.nodes())
            node_to_idx = {n: i for i, n in enumerate(nodes)}
            n = len(nodes)
            if n == 0:
                return nodes, node_to_idx, {}, None
            cpof_severities = self._extract_cpof_severities(nx_graph, graph_store, nodes)
            edge_map = self._accumulate_edge_weights(nx_graph, node_to_idx, cpof_severities)
            rx_edges = [(i, j, float(edge_map[(i, j)])) for (i, j) in edge_map.keys()]
            rx_graph = rx.PyDiGraph()
            rx_graph.add_nodes_from(list(range(n)))
            if rx_edges:
                rx_graph.add_edges_from(rx_edges)
            ig_graph = rx_graph
            passage_indices, entity_mask, entity_rel_edges = self._extract_node_categories(nx_graph, nodes, cpof_severities)
            self._cached_sig = sig
            self._cached_nodes = nodes
            self._cached_node_to_idx = node_to_idx
            self._cached_edge_weights = edge_map
            self._cached_ig_graph = ig_graph
            self._built_revision = revision
            self._cached_axiom_rev = None
            self._cached_passage_indices = passage_indices
            self._cached_entity_mask = entity_mask
            self._cached_entity_rel_edges = entity_rel_edges
            if hasattr(nx_graph, "clear_pending_ppr_deltas"):
                nx_graph.clear_pending_ppr_deltas()
            return nodes, node_to_idx, edge_map, ig_graph
    def _run_numpy_reference(
        self, n: int, edge_map: dict[tuple[int, int], float], p: np.ndarray, damping: float,
    ) -> tuple[np.ndarray, int]:
        """Vectorized NumPy power-iteration solver (`ATLAS_PPR_BACKEND=numpy`) matching `rustworkx.pagerank`."""
        p = np.asarray(p, dtype=np.float64)
        if p.size != n or not bool(np.all(np.isfinite(p))) or float(p.sum()) <= 0.0:
            p = np.full(n, 1.0 / max(n, 1), dtype=np.float64)
        else:
            p = p / float(p.sum())
        if damping <= 0.0 or not edge_map:
            return p.copy(), 1
        src_idx = np.fromiter((i for (i, _j) in edge_map), dtype=np.intp, count=len(edge_map))
        dst_idx = np.fromiter((j for (_i, j) in edge_map), dtype=np.intp, count=len(edge_map))
        weights = np.fromiter(edge_map.values(), dtype=np.float64, count=len(edge_map))
        out_sums = np.bincount(src_idx, weights=weights, minlength=n)
        dangling_mask = out_sums <= 0.0
        src_deg = out_sums[src_idx]
        norm_w = np.where(src_deg > 0.0, weights / np.maximum(1e-30, src_deg), 0.0)
        eff_max_iter = max(100, int(self.max_iter))
        eff_tol = min(float(self.tol), 1e-3 / float(max(1, n)))
        v, iters = p.copy(), 0
        for it in range(1, eff_max_iter + 1):
            iters = it
            next_v = np.bincount(dst_idx, weights=v[src_idx] * norm_w, minlength=n)
            d_mass = float(v[dangling_mask].sum()) if np.any(dangling_mask) else 0.0
            v_next = damping * (next_v + d_mass * p) + (1.0 - damping) * p
            diff = float(np.linalg.norm(v_next - v, ord=1))
            v = v_next
            if diff < eff_tol:
                break
        v_sum = float(v.sum())
        return (v / v_sum if v_sum > 0.0 else v), iters
    def _compute_query_seeds(
        self,
        nx_graph: Any,
        query: str,
        top_k: int,
        recognition_memory: bool | None,
        node_to_idx: dict[str, int],
        n: int,
        fast_mode: bool = False,
    ) -> tuple[np.ndarray, dict[str, float], float]:
        phrase_seeds, passage_seeds, _ = score_query_to_triples(
            query=query, nx_graph=nx_graph, top_k=min(8, top_k) if fast_mode else min(16, max(1, top_k)), recognition_memory=recognition_memory,
        )
        if not fast_mode and self.damping > 0.0 and self.synonym_weight > 0.0 and self.contains_weight > 0.0:
            phrase_seeds = expand_associative_seeds_2hop(
                nx_graph=nx_graph, phrase_seeds=phrase_seeds, passage_seeds=passage_seeds, max_expanded=16,
            )
        p = np.zeros(n, dtype=np.float64)
        seed_map: dict[str, float] = {}
        for ent_name, s_val in phrase_seeds.items():
            idx = node_to_idx.get(ent_name)
            if idx is not None and s_val > 0.0:
                p[idx] += float(s_val)
                seed_map[ent_name] = float(s_val)
        if self.passage_seed_weight > 0.0:
            for pid, p_sim in passage_seeds.items():
                idx = node_to_idx.get(pid)
                if idx is not None and p_sim > 0.0:
                    w_pass = float(p_sim) * self.passage_seed_weight
                    p[idx] += w_pass
                    seed_map[pid] = seed_map.get(pid, 0.0) + w_pass
        q_words, q_stems = _tokenize_and_stem(query)
        q_total = max(1, len(q_stems or q_words))
        matched_q_terms = 0
        if seed_map:
            seed_tokens: set[str] = set()
            for s_node in list(seed_map.keys())[:20]:
                sw, ss = _tokenize_and_stem(s_node)
                seed_tokens |= sw | ss
            matched_q_terms = len((q_stems or q_words) & seed_tokens)
        seed_hit_ratio = min(1.0, float(matched_q_terms) / float(q_total)) if seed_map else 0.0
        record_seed_hit(seed_hit_ratio)
        return p, seed_map, seed_hit_ratio
    def _apply_axiom_tunneling(
        self,
        nx_graph: Any,
        nodes: list[str],
        n: int,
        p: np.ndarray,
        p_sum: float,
        query: str,
        query_vector: Any | None,
    ) -> np.ndarray | None:
        built_rev = self._built_revision
        if self._cached_axiom_rev == built_rev and self._cached_axiom_indices:
            axiom_indices = self._cached_axiom_indices
        else:
            axiom_indices = [
                i for i, node_name in enumerate(nodes)
                if str(node_name).lower().startswith(("rule:", "user_rule:", "user:rule:", "preference:", "constraint:"))
                or ":rule:" in str(node_name).lower()
            ]
            self._cached_axiom_indices = axiom_indices
            self._cached_axiom_rev = built_rev
        beta_tunnel = float(getattr(get_config(), "ppr_beta_tunnel", PPR_BETA_TUNNEL_DEFAULT) or PPR_BETA_TUNNEL_DEFAULT)
        if not axiom_indices:
            return (p / p_sum) if p_sum > 0.0 else None
        if len(axiom_indices) > 16:
            deg_scores = [
                (idx, max(1, nx_graph.degree(nodes[idx])) if hasattr(nx_graph, "degree") and nodes[idx] in nx_graph else 1)
                for idx in axiom_indices
            ]
            deg_scores.sort(key=lambda x: -x[1])
            selected_axioms = [idx for idx, _ in deg_scores[:16]]
        else:
            selected_axioms = axiom_indices
        u_axioms = np.zeros(n, dtype=np.float64)
        u_axioms[selected_axioms] = 1.0 / float(len(selected_axioms))
        mask_vec = np.zeros(n, dtype=np.float64)
        mask_values = compute_axiom_tunnel_mask(query, [nodes[i] for i in selected_axioms], query_vector=query_vector)
        for axiom_idx, m in zip(selected_axioms, mask_values, strict=True):
            mask_vec[axiom_idx] = float(m)
        u_axioms_eff = u_axioms * mask_vec
        ax_mass = float(u_axioms_eff.sum())
        if p_sum > 0.0:
            if ax_mass > 0.0:
                u_axioms_eff = u_axioms_eff / ax_mass
                p = (1.0 - beta_tunnel) * (p / p_sum) + beta_tunnel * u_axioms_eff
            else:
                p = p / p_sum
            return p
        return None
    def _solve_pagerank(
        self,
        n: int,
        edge_map: dict[tuple[int, int], float],
        p: np.ndarray,
        active_backend: str,
        ig_graph: Any | None,
    ) -> tuple[np.ndarray, int]:
        d = self.damping
        if d <= 0.0 or not edge_map:
            return p.copy(), 1
        if active_backend == "numpy":
            return self._run_numpy_reference(n, edge_map, p, d)
        if ig_graph is None:
            raise InvariantViolation(
                module="cognitive.retrieval.ppr",
                name="ppr_graph_missing",
                observed=0,
                expected=1,
                hint="PPR graph could not be built.",
            )
        pers_dict = {i: float(p[i]) for i in range(n) if p[i] > 0.0}
        effective_tol = min(1e-6, 1e-3 / float(max(1, n)))
        pr_scores = rx.pagerank(
            ig_graph, alpha=d, personalization=pers_dict,
            nstart=pers_dict if pers_dict else None,
            weight_fn=lambda e: float(e) if isinstance(e, (int, float)) else 1.0,
            max_iter=max(100, self.max_iter),
            tol=effective_tol,
        )
        v = np.asarray([pr_scores[i] for i in range(n)], dtype=np.float64)
        v_sum = float(v.sum())
        return (v / v_sum if v_sum > 0.0 else v), 1
    def _rank_and_extract_candidates(
        self,
        v: np.ndarray,
        nodes: list[str],
        n: int,
        top_k: int,
        det_seed: int,
        active_backend: str,
    ) -> tuple[list[dict[str, Any]], dict[str, float]]:
        node_scores = {nodes[i]: float(v[i]) for i in range(n) if v[i] > 0.0} if (n <= 2000 or active_backend == "numpy") else {nodes[int(i)]: float(v[int(i)]) for i in np.flatnonzero(v > 1e-6)}
        passage_items = sorted(
            ((float(v[idx_n]), skey, txt, node_name, cached_sess)
             for idx_n, skey, txt, node_name, cached_sess in self._cached_passage_indices
             if float(v[idx_n]) > 1e-9),
            key=lambda x: (x[0], x[1]), reverse=True,
        )
        max_p_score = passage_items[0][0] if passage_items else 1.0
        candidates: list[dict[str, Any]] = []
        seen_keys: set[str] = set()
        def _make_candidate(k: str, s: str, p: str, o: str, ng: float, cf: float, se: Any, rw: float) -> dict[str, Any]:
            return {
                "key": k, "subject": s, "predicate": p, "object": o, "value": o,
                "source": "graph", "vector_score": 0.0, "graph_score": ng, "graph_hit": True,
                "confidence": cf, "source_type": "user_explicit",
                "metadata": {
                    "session_id": str(se) if se is not None else None,
                    "ppr_raw_score": round(rw, 6), "ppr_seed": det_seed,
                    "ppr_backend": active_backend, "graph_score": ng, "graph_hit": True,
                },
            }
        min_passage_raw = max(min(0.05, 1.0 / float(max(1, n))), 0.10 * max_p_score)
        for raw_score, skey, txt, _pid, sess in passage_items[:top_k]:
            norm_g = round(min(1.0, raw_score / max(1e-9, max_p_score)), 4)
            if norm_g >= 0.20 and raw_score >= min_passage_raw:
                candidates.append(_make_candidate(skey, skey, "hipporag_ppr", txt, norm_g, norm_g, sess, raw_score))
                seen_keys.add(skey)
        if len(candidates) < top_k and self._cached_entity_rel_edges:
            max_e_score = float(v[self._cached_entity_mask].max()) if self._cached_entity_mask.size == n and np.any(self._cached_entity_mask) else 1.0
            entity_rel_ranked = sorted(
                ((float(v[idx_n]), ent_name, pred, tgt, conf_val, ent_sess)
                 for idx_n, ent_name, pred, tgt, conf_val, ent_sess in self._cached_entity_rel_edges
                 if float(v[idx_n]) > 1e-9),
                key=lambda x: (x[0], x[1]), reverse=True,
            )
            for raw_e_score, ent_name, pred, tgt, conf_val, ent_sess in entity_rel_ranked:
                if len(candidates) >= top_k:
                    break
                if ent_name not in seen_keys:
                    norm_g = round(min(1.0, raw_e_score / max(1e-9, max_e_score)), 4)
                    candidates.append(_make_candidate(ent_name, ent_name, pred, f"{pred} {tgt}", norm_g, conf_val, ent_sess, raw_e_score))
                    seen_keys.add(ent_name)
        return candidates, node_scores
    def run(
        self,
        query: str,
        graph_store: Any,
        top_k: int = 15,
        recognition_memory: bool | None = None,
        backend: str | None = None,
        budget_ms: float = 0.0,
        query_vector: Any | None = None,
    ) -> PPRResult:
        """Executes Personalized PageRank for `query` and returns top-K passages/candidates."""
        active_backend = get_ppr_backend(backend or self.backend)
        det_seed = zlib.crc32(str(query or "").encode("utf-8"))
        nx_graph = graph_store.nx_graph if hasattr(graph_store, "nx_graph") else graph_store
        if nx_graph is None or nx_graph.number_of_nodes() == 0:
            record_seed_hit(0.0)
            return PPRResult([], {}, {}, 0, 0.0, det_seed, 0.0, active_backend)
        t0 = time.perf_counter()
        if getattr(nx_graph, "_hipporag_triple_idx", None) is None and self._cached_triple_idx is not None:
            try:
                nx_graph._hipporag_triple_idx = self._cached_triple_idx
            except (AttributeError, TypeError) as exc:
                global _LAST_PPR_ERROR
                _LAST_PPR_ERROR = str(exc)
        use_cached_struct = bool(
            self._cached_ig_graph is not None
            and self._cached_nodes
            and budget_ms > 0.0
            and budget_ms <= 2.5
        )
        self._cached_triple_idx = _get_or_build_triple_index(nx_graph)
        if use_cached_struct:
            nodes, node_to_idx, edge_map, ig_graph = (
                self._cached_nodes, self._cached_node_to_idx, self._cached_edge_weights, self._cached_ig_graph
            )
        else:
            nodes, node_to_idx, edge_map, ig_graph = self._build_graph_structures(graph_store)
        t_budget0 = time.perf_counter()
        n = len(nodes)
        if n == 0:
            record_seed_hit(0.0)
            return PPRResult([], {}, {}, 0, 0.0, det_seed, 0.0, active_backend)
        eff_budget_run = float(budget_ms) if budget_ms > 0.0 else compute_graph_scaled_ppr_budget(n)
        if budget_ms <= 0.0:
            eff_budget_run = max(80.0, eff_budget_run)
        degraded_budget: dict[str, Any] = {"flag": False, "reason": ""}
        def _check_budget() -> None:
            if eff_budget_run > 0.0:
                elapsed = (time.perf_counter() - t_budget0) * 1000.0
                if elapsed > eff_budget_run:
                    degraded_budget["flag"] = True
                    degraded_budget["reason"] = f"ppr_budget_exceeded: {elapsed:.2f}ms > {eff_budget_run:.2f}ms"
        fast_mode = bool(n >= 1500 or (eff_budget_run > 0.0 and eff_budget_run <= 12.0))
        top_k = min(int(top_k), 12) if n >= 1500 else int(top_k)
        p, seed_map, seed_hit_ratio = self._compute_query_seeds(nx_graph, query, top_k, recognition_memory, node_to_idx, n, fast_mode=fast_mode)
        _check_budget()
        if degraded_budget["flag"]:
            return PPRResult([], {}, seed_map, 0, (time.perf_counter() - t0) * 1000.0, det_seed, seed_hit_ratio, active_backend, degraded=True, degrade_reason=degraded_budget["reason"])
        p_sum = float(p.sum())
        p_opt = self._apply_axiom_tunneling(nx_graph, nodes, n, p, p_sum, query, query_vector)
        if p_opt is None:
            return PPRResult([], {}, {}, 0, (time.perf_counter() - t0) * 1000.0, det_seed, 0.0, active_backend)
        _check_budget()
        if degraded_budget["flag"]:
            return PPRResult([], {}, seed_map, 0, (time.perf_counter() - t0) * 1000.0, det_seed, seed_hit_ratio, active_backend, degraded=True, degrade_reason=degraded_budget["reason"])
        p = p_opt
        v, iters = self._solve_pagerank(n, edge_map, p, active_backend, ig_graph)
        _check_budget()
        candidates, node_scores = self._rank_and_extract_candidates(v, nodes, n, top_k, det_seed, active_backend)
        _check_budget()
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return PPRResult(
            candidates=candidates,
            node_scores=node_scores,
            seed_nodes=seed_map,
            iterations=iters,
            latency_ms=latency_ms,
            deterministic_seed=det_seed,
            seed_hit_ratio=seed_hit_ratio,
            backend=active_backend,
            degraded=bool(degraded_budget["flag"]),
            degrade_reason=str(degraded_budget["reason"]),
        )

PersonalizedPageRank = HippoRAG2PPR

class _PPRSnapshotStore:
    """Lightweight isolated graph store snapshot for non-blocking HippoRAG PPR computation."""
    def __init__(self, nx_graph: Any, orig_store: Any, revision: int) -> None:
        self.nx_graph = nx_graph
        self.revision = revision
        self._graph_revision = revision
        self._orig_store = orig_store
        detect_fn = getattr(orig_store, "detect_cpof", None)
        if callable(detect_fn):
            self.detect_cpof = detect_fn

def _take_graph_snapshot(gs: Any, raw_nx: Any) -> tuple[tuple[int, int, int], Any]:
    global _LAST_PPR_ERROR
    # Boundary probe: snapshot may be a raw networkx graph (len-based) or a store proxy with counters.
    nodes_fn: Any = getattr(raw_nx, "number_of_nodes", None)
    n_nodes = int(nodes_fn()) if callable(nodes_fn) else int(len(getattr(raw_nx, "nodes", [])))
    edges_fn: Any = getattr(raw_nx, "number_of_edges", None)
    n_edges = int(edges_fn()) if callable(edges_fn) else int(len(getattr(raw_nx, "edges", [])))
    rev = int(getattr(raw_nx, "_graph_revision", 0) or getattr(gs, "_graph_revision", 0) or getattr(raw_nx, "revision", 0) or getattr(raw_nx, "_revision", 0) or getattr(gs, "revision", 0) or getattr(gs, "_revision", 0) or 0)
    sig = (n_nodes, n_edges, rev)
    if getattr(gs, "_cached_snap_sig", None) == sig and getattr(gs, "_cached_snap_nx", None) is not None:
        return sig, gs._cached_snap_nx
    cached_snap = getattr(gs, "_cached_snap_nx", None)
    pending_add = first_non_none(getattr(raw_nx, "_pending_ppr_added_edges", None), getattr(raw_nx, "_pending_added_edges", None))
    pending_rem = first_non_none(getattr(raw_nx, "_pending_ppr_removed_edges", None), getattr(raw_nx, "_pending_removed_edges", None))
    if (cached_snap is not None and cached_snap is not raw_nx and pending_add is not None
            and pending_rem is not None and len(pending_rem) == 0 and 0 < len(pending_add) < 512 and hasattr(cached_snap, "add_edge")):
        for item in list(pending_add):
            u_e, v_e, edata = item[0], item[1], (dict(item[-1]) if hasattr(item[-1], "items") else {})
            cached_snap.add_edge(u_e, v_e, key=item[2], **edata) if (len(item) >= 4 and item[2] is not None) else cached_snap.add_edge(u_e, v_e, **edata)
            for node_e in (u_e, v_e):
                if node_e in raw_nx.nodes:
                    cached_snap.nodes[node_e].update(raw_nx.nodes[node_e])
        # jawne atrybuty zamiast pętli getattr/setattr(cached_snap, attr, ...)
        _tidx = getattr(raw_nx, "_hipporag_triple_idx", None)
        if _tidx is not None:
            cached_snap._hipporag_triple_idx = _tidx
        _padd = getattr(raw_nx, "_pending_ppr_added_edges", None)
        if _padd is not None:
            cached_snap._pending_ppr_added_edges = _padd.copy() if hasattr(_padd, "copy") else _padd
        _prem = getattr(raw_nx, "_pending_ppr_removed_edges", None)
        if _prem is not None:
            cached_snap._pending_ppr_removed_edges = _prem.copy() if hasattr(_prem, "copy") else _prem
        cached_snap._revision = cached_snap._graph_revision = rev
        try:
            gs._cached_snap_sig = sig
        except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
            _LAST_PPR_ERROR = str(exc)
        return sig, cached_snap
    snap = raw_nx.copy() if hasattr(raw_nx, "copy") else raw_nx
    if snap is not raw_nx:
        # jawne atrybuty zamiast pętli getattr/setattr(snap, attr, ...)
        _tidx2 = getattr(raw_nx, "_hipporag_triple_idx", None)
        if _tidx2 is not None:
            snap._hipporag_triple_idx = _tidx2.copy() if hasattr(_tidx2, "copy") else _tidx2
        _padd2 = getattr(raw_nx, "_pending_ppr_added_edges", None)
        if _padd2 is not None:
            snap._pending_ppr_added_edges = _padd2.copy() if hasattr(_padd2, "copy") else _padd2
        _prem2 = getattr(raw_nx, "_pending_ppr_removed_edges", None)
        if _prem2 is not None:
            snap._pending_ppr_removed_edges = _prem2.copy() if hasattr(_prem2, "copy") else _prem2
        snap._revision = snap._graph_revision = rev
    try:
        gs._cached_snap_sig = sig
        gs._cached_snap_nx = snap
    except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
        _LAST_PPR_ERROR = str(exc)
    return sig, snap

def _update_post_ppr_stats(gs: Any, raw_nx: Any, ppr_engine: Any, ppr_res: Any, eff_budget_ms: float, sig_before: tuple[int, int, int]) -> None:
    global _LAST_PPR_ERROR
    try:
        lat_win = getattr(gs, "_ppr_latency_window", None)
        if lat_win is None:
            lat_win = deque(maxlen=32)
            gs._ppr_latency_window = lat_win
        lat_val = float(getattr(ppr_res, "latency_ms", 0.0) or 0.0)
        lat_win.append(lat_val)
        gs._last_ppr_stats = {
            "budget_ms": float(eff_budget_ms),
            "iterations": int(ppr_res.iterations),
            "latency_ms": lat_val,
            "degraded": bool(getattr(ppr_res, "degraded", False)),
            "degrade_reason": str(getattr(ppr_res, "degrade_reason", "") or ""),
        }
    except (OSError, KeyError, ValueError, TypeError, AttributeError) as ppr_stats_exc:
        _LAST_PPR_ERROR = str(ppr_stats_exc)
    try:
        rev_after = int(getattr(raw_nx, "_graph_revision", 0) or getattr(gs, "_graph_revision", 0) or getattr(raw_nx, "revision", 0) or getattr(raw_nx, "_revision", 0) or getattr(gs, "revision", 0) or getattr(gs, "_revision", 0) or 0)
        sig_after = (int(raw_nx.number_of_nodes()), int(raw_nx.number_of_edges()), rev_after)
        if sig_after != sig_before:
            ppr_engine._cached_sig = None
    except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
        _LAST_PPR_ERROR = str(exc)

def fetch_graph_ppr_candidates(
    gs: Any | None, query: str, limit: int = 15, budget_ms: float | None = None,
    query_vector: Any | None = None, cap_ppr: int | None = None, delta_keys: list[str] | None = None,
) -> list[PPRCandidateRecord]:
    """W3/W4 (V104.5 / V122 / V138): Executes HippoRAG 2 PPR on `gs` when `ATLAS_HIPPORAG=1` with budget enforcement.

    V273 T3 (F-116): `cap_ppr` / `delta_keys` — inkrementalny odczyt po zapisie.
    `delta_keys` to klucze z dual-delta-queue (write → gather); gdy pula deltowa jest
    mała, PPR dostaje twardy `cap_ppr` (limit seedów/kosztu), więc fala zapisu nie
    odpala pełnego od-podłogi re-compute za każdy remember (prod: +35.1 ms gather).
    """
    if gs is None or not query or not is_hipporag_enabled():
        return []
    raw_nx = getattr(gs, "nx_graph", None)
    if raw_nx is None or not hasattr(raw_nx, "nodes"):
        return []
    if cap_ppr is not None:
        cap_ppr = max(1, int(cap_ppr))
        limit = min(int(limit), cap_ppr)
    try:
        ppr_engine = getattr(gs, "_ppr_engine", None)
        if ppr_engine is None:
            ppr_engine = HippoRAG2PPR()
            gs._ppr_engine = ppr_engine
        lock = getattr(gs, "_graph_lock", None) or getattr(raw_nx, "_lock", None) or getattr(raw_nx, "lock", None)
        rev = int(getattr(raw_nx, "_graph_revision", 0) or getattr(raw_nx, "revision", 0) or getattr(raw_nx, "_revision", 0))
        sig_before = (int(raw_nx.number_of_nodes()), int(raw_nx.number_of_edges()), rev)
        cache_obj = getattr(ppr_engine, "_ppr_result_cache", None)
        if cache_obj is None:
            cache_obj = OrderedDict()
            ppr_engine._ppr_result_cache = cache_obj
        pending_add = first_non_none(getattr(raw_nx, "_pending_ppr_added_edges", None), getattr(raw_nx, "_pending_added_edges", None))
        pending_rem = first_non_none(getattr(raw_nx, "_pending_ppr_removed_edges", None), getattr(raw_nx, "_pending_removed_edges", None))
        has_pending_deltas = bool((pending_add and len(pending_add) > 0) or (pending_rem and len(pending_rem) > 0))
        if not has_pending_deltas:
            c_key = (query.strip().lower(), int(limit), sig_before, bool(cap_ppr), tuple(delta_keys or ()))
            cached_res = cache_obj.get(c_key)
            if cached_res is not None:
                cache_obj.move_to_end(c_key)
                return [dict(r) for r in cached_res]
        else:
            c_key = None

        eff_budget_ms = float(budget_ms) if budget_ms is not None else compute_graph_scaled_ppr_budget(int(sig_before[0]))
        if budget_ms is None and cap_ppr is None:
            eff_budget_ms = min(eff_budget_ms, 80.0)
        if cap_ppr is not None and delta_keys:
            # V315: incremental delta-PPR scales with graph size without 6.0ms tail truncation
            eff_budget_ms = float(budget_ms) if budget_ms is not None else min(eff_budget_ms, compute_graph_scaled_ppr_budget(int(sig_before[0])))
            if int(sig_before[1]) > 4000 and len(delta_keys) <= 2 and ppr_engine._cached_ig_graph is not None:
                return []
        if ppr_engine._cached_ig_graph is not None:
            is_fast_delta = bool(cap_ppr is not None and delta_keys and getattr(ppr_engine, "_cached_triple_idx", None) is not None)
            def _run_direct() -> Any:
                if not is_fast_delta:
                    _get_or_build_triple_index(raw_nx)
                snap_rev = getattr(ppr_engine, "_built_revision", sig_before[2]) if is_fast_delta else sig_before[2]
                snap_store = _PPRSnapshotStore(raw_nx, gs, snap_rev)
                res = ppr_engine.run(query=query, graph_store=snap_store, top_k=limit, budget_ms=eff_budget_ms, query_vector=query_vector)
                if hasattr(raw_nx, "clear_pending_ppr_deltas"):
                    raw_nx.clear_pending_ppr_deltas()
                return res
            if lock is not None:
                with lock:
                    ppr_res = _run_direct()
            else:
                ppr_res = _run_direct()
        else:
            if lock is not None:
                with lock:
                    _get_or_build_triple_index(raw_nx)
                    sig_before, snap_nx = _take_graph_snapshot(gs, raw_nx)
                    if hasattr(raw_nx, "clear_pending_ppr_deltas"):
                        raw_nx.clear_pending_ppr_deltas()
            else:
                _get_or_build_triple_index(raw_nx)
                sig_before, snap_nx = _take_graph_snapshot(gs, raw_nx)
                if hasattr(raw_nx, "clear_pending_ppr_deltas"):
                    raw_nx.clear_pending_ppr_deltas()
            snap_store = _PPRSnapshotStore(snap_nx, gs, sig_before[2])
            ppr_res = ppr_engine.run(query=query, graph_store=snap_store, top_k=limit, budget_ms=eff_budget_ms, query_vector=query_vector)
        _update_post_ppr_stats(gs, raw_nx, ppr_engine, ppr_res, eff_budget_ms, sig_before)
        out_cands = list(ppr_res.candidates)
        if c_key is not None and getattr(ppr_engine, "_cached_sig", None) is not None:
            cache_obj[c_key] = [dict(r) for r in out_cands]
            while len(cache_obj) > 64:
                cache_obj.popitem(last=False)
        return out_cands
    except HippoRAGPPRUnavailable:
        metrics.counter("hipporag_ppr_error").inc()
        raise
    except (OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
        metrics.counter("hipporag_ppr_error").inc()
        raise HippoRAGPPRUnavailable(f"HippoRAG 2 PPR failed: {exc}") from exc

# Pre-warm bilingual stemmer at import time so first PPR run does not pay cold-load latency
_tokenize_and_stem("warmup init")
