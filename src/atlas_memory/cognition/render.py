"""Ring 3 (cognition): Retrieval Prompt Renderer & Cognitive Framing."""
from __future__ import annotations

import copy
import math
import re
import time
from collections import Counter
from collections.abc import Sequence
from typing import Any

import numpy as np
import rustworkx as rx

from atlas_memory.cognition.arbiter import (
    EXCLUSIVITY_WORDS,
    FUNCTIONAL_SLOTS,
    PROHIBITION_WORDS,
    ConflictArbiter,
    EpistemicCoordinate,
    EpistemicDecisionKernel,
    entity_root,
)
from atlas_memory.cognition.nlp import normalize_token
from atlas_memory.math.causal import causal_predicate_polarity
from atlas_memory.math.cpp23.bridge import cpp23_knapsack_pack
from atlas_memory.math.optimization import compute_record_rank
from atlas_memory.spec.bus import (
    INACTIVE_STATUSES,
    EpistemicStatus,
    is_record_active,
    record_epistemic_status,
    resolve_epistemic_status,
)
from atlas_memory.spec.constants import (  # V324 (P1-11): kanon w core
    CANONICAL_CONSTANTS,
    SALIENCE_DECAY_PER_DAY,
    SECONDS_PER_DAY,
)
from atlas_memory.spec.models import MISSING_CONFIDENCE_DEFAULT, ScoredCandidate, resolve_confidence
from atlas_memory.spec.paths import get_config
from atlas_memory.spec.protocols import emit_log_event as log_event
from atlas_memory.spec.text import normalize_stored_text

"""V81 Render: pojedyncze kanoniczne cialo formatowania bloku pamieci."""

_CONFLICT_CUE_WORDS: frozenset[str] = frozenset(PROHIBITION_WORDS | EXCLUSIVITY_WORDS)
_CUE_TOKEN_RE = re.compile(r"[a-zA-Z0-9ąćęłńóśźżĄĆĘŁŃÓŚŹŻ]{2,}")
_EFFECTIVE_FUNCTIONAL_ATTRS: frozenset[str] = frozenset(FUNCTIONAL_SLOTS | {"tls"})
_INLINE_KV_RE = re.compile(r"\b([a-z][a-z0-9_]{1,24})\s*(?:=|:)\s*([a-z0-9_.\-/]+)", re.IGNORECASE)






def _field(record: Any, name: str, default: Any = None) -> Any:
    """V81/TARJAN-L3: jedna kanoniczna projekcja pola dict | MemoryRecord.

    Zastepuje 13 lokalnych lambd getattr-union: identyczna semantyka
    (dict -> .get, obiekt -> getattr z defaultem), jawne wywolanie w miejscu uzycia.
    """
    if hasattr(record, "get"):
        return record.get(name, default)
    return getattr(record, name, default)


def _salience_lambda() -> float:
    """V151.1 (F-032): λ per-day do rankingu konf×exp(-λ·age). Konfigurowalne przez AtlasConfig.salience_decay_per_day (config ma pierwszeństwo"""
    try:
        return float(getattr(get_config(), "salience_decay_per_day", SALIENCE_DECAY_PER_DAY))
    except (AttributeError, KeyError, RuntimeError, TypeError, OSError) as exc:
        log_event("cognitive.retrieval.render", "DEBUG", "salience_decay_per_day config fallback: %s", exc)
        return SALIENCE_DECAY_PER_DAY

def _record_slot(record: Any) -> tuple[str, str]:
    """Kanon slotu (predicate, source_type) — klasa ekwiwalentności."""
    pred = str(_field(record, "predicate", "") or "stated").strip().lower()
    st = _field(record, "source_type") or _field(record, "provenance", "")
    return pred, str(getattr(st, "value", st) or "").strip().lower()

_WORD_TOKEN_RE = re.compile(r"[a-z0-9ąćęłńóśźż]{2,}")

def _record_text_tokens(record: Any) -> Counter:
    """Kosinusowy tor identyfikacji semantycznej: żetony (stemowane) subject+object."""
    toks = _field(record, "_doc_tokens_set")
    if toks:
        return Counter(toks)
    s_part = str(_field(record, "subject", _field(record, "key", "")) or "")[:256]
    o_part = str(_field(record, "object", _field(record, "value", "")) or "")[:600]
    text = f"{s_part} {o_part}".lower()
    return Counter(normalize_token(t) or t for t in _WORD_TOKEN_RE.findall(text))

def _bag_cosine(a: Counter, b: Counter) -> float:
    """Sim ∈ [0,1] (kosinus bow)."""
    if not a or not b:
        return 0.0
    common = set(a) & set(b)
    dot = float(sum(a[t] * b[t] for t in common))
    na = math.sqrt(float(sum(v * v for v in a.values())))
    nb = math.sqrt(float(sum(v * v for v in b.values())))
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return dot / (na * nb)

def knapsack_semantic_dedup(
    records: Sequence[Any],
    dedup_sim: float | None = None,
) -> list[Any]:
    """V151.6 (WEKTOR II): Semantyczna deduplikacja przed wkładaniem do knapsacka. Grupa = rekordy o zgodnym podmiocie (po normalizacji: casefold; grupowane też gdy"""
    if dedup_sim is None:
        dedup_sim = float(getattr(get_config(), "knapsack_dedup_sim", 0.88))
    docs = list(records)
    if dedup_sim <= 0.0 or dedup_sim >= 1.0 or len(docs) < 2:
        return list(docs)
    def _norm_subject(r: Any) -> str:
        return str(_field(r, "subject", _field(r, "key", "")) or "").strip().lower()
    n = len(docs)
    dedup_edges: list[tuple[int, int]] = []
    token_bags = [_record_text_tokens(r) for r in docs]
    subjects = [_norm_subject(r) for r in docs]
    roots = [entity_root(si) if entity_root(si) else si for si in subjects]
    slots = [_record_slot(r) for r in docs]
    # C2-T1: znormalizowana wartość faktu — parę w tym samym slocie wolno łączyć TYLKO
    # przy zgodnej wartości; sprzeczne wartości zostają jako dwa przekonania (zero silent-drop).
    values = [
        normalize_stored_text(str(_field(r, "object", _field(r, "value", "")) or "")).strip().lower()
        for r in docs
    ]
    for i in range(n):
        for j in range(i + 1, n):
            si, sj = subjects[i], subjects[j]
            same_subject = si == sj or (len(si) >= 6 and sj.startswith(si)) or (len(sj) >= 6 and si.startswith(sj))
            if same_subject and _bag_cosine(token_bags[i], token_bags[j]) >= dedup_sim:
                dedup_edges.append((i, j))
                continue
            ri, rj = roots[i], roots[j]
            if (
                si != sj
                and ri and rj and ri == rj
                and slots[i] == slots[j]
                and (not values[i] or not values[j] or values[i] == values[j])
            ):
                dedup_edges.append((i, j))
    if not dedup_edges:
        return list(docs)
    g_dedup = rx.PyGraph()
    g_dedup.add_nodes_from(list(range(n)))
    g_dedup.add_edges_from_no_data(dedup_edges)
    groups = [list(c) for c in rx.connected_components(g_dedup) if len(c) > 1]
    if not groups:
        return list(docs)
    # V151.6 (WEKTOR II): kanoniczny wariant = najświeższy wg salience
    # (`confidence × exp(-λ·age)`, λ = SALIENCE_DECAY_PER_DAY spójne z
    # ttl_factor w fusion.py); deterministyczny tiebreak nowszym timestampem.
    def _freshness_key(idx: int) -> tuple[float, float]:
        r = docs[idx]
        if isinstance(r, ScoredCandidate):
            conf = float(r.confidence)
            ts = float(r.timestamp)
        else:
            raw_conf = _field(r, "confidence", 1.0)
            conf = float(1.0 if raw_conf is None else raw_conf or 0.0)
            ts = float(_field(r, "timestamp", 0.0) or 0.0)
        ts_seconds = ts / 1000.0 if ts > 1e12 else ts
        age_days = max(0.0, (time.time() - ts_seconds) / SECONDS_PER_DAY) if ts_seconds > 0.0 else 0.0
        decay = math.exp(-_salience_lambda() * age_days)
        return (conf * decay, ts)
    dropped: set[int] = set()
    for members in groups:
        if len(members) < 2:
            continue
        canonical = max(members, key=_freshness_key)
        dropped.update(idx for idx in members if idx != canonical)
    return [r for i, r in enumerate(docs) if i not in dropped]

def estimate_tokens(record: Any) -> int:
    s_raw = _field(record, "subject", _field(record, "key", ""))
    obj = _field(record, "object", _field(record, "value", ""))
    s_len = len(str(s_raw or ""))
    o_len = min(len(str(obj or "")), 1200)
    # Format: "• [{s}] {o[:1200]}" -> 5 additional formatting characters
    base = max(1, math.ceil((s_len + o_len + 5) / 3.5) + 1)
    # V327-B (SELEKTYWNOŚĆ): rekordy kanału KV/mnemosyne niosą payload w "content";
    # stary licznik go pomijał -> wielkie rekordy wm:* (16 KB) wchodziły do budżetu
    # jak ~7 tokenów i zostawiały >30% kontekstu pustego albo wybuchającego.
    content = _field(record, "content", None)
    if content and (not obj or str(s_raw or "").lower().startswith("mnemosyne:wm:")):
        c_len = min(len(str(content)), 100_000)
        base = max(base, math.ceil((c_len + 5) / 3.5) + 1)
    return base

def _compact_records_if_needed(records: list[Any], budget: int, compact: bool) -> list[Any]:
    if not (compact and sum(estimate_tokens(r) for r in records) > budget * 1.5 and len(records) >= 3):
        return list(records)
    compacted = []
    for r in records:
        obj = str(_field(r, "object", _field(r, "value", "")))
        if len(obj) > 150 and not obj.endswith("... [compacted]"):
            val = obj[:80] + "... [compacted]"
            if hasattr(r, "model_copy"):
                fld = "object" if hasattr(r, "object") else "value"
                compacted.append(r.model_copy(update={fld: val}))
            elif hasattr(r, "get"):
                r_c = dict(r)
                r_c["object" if "object" in r_c else "value"] = val
                compacted.append(r_c)
            else:
                r_c = copy.copy(r)
                setattr(r_c, "object" if hasattr(r_c, "object") else "value", val)
                compacted.append(r_c)
        else:
            compacted.append(r)
    return compacted

def _extract_endpoints(item_tuple: Any) -> tuple[str, str, set[str]]:
    r = item_tuple[1]
    s = str(_field(r, "subject", _field(r, "key", ""))).strip().lower()
    o = str(_field(r, "object", _field(r, "value", ""))).strip().lower()
    meta_dict = _field(r, "metadata", None) or {}
    steps = _field(r, "steps", None) or meta_dict.get("steps") or []
    step_nodes: set[str] = set()
    if isinstance(steps, (list, tuple)):
        for st in steps:
            step_nodes.add(str(_field(st, "source", "") or "").strip().lower())
            step_nodes.add(str(_field(st, "target", "") or "").strip().lower())
    step_nodes.discard("")
    return s, o, step_nodes

def _are_endpoints_connected(s_i: str, o_i: str, steps_i: set[str], s_j: str, o_j: str, steps_j: set[str]) -> bool:
    root_oi = entity_root(o_i)
    root_sj = entity_root(s_j)
    root_oj = entity_root(o_j)
    root_si = entity_root(s_i)
    if (o_i and s_j and (o_i == s_j or (root_oi and root_oi == root_sj))) or (o_j and s_i and (o_j == s_i or (root_oj and root_oj == root_si))):
        return True
    if steps_i and steps_j and (steps_i & steps_j):
        return True
    if steps_i and (s_j in steps_i or o_j in steps_i):
        return True
    if steps_j and (s_i in steps_j or o_i in steps_j):
        return True
    if s_i and s_j and s_i == s_j and len(s_i) >= 3:
        return True
    return False

def _build_incidence_graph(valid_items: list[Any]) -> dict[int, set[int]]:
    n_items = len(valid_items)
    adj: dict[int, set[int]] = {i: set() for i in range(n_items)}
    endpoints = [_extract_endpoints(it) for it in valid_items]
    for i in range(n_items):
        s_i, o_i, steps_i = endpoints[i]
        for j in range(i + 1, n_items):
            s_j, o_j, steps_j = endpoints[j]
            if _are_endpoints_connected(s_i, o_i, steps_i, s_j, o_j, steps_j):
                adj[i].add(j)
                adj[j].add(i)
    return adj

def _evaluate_steiner_components(valid_items: list[Any], adj: dict[int, set[int]]) -> list[dict[str, Any]]:
    n_items = len(valid_items)
    inc_edges = [(i, j) for i, nbrs in adj.items() for j in nbrs if i < j]
    rx_g = rx.PyGraph()
    rx_g.add_nodes_from(list(range(n_items)))
    rx_g.add_edges_from_no_data(inc_edges)
    components = [list(c) for c in rx.connected_components(rx_g)]
    evaluated_comps = []
    for comp in components:
        comp_records = [valid_items[idx] for idx in comp]
        base_score = sum(it[2] for it in comp_records)
        comp_cost = sum(it[3] for it in comp_records)
        comp_set = set(comp)
        internal_edges = sum(len(adj[idx] & comp_set) for idx in comp) // 2
        comp_cpof_severity = sum(
            float(
                (_field(it[1], "metadata", {}) or {}).get("cpof_severity_prob")
                or (_field(it[1], "metadata", {}) or {}).get("cpof_severity")
                or 0.0
            )
            for it in comp_records
        )
        utility = base_score * (
            1.0
            + CANONICAL_CONSTANTS.epistemic_gain_trigger * float(internal_edges)
            + 0.50 * comp_cpof_severity
        )
        density = utility / max(1, comp_cost)
        evaluated_comps.append(
            {
                "indices": comp,
                "records": comp_records,
                "base_score": base_score,
                "cost": comp_cost,
                "edges": internal_edges,
                "utility": utility,
                "density": density,
            }
        )
    evaluated_comps.sort(key=lambda c: (c["density"], c["utility"]), reverse=True)
    return evaluated_comps

def _solve_knapsack_01_exact_or_fptas(
    values: np.ndarray,
    weights: np.ndarray,
    budget: int,
    eps: float = 0.02,
) -> list[int]:
    """V325 (Pillar 5B): Dokładny solver 0/1 Knapsack DP (B <= 8192) lub Ibarra-Kim FPTAS (B > 8192)."""
    n_items = int(len(values))
    if budget <= 0 or n_items == 0:
        return []
    fit = [i for i in range(n_items) if 0 < int(weights[i]) <= int(budget) and float(values[i]) > 0.0]
    if not fit:
        return []
    v_fit = np.ascontiguousarray([float(values[i]) for i in fit], dtype=np.float32)
    w_fit = np.ascontiguousarray([int(weights[i]) for i in fit], dtype=np.int32)
    try:
        picked_local = cpp23_knapsack_pack(v_fit, w_fit, int(budget))
        return [fit[idx] for idx in picked_local if 0 <= int(idx) < len(fit)]
    except (RuntimeError, OSError, AttributeError, ValueError) as exc:
        log_event("cognitive.retrieval.render", "DEBUG", "cpp23_knapsack_pack fallback to Python DP/FPTAS: %s", exc)

    m = len(fit)
    if budget <= 4096:
        dp = np.zeros(budget + 1, dtype=np.float64)
        keep = np.zeros((m, budget + 1), dtype=bool)
        for k in range(m):
            wi = int(w_fit[k])
            vi = float(v_fit[k])
            for b in range(budget, wi - 1, -1):
                cand = float(dp[b - wi]) + vi
                if cand > float(dp[b]):
                    dp[b] = cand
                    keep[k, b] = True
        rem = budget
        sel: list[int] = []
        for k in range(m - 1, -1, -1):
            wi = int(w_fit[k])
            if wi <= rem and keep[k, rem]:
                sel.append(fit[k])
                rem -= wi
        sel.reverse()
        return sel

    v_max = float(np.max(v_fit))
    if v_max <= 0.0:
        return []
    if m <= 48:
        scale_k = max(CANONICAL_CONSTANTS.numerical_eps, (eps * v_max) / max(1, m))
        v_scaled = [max(1, int(math.floor(float(v_fit[k]) / scale_k))) for k in range(m)]
        v_tot = sum(v_scaled)
        inf_w = budget + 1
        dp_w = [inf_w] * (v_tot + 1)
        dp_w[0] = 0
        keep_v = [[False] * (v_tot + 1) for _ in range(m)]
        for k in range(m):
            vs = v_scaled[k]
            wi = int(w_fit[k])
            for u in range(v_tot, vs - 1, -1):
                prev = dp_w[u - vs]
                if prev <= budget - wi and prev + wi < dp_w[u]:
                    dp_w[u] = prev + wi
                    keep_v[k][u] = True
        best_u = max((u for u in range(v_tot + 1) if dp_w[u] <= budget), default=0)
        sel = []
        u_rem = best_u
        for k in range(m - 1, -1, -1):
            if u_rem >= v_scaled[k] and keep_v[k][u_rem]:
                sel.append(fit[k])
                u_rem -= v_scaled[k]
        sel.reverse()
        return sel

    b_q = 2048
    w_q = [min(b_q, max(1, int(math.ceil(float(w_fit[k]) * b_q / float(budget))))) for k in range(m)]
    dp_q = np.zeros(b_q + 1, dtype=np.float64)
    keep_q = np.zeros((m, b_q + 1), dtype=bool)
    for k in range(m):
        wq = w_q[k]
        vi = float(v_fit[k])
        for b in range(b_q, wq - 1, -1):
            cand = float(dp_q[b - wq]) + vi
            if cand > float(dp_q[b]):
                dp_q[b] = cand
                keep_q[k, b] = True
    rem_q = b_q
    sel = []
    for k in range(m - 1, -1, -1):
        wq = w_q[k]
        if wq <= rem_q and keep_q[k, rem_q]:
            sel.append(fit[k])
            rem_q -= wq
    sel.reverse()
    return sel


def _pack_components_to_budget(evaluated_comps: list[dict[str, Any]], valid_items: list[Any], budget: int) -> list[Any]:
    if not valid_items or budget <= 0:
        return []
    n_valid = len(valid_items)
    comp_bonus = [1.0] * n_valid
    for comp_info in evaluated_comps:
        c_indices = comp_info.get("indices") or []
        edges = float(comp_info.get("edges", 0))
        base = max(1e-9, float(comp_info.get("base_score", 0.0)))
        util = float(comp_info.get("utility", base))
        mult = max(1.0, util / base) if edges > 0 or util > base else 1.0
        for idx in c_indices:
            if 0 <= int(idx) < n_valid:
                comp_bonus[int(idx)] = max(comp_bonus[int(idx)], mult)

    values = np.array([max(1e-6, float(it[2])) * comp_bonus[i] for i, it in enumerate(valid_items)], dtype=np.float32)
    weights = np.array([max(1, int(it[3])) for it in valid_items], dtype=np.int32)
    picked = _solve_knapsack_01_exact_or_fptas(values, weights, int(budget))
    packed = [valid_items[idx][1] for idx in picked]
    if not packed and valid_items and budget > 0:
        best_it = max(valid_items, key=lambda it: it[2])
        packed.append(best_it[1])
    return packed

def _extract_aspect_lemmas(text: str) -> set[str]:
    if not text:
        return set()
    stopwords = {"oraz", "dla", "jest", "jako", "przez", "or", "and", "the", "for", "with", "pod", "nad", "nie", "tak", "czy", "lub"}
    tokens = re.findall(r"\b[a-zA-Z0-9_\u0100-\u017F]{3,}\b", text.lower())
    # V273 T1 (F-113): lematy Morfeusza symetrycznie dla zapytania i rekordów —
    # pokrycie knapsacka liczone w jednej przestrzeni form kanonicznych.
    return {normalize_token(t) or t for t in tokens if t not in stopwords}

def _extract_item_lemmas(item: Any) -> set[str]:
    txt = " ".join([str(_field(item, k) or "") for k in ("subject", "predicate", "object", "value", "key", "text")])
    return _extract_aspect_lemmas(txt)

def pack_knapsack_01(
    records: list[Any],
    budget: int,
    query: str = "",
    now: float | None = None,
    compact: bool = False,
) -> list[Any]:
    if budget <= 0:
        return []
    records = knapsack_semantic_dedup(records)
    eff_records = _compact_records_if_needed(records, budget, compact)
    def _rank(r: Any) -> float:
        if not is_record_active(r, allow_reverification=True):
            return -5.0
        sc = _field(r, "score", None)
        if sc is not None and not hasattr(type(r), "model_fields"):
            return float(sc)
        return compute_record_rank(r, query=query, now=now)
    valid_items = [(idx, r, _rank(r), estimate_tokens(r)) for idx, r in enumerate(eff_records) if _rank(r) >= 0.0]
    if not valid_items:
        return []
    q_lemmas = _extract_aspect_lemmas(query)
    if q_lemmas:
        n_q = max(1, len(q_lemmas))
        values = np.zeros(len(valid_items), dtype=np.float32)
        weights = np.zeros(len(valid_items), dtype=np.int32)
        for i, (_idx, r_cand, r_score, c_i) in enumerate(valid_items):
            r_lemmas = _extract_item_lemmas(r_cand)
            cov_frac = float(len(r_lemmas & q_lemmas)) / float(n_q)
            values[i] = max(1e-6, float(r_score)) * (1.0 + CANONICAL_CONSTANTS.epistemic_gain_trigger * cov_frac)
            weights[i] = max(1, int(c_i))
        picked_indices = _solve_knapsack_01_exact_or_fptas(values, weights, int(budget))
        if picked_indices:
            packed_exact = [valid_items[idx][1] for idx in picked_indices]
            return list(sorted(packed_exact, key=lambda r: (1 if (_field(r, "metadata", None) or {}).get("junk_rank_penalty") else 0, -_rank(r))))  # F-118: partycja leksykograficzna nad rankiem
    adj = _build_incidence_graph(valid_items)
    evaluated_comps = _evaluate_steiner_components(valid_items, adj)
    packed = _pack_components_to_budget(evaluated_comps, valid_items, budget)
    return list(sorted(packed, key=lambda r: (1 if (_field(r, "metadata", None) or {}).get("junk_rank_penalty") else 0, -_rank(r))))


def pack_knapsack_01_soa(
    batch: Any,
    indices: Sequence[int],
    budget: int,
    query: str = "",
    *,
    eff_scores: np.ndarray | None = None,
    junk_mask: np.ndarray | None = None,
) -> tuple[list[int], int]:
    """Columnar zero-copy 0/1 Knapsack over CandidateSoABatch indices (returns (selected_indices, tokens_used))."""
    if budget <= 0 or not indices:
        return [], 0
    n_keys = len(batch.keys)
    n_subj = len(batch.subjects)
    n_pred = len(batch.predicates)
    n_obj = len(batch.objects)
    n_stat = len(batch.epistemic_statuses)
    n_tok = len(batch.token_counts)
    n_ts = len(batch.timestamps)
    n_scores = len(eff_scores) if eff_scores is not None else len(batch.fused_scores)

    dedup_best: dict[tuple[str, str, str], tuple[int, float, float, int]] = {}
    for raw_i in indices:
        idx = int(raw_i)
        if idx < 0 or idx >= n_keys:
            continue
        st = batch.epistemic_statuses[idx] if idx < n_stat else "active"
        if resolve_epistemic_status(st, default=EpistemicStatus.ACTIVE) in INACTIVE_STATUSES:
            continue
        rank = float(eff_scores[idx]) if eff_scores is not None and idx < n_scores else float(batch.fused_scores[idx])
        if rank < 0.0:
            continue
        subj = (batch.subjects[idx] if idx < n_subj else batch.keys[idx]).strip()
        pred = (batch.predicates[idx] if idx < n_pred else "stated_memory").strip()
        obj = (batch.objects[idx] if idx < n_obj else "").strip()
        toks = max(1, int(batch.token_counts[idx])) if idx < n_tok else 1
        ts = float(batch.timestamps[idx]) if idx < n_ts else 0.0
        triple = (subj.lower(), pred.lower(), obj.lower())
        prev = dedup_best.get(triple)
        if prev is None or (ts, rank) > (prev[1], prev[2]):
            dedup_best[triple] = (idx, ts, rank, toks)

    if not dedup_best:
        return [], 0
    valid = list(dedup_best.values())
    q_lemmas = _extract_aspect_lemmas(query)
    n_q = max(1, len(q_lemmas))
    values = np.zeros(len(valid), dtype=np.float32)
    weights = np.zeros(len(valid), dtype=np.int32)
    for pos, (idx, _ts, rank, toks) in enumerate(valid):
        cov_frac = 0.0
        if q_lemmas:
            subj = batch.subjects[idx] if idx < n_subj else ""
            pred = batch.predicates[idx] if idx < n_pred else ""
            obj = batch.objects[idx] if idx < n_obj else ""
            key = batch.keys[idx] if idx < n_keys else ""
            r_lemmas = _extract_aspect_lemmas(f"{subj} {pred} {obj} {key}")
            cov_frac = float(len(r_lemmas & q_lemmas)) / float(n_q)
        values[pos] = max(1e-6, float(rank)) * (1.0 + CANONICAL_CONSTANTS.epistemic_gain_trigger * cov_frac)
        weights[pos] = max(1, int(toks))

    picked_pos = _solve_knapsack_01_exact_or_fptas(values, weights, int(budget))
    if not picked_pos and valid:
        best_pos = max(range(len(valid)), key=lambda p: valid[p][2])
        picked_pos = [best_pos]

    selected_items = [valid[pos] for pos in picked_pos]
    selected_items.sort(
        key=lambda it: (1 if (junk_mask is not None and bool(junk_mask[it[0]])) else 0, -it[2]),
    )
    sel_indices = [it[0] for it in selected_items]
    tot_tokens = sum(it[3] for it in selected_items)
    return sel_indices, tot_tokens


def _steps_chain(record: Any) -> list[str]:
    """V218 W3: wyciaga nazwy krokow z rekordu SOP (dict albo obiekt). Fallback z pattern_signature/object: produkcyjny retrieval zwieca czolowaci"""
    for k in ("steps", "action_sequence"):
        steps = _field(record, k) or (_field(record, "metadata") or {}).get(k) or []
        if steps:
            break
    else:
        steps = []
    chain: list[str] = [
        str(_field(st, "tool_name", None) or _field(st, "tool", None) or _field(st, "name", None) or f"tool_{idx + 1}")
        for idx, st in enumerate(steps)
    ]
    if not chain:
        sig = str(_field(record, "pattern_signature", _field(record, "signature", "")) or "")
        if not sig:
            raw_obj = str(_field(record, "object", "") or "")
            if "signature:" in raw_obj:
                sig = raw_obj.split("signature:", 1)[1].split(";", 1)[0].strip()
            else:
                sig = raw_obj
        if "->" in sig:
            chain = [tok.strip() for tok in sig.split("->") if tok.strip()]
    return [c.split("(")[0] for c in chain]

def render_procedural_habit_section(record: Any) -> str:
    """V218 W3: sekcja [LEARNED PROCEDURAL HABIT (SOP)] dla kandydatow sop:*. Zwraca pusty string dla rekordow spoza przestrzeni sop:* (zero sydu n三相dków)."""
    key = str(_field(record, "key", _field(record, "procedure_id", _field(record, "subject", "")) or ""))
    if not key.startswith("sop"):
        return ""
    chain = _steps_chain(record)
    if not chain:
        return ""
    sig = str(_field(record, "pattern_signature", _field(record, "signature", "") or "") or "")
    numbered = " -> ".join(f"tool_{i}" if False else c for i, c in enumerate(chain, start=1))
    locked = " | ".join(f"step {i}: {c}" for i, c in enumerate(chain, start=1))
    sig_line = f"\n  sygnatura: {sig}" if sig else ""
    return (
        "[LEARNED PROCEDURAL HABIT (SOP)]\n"
        f"  {numbered}\n"
        f"  kroki: {locked}\n"
        f"  key: {key}{sig_line}\n"
        "  wykonaj sprawdzony nawyk bez ponownego eksplorowania planu."
    )

def sop_sections(records: list[Any]) -> list[str]:
    """V218 W3: ciag sekcji SOP dla rekordow sop:* w puli kandydatow."""
    return [sec for sec in (render_procedural_habit_section(r) for r in records) if sec]

def _collect_foraging_alerts(records: list[Any]) -> list[str]:
    foraging_alerts: list[str] = []
    seen_alert_entities: set[str] = set()
    for r in records:
        meta = dict(_field(r, "metadata", {}) or {})
        ent = str(_field(r, "subject", _field(r, "key", "")) or "").strip()
        if not ent:
            ent = str(_field(r, "target_entity", "")).strip()
        needs_reval = bool(_field(r, "needs_revalidation") or meta.get("needs_revalidation"))
        cpof_sev = float(
            _field(r, "cpof_severity_prob")
            or meta.get("cpof_severity_prob")
            or _field(r, "cpof_severity")
            or meta.get("cpof_severity")
            or 0.0
        )
        e_gain = float(_field(r, "epistemic_info_gain") or meta.get("epistemic_info_gain") or 0.0)
        conf_val = _field(r, "confidence") if _field(r, "confidence") is not None else meta.get("confidence", 1.0)
        try:
            conf = float(conf_val if conf_val is not None else 1.0)
        except (ValueError, TypeError):
            conf = 1.0
        if ent and ent not in seen_alert_entities:
            if e_gain > CANONICAL_CONSTANTS.epistemic_gain_trigger:
                seen_alert_entities.add(ent)
                foraging_alerts.append(
                    f"[ACTIVE INFERENCE FORAGING DIRECTIVE]: High epistemic curiosity (I_gain={e_gain:.2f}) on entity '{ent}'. Targeted hypothesis verification required."
                )
            elif cpof_sev >= 0.50 and conf < 0.65:
                seen_alert_entities.add(ent)
                foraging_alerts.append(
                    f"[EPISTEMIC FORAGING ALERT]: High topological risk on entity '{ent}' (CPoF={cpof_sev:.2f}, conf={conf:.2f}). Verify ground truth before destructive action."
                )
            elif needs_reval and conf < 0.65:
                seen_alert_entities.add(ent)
                foraging_alerts.append(f"[STALE DERIVATION NOTICE]: Record '{ent}' requires epistemic re-grounding (conf={conf:.2f}).")
    return foraging_alerts

def _clean_subject_label(subj: str) -> str:
    """V282: Zamienia wewnętrzne prefiksy przestrzeni kluczy na czytelny nagłówek tematyczny."""
    s = str(subj or "").strip()
    if not s:
        return s
    low = s.lower()
    if low.startswith("hermes:memory_md:"):
        topic = s[len("hermes:memory_md:"):].replace("_", " ").strip()
        return f"MEMORY.md / {topic}" if topic else "MEMORY.md"
    if low.startswith("hermes:user_md:"):
        topic = s[len("hermes:user_md:"):].replace("_", " ").strip()
        return f"USER.md / {topic}" if topic else "USER.md"
    for pref in ("fact:", "kv:", "concept:", "rule:", "sop:"):
        if low.startswith(pref):
            rest = s[len(pref):].strip()
            if rest:
                return rest
    return s


def _format_single_record_line(r: Any, max_object_chars: int, include_provenance: bool) -> str | None:
    raw_subj = str(_field(r, "subject", ""))
    subj = _clean_subject_label(raw_subj)
    pred = str(_field(r, "predicate", ""))
    obj = str(_field(r, "object", ""))
    store = str(_field(r, "source", ""))
    meta = dict(_field(r, "metadata", {}) or {})
    if pred.upper() == "SUPERSEDED_BY" or (raw_subj and raw_subj == obj) or not is_record_active(r, allow_reverification=True):
        return None
    if max_object_chars > 0 and len(obj) > max_object_chars:
        cut = obj.rfind(" ", 0, max_object_chars)
        if cut < int(max_object_chars * 0.6):
            cut = max_object_chars
        obj = obj[:cut].rstrip(" ,;:")
    prov_str = f" [{store}]" if (include_provenance and store) else ""
    path_steps = _field(r, "steps") or meta.get("steps")
    risk = _field(r, "risk_level") or meta.get("risk_level")
    impact = _field(r, "impact_type") or meta.get("impact_type")
    if path_steps and isinstance(path_steps, (list, tuple)):
        step_strs = [
            f"{_field(s, 'source', '')} -[{_field(s, 'predicate', '')}]-> {_field(s, 'target', '')}"
            for s in path_steps
        ]
        path_chain = " -> ".join(step_strs)
        risk_tag = f", ryzyko: {risk}" if risk else ""
        rel_label = f" -({pred})->" if (pred and pred not in ("stated_memory", "state_is")) else ""
        return f"• [{subj}]{rel_label} [{obj}] (ścieżka: {path_chain}{risk_tag}){prov_str}"
    elif impact:
        rel_label = f" -({pred})->" if pred else ""
        return f"• [{subj}]{rel_label} [{obj}] (typ: {impact}){prov_str}"
    elif store == "graph" and pred and pred not in ("stated_memory", "state_is") and not meta.get("dereferenced_from_kv"):
        return f"• [{subj}] -({pred})-> [{obj}]{prov_str}"
    elif pred and pred not in ("stated_memory", "state_is", "stated"):
        return f"• [{subj}] ({pred}) {obj}{prov_str}"
    else:
        return f"• [{subj}] {obj}{prov_str}"


def _format_epistemic_detail(r: Any) -> str:
    """V273 T2 (F-114): epistemologicznie pełny wid rekordu — fałszownik, zasięg, źródło,
    pewność, wynik rankingu. Renderowany TYLKO gdy knapsack ma wolny budżet, zamiast
    świecić 6% wypełnienia i głodzić agenta treścią."""
    meta = dict(_field(r, "metadata", {}) or {})
    bits: list[str] = []
    key = str(_field(r, "key", "") or "")
    if key:
        bits.append(f"klucz={key}")
    subj = str(_field(r, "subject", "") or "")
    if subj and subj != key:
        bits.append(f"podmiot={subj}")
    pred = str(_field(r, "predicate", "") or "")
    if pred and pred not in ("stated_memory", "state_is"):
        bits.append(f"predykat={pred}")
    src_type = str(_field(r, "source_type", "") or meta.get("source_type") or "")
    if src_type:
        bits.append(f"źródło={src_type}")
    try:
        bits.append(f"pewność={resolve_confidence(_field(r, 'confidence', None), default=MISSING_CONFIDENCE_DEFAULT):.2f}")
    except (TypeError, ValueError) as exc:
        log_event("cognitive.retrieval.render", "DEBUG", "confidence format skipped: %s", exc)
    try:
        bits.append(f"wynik={float(_field(r, 'score', 0.0) or 0.0):.3f}")
    except (TypeError, ValueError) as exc:
        log_event("cognitive.retrieval.render", "DEBUG", "score format skipped: %s", exc)
    falsifier = meta.get("falsifier") or _field(r, "falsifier") or (f"contradictory_observation({key})" if key else "")
    if falsifier:
        bits.append(f"fałszownik={str(falsifier)[:180]} | tryb=Popper-falsifiable")
    reach = meta.get("reach") or _field(r, "reach") or ("global_verified_memory" if key else "")
    if reach:
        bits.append(f"zasięg={str(reach)[:60]}")
    channels = _field(r, "channels")
    if channels:
        bits.append("kanały=" + ",".join(sorted(str(c) for c in channels)[:6]))
    try:
        status = record_epistemic_status(r).value
    except ValueError:
        status = EpistemicStatus.ACTIVE.value
    if status:
        bits.append(f"status={status}")
    if not bits:
        return ""
    return "  ↩ " + " | ".join(bits)

class EpistemicCoherenceWitness:
    """V239/V320: ConflictArbiter-backed pre-admission coherence gate and pairwise cosine scorer."""

    @staticmethod
    def _mean_pairwise_cosine(records: list[Any]) -> float:
        m = len(records)
        if m < 2:
            return 1.0
        vecs: list[Any] = []
        dims: set[int] = set()
        for r in records:
            v = _field(r, "vector", None)
            if v is not None and isinstance(v, (list, tuple, np.ndarray)) and len(v) >= 4:
                vecs.append(v)
                dims.add(len(v))
        if len(vecs) == m and len(dims) == 1:
            mat = np.asarray(vecs, dtype=np.float64)
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            valid = norms[:, 0] > CANONICAL_CONSTANTS.numerical_eps
            if bool(np.all(valid)):
                unit = mat / norms
                sim = np.clip(unit @ unit.T, 0.0, 1.0)
                idx_i, idx_j = np.triu_indices(m, k=1)
                mean_cos = float(np.mean(sim[idx_i, idx_j]))
            else:
                mean_cos = 0.0
        else:
            bags = [_record_text_tokens(r) for r in records]
            pair_sims = [
                _bag_cosine(bags[i], bags[j])
                for i in range(m)
                for j in range(i + 1, m)
            ]
            mean_cos = float(sum(pair_sims) / max(1, len(pair_sims)))
        texts = {str(_field(r, "object", _field(r, "value", "")) or "").strip() for r in records}
        if len(texts) > 1 and mean_cos >= 1.0:
            mean_cos = 0.9999
        return max(0.0, min(1.0, mean_cos))

    @staticmethod
    def _extract_fields(rec: Any) -> tuple[str, str, float, dict[str, Any], str, str]:
        meta = dict(_field(rec, "metadata", {}) or {})
        key = str(_field(rec, "key", _field(rec, "subject", "")) or "").strip()
        val = str(_field(rec, "value", _field(rec, "object", "")) or "").strip()
        raw_conf = _field(rec, "confidence", meta.get("confidence", 1.0))
        conf = float(raw_conf if raw_conf is not None else 1.0)
        pred = str(_field(rec, "predicate", "") or meta.get("predicate", "")).strip().lower()
        root = entity_root(key) or (key.split(":")[1] if ":" in key else key)
        if "source_type" not in meta and _field(rec, "source_type", None):
            meta["source_type"] = _field(rec, "source_type")
        if "subject" not in meta and _field(rec, "subject", None):
            meta["subject"] = _field(rec, "subject")
        if pred and "predicate" not in meta:
            meta["predicate"] = pred
        return key, val, conf, meta, pred, root

    @staticmethod
    def _effective_slot(key: str) -> str:
        clean = str(key or "").strip()
        if clean.lower().endswith(":note"):
            clean = clean[:-5].strip()
        return clean.rsplit(":", 1)[-1].strip().lower() if ":" in clean else ""

    @staticmethod
    def _key_topic(key: str) -> str:
        """V346: ':note'-agnostic topic identity: the key with its trailing slot removed.

        The technical ':note' suffix is stripped BEFORE the slot is cut off, so
        'fact:r53:svc:port:note' and 'fact:r53:svc:port' resolve to topic 'fact:r53:svc'
        (slot 'port') while 'fact:r53:svc_a:port' vs 'fact:r53:svc_b:port' stay DIFFERENT
        topics. The trailing segment is only cut when it IS a functional slot: otherwise it
        is part of the entity name ('fact:x:svc_a' holding inline 'port=' attrs must not be
        merged with 'fact:x:svc_b'). The namespace is kept so two namespaces never merge.
        """
        clean = str(key or "").strip()
        if clean.lower().endswith(":note"):
            clean = clean[:-5].strip()
        parts = [p for p in clean.split(":") if p.strip()]
        if len(parts) >= 3 and parts[-1].strip().lower() in _EFFECTIVE_FUNCTIONAL_ATTRS:
            return ":".join(parts[:-1]).strip().lower()
        return clean.lower()

    @classmethod
    def _shares_topic(
        cls,
        k_a: str,
        meta_a: dict[str, Any],
        k_b: str,
        meta_b: dict[str, Any],
    ) -> tuple[bool, str]:
        """V346: do two records talk about the same subject/topic (':note'-agnostic)?

        Returns (match, label).
        * both sides declare a metadata subject: the ':note'-stripped subjects are compared
          through ``entity_root`` (so 'svc:gateway:primary' and 'svc:gateway:replica' share
          the root 'svc:gateway'), and they must agree;
        * exactly one side declares one: it must agree with the other record's coordinate
          root or with its fine-grained ':note'-stripped key topic;
        * neither declares a subject: the two ':note'-stripped key topics must be equal.
          The coordinate root is NOT used here — it collapses every key under one namespace
          prefix ('fact:r53:svc_a:port' and 'fact:r53:svc_b:port' both to 'fact:r53') and
          would fabricate contradictions between different entities.
        """
        sub_a = str(meta_a.get("subject") or "").strip().lower()
        sub_b = str(meta_b.get("subject") or "").strip().lower()
        if sub_a.endswith(":note"):
            sub_a = sub_a[:-5].strip()
        if sub_b.endswith(":note"):
            sub_b = sub_b[:-5].strip()
        er_a = entity_root(sub_a) if sub_a else ""
        er_b = entity_root(sub_b) if sub_b else ""
        if sub_a and sub_b:
            if er_a and er_b and er_a.lower() == er_b.lower():
                return True, er_a
            return False, ""
        if sub_a or sub_b:
            declared = er_a if sub_a else er_b
            other_key = k_b if sub_a else k_a
            other_topics = {str(c).strip().lower() for c in (entity_root(other_key), cls._key_topic(other_key)) if c}
            if declared and declared.lower() in other_topics:
                return True, declared
            return False, ""
        topic_a = cls._key_topic(k_a)
        topic_b = cls._key_topic(k_b)
        if topic_a and topic_a == topic_b:
            return True, topic_a
        return False, ""

    @classmethod
    def _extract_attr_map(cls, key: str, val: str) -> dict[str, str]:
        attrs: dict[str, str] = {}
        raw_val = str(val or "")
        for attr_name, attr_val in _INLINE_KV_RE.findall(raw_val):
            attr_low = attr_name.strip().lower()
            if attr_low in _EFFECTIVE_FUNCTIONAL_ATTRS:
                attrs[attr_low] = normalize_stored_text(attr_val).strip().lower()
        slot = cls._effective_slot(key)
        if slot in _EFFECTIVE_FUNCTIONAL_ATTRS and slot not in attrs:
            norm_scalar = normalize_stored_text(raw_val).strip().lower()
            if norm_scalar and not attrs:
                attrs[slot] = norm_scalar
        return attrs

    @classmethod
    def _functional_slot_revision_note(
        cls,
        k_a: str,
        k_b: str,
        meta_a: dict[str, Any],
        meta_b: dict[str, Any],
        val_a: str,
        val_b: str,
    ) -> str:
        """C2-T1/V346: sprzeczne wartości w tym samym slocie funkcjonalnym (wspólny temat
        encji, ogon klucza bez :note ∈ FUNCTIONAL_SLOTS) = konflikt BEZ słów-wytrychów."""
        v_a = normalize_stored_text(str(val_a or "")).strip().lower()
        v_b = normalize_stored_text(str(val_b or "")).strip().lower()
        if not v_a or not v_b or v_a == v_b:
            return ""
        shares, topic = cls._shares_topic(k_a, meta_a, k_b, meta_b)
        if not shares:
            return ""
        slot_a = cls._effective_slot(k_a)
        slot_b = cls._effective_slot(k_b)
        if not slot_a or slot_a != slot_b or slot_a not in FUNCTIONAL_SLOTS:
            return ""
        return (
            f"Rewizja wartości w slocie funkcjonalnym '{slot_a}' encji '{topic}': "
            f"'{val_a[:64]}' vs '{val_b[:64]}' (functional_slot_revision)."  # Non-vector slice: note preview
        )

    @classmethod
    def _attribute_collision_note(
        cls,
        k_a: str,
        k_b: str,
        meta_a: dict[str, Any],
        meta_b: dict[str, Any],
        val_a: str,
        val_b: str,
    ) -> str:
        """Detects differing values on the same functional attribute for a shared topic.

        V346: the topic test is ':note'-aware and fine-grained (see ``_shares_topic``), so
        'fact:r53:svc:port' vs 'fact:r53:svc:port:note' with different port values is a
        contradiction while two different entities never are.
        """
        attrs_a = cls._extract_attr_map(k_a, val_a)
        attrs_b = cls._extract_attr_map(k_b, val_b)
        if not attrs_a or not attrs_b:
            return ""
        shares, topic = cls._shares_topic(k_a, meta_a, k_b, meta_b)
        if not shares:
            return ""
        for attr in sorted(attrs_a.keys() & attrs_b.keys()):
            if attrs_a[attr] != attrs_b[attr]:
                return (
                    f"Sprzeczność atrybutu '{attr}' encji '{topic}': "
                    f"'{attrs_a[attr]}' vs '{attrs_b[attr]}' (attribute_collision)."
                )
        return ""

    @classmethod
    def _detect_pair_conflict(
        cls,
        established: Any,
        candidate: Any,
        arbiter: ConflictArbiter,
    ) -> tuple[bool, str]:
        k_a, val_a, conf_a, meta_a, pred_a, root_a = cls._extract_fields(established)
        k_b, val_b, conf_b, meta_b, pred_b, root_b = cls._extract_fields(candidate)
        if not k_a or not k_b:
            return False, ""
        if (
            k_a != k_b
            and root_a
            and root_b
            and root_a != root_b
            and (k_a.startswith("mnemosyne:") or k_b.startswith("mnemosyne:"))
        ):
            return False, ""
        if k_a != k_b and EpistemicCoordinate.from_key(k_a) != EpistemicCoordinate.from_key(k_b):
            if root_a and root_a == root_b and pred_a and pred_b:
                if causal_predicate_polarity(pred_a) * causal_predicate_polarity(pred_b) < 0:
                    return (
                        True,
                        f"Sprzeczność polarności przyczynowej w encji '{root_a}': '{pred_a}' vs '{pred_b}'.",
                    )
            rev_note = cls._functional_slot_revision_note(k_a, k_b, meta_a, meta_b, val_a, val_b)
            if rev_note:
                return True, rev_note
            attr_note = cls._attribute_collision_note(k_a, k_b, meta_a, meta_b, val_a, val_b)
            if attr_note:
                return True, attr_note
            if not (
                _CONFLICT_CUE_WORDS.intersection(_CUE_TOKEN_RE.findall(val_a.lower()))
                or _CONFLICT_CUE_WORDS.intersection(_CUE_TOKEN_RE.findall(val_b.lower()))
            ):
                return False, ""
        arb_res = arbiter.arbitrate(
            key=k_b,
            val=val_b,
            confidence=conf_b,
            metadata=meta_b,
            existing_items={k_a: {"value": val_a, "confidence": conf_a, "metadata": meta_a}},
        )
        if arb_res.is_conflict or arb_res.is_belief_revision:
            return (
                True,
                f"Sprzeczność epistemiczna ('{k_a}'='{val_a[:64]}' vs '{k_b}'='{val_b[:64]}', reason={arb_res.reason}).",  # Non-vector slice: note preview
            )
        if (
            k_a == k_b
            and not EpistemicDecisionKernel.is_multi_valued_slot(EpistemicCoordinate.from_key(k_a))
            and normalize_stored_text(val_a).strip() != normalize_stored_text(val_b).strip()
        ):
            return (
                True,
                f"Sprzeczność wartości na kluczu funkcjonalnym '{k_a}': '{val_a[:64]}' vs '{val_b[:64]}'.",  # Non-vector slice: note preview
            )
        if root_a and root_a == root_b and pred_a and pred_b:
            if causal_predicate_polarity(pred_a) * causal_predicate_polarity(pred_b) < 0:
                return (
                    True,
                    f"Sprzeczność polarności przyczynowej w encji '{root_a}': '{pred_a}' vs '{pred_b}'.",
                )
        return False, ""

    @classmethod
    def admit_coherent_winners(
        cls,
        records: list[Any],
        arbiter: ConflictArbiter | None = None,
    ) -> tuple[list[Any], float, list[str], list[str]]:
        """Filters contradicting lower-priority records BEFORE context admission using ConflictArbiter."""
        if not records:
            return [], 1.0, [], []
        eff_arbiter = arbiter or ConflictArbiter()
        has_scores = any(float(_field(r, "score", 0.0) or 0.0) > 0.0 for r in records)

        def _priority(rec: Any) -> tuple[float, float]:
            sc = float(_field(rec, "score", 0.0) or 0.0)
            cf = float(_field(rec, "confidence", 1.0) if _field(rec, "confidence", None) is not None else 1.0)
            return (sc, cf) if has_scores else (cf, 0.0)

        ordered = sorted(records, key=_priority, reverse=True)
        admitted: list[Any] = []
        notes: list[str] = []
        suppressed_keys: list[str] = []
        conflicts = 0
        for rec in ordered:
            meta = dict(_field(rec, "metadata", {}) or {})
            k = str(_field(rec, "key", _field(rec, "subject", "")) or "")
            stale_prem = meta.get("jtms_stale_premise") or _field(rec, "jtms_stale_premise")
            try:
                st_enum = record_epistemic_status(rec)
            except ValueError:
                st_enum = EpistemicStatus.ACTIVE
            if stale_prem or st_enum in (EpistemicStatus.NEEDS_REVERIFICATION, EpistemicStatus.FALSIFIED):
                conflicts += 1
                notes.append(f"Rekord '{k}' opiera się na niepewnej przesłance '{stale_prem or 'unknown'}' (status: {st_enum.value}).")
            contradicted = False
            for prev_rec in admitted:
                is_conf, note = cls._detect_pair_conflict(prev_rec, rec, eff_arbiter)
                if is_conf:
                    contradicted = True
                    conflicts += 1
                    suppressed_keys.append(k)
                    notes.append(note)
                    break
            if not contradicted:
                admitted.append(rec)

        mean_cos = cls._mean_pairwise_cosine(admitted if len(admitted) >= 2 else records)
        score = max(0.0, min(1.0, mean_cos * (1.0 - CANONICAL_CONSTANTS.quarter_weight * conflicts)))
        return admitted, round(score, 4), notes, suppressed_keys

    @classmethod
    def inspect(
        cls,
        records: list[Any],
        arbiter: ConflictArbiter | None = None,
    ) -> tuple[float, list[str]]:
        if not records:
            return 1.0, []
        eff_arbiter = arbiter or ConflictArbiter()
        notes: list[str] = []
        conflicts = 0
        prior_records: list[Any] = []
        for r in records:
            meta = dict(_field(r, "metadata", {}) or {})
            k = str(_field(r, "key", _field(r, "subject", "")) or "")
            stale_prem = meta.get("jtms_stale_premise") or _field(r, "jtms_stale_premise")
            try:
                st_enum = record_epistemic_status(r)
            except ValueError:
                st_enum = EpistemicStatus.ACTIVE
            if stale_prem or st_enum in (EpistemicStatus.NEEDS_REVERIFICATION, EpistemicStatus.FALSIFIED):
                conflicts += 1
                notes.append(f"Rekord '{k}' opiera się na obalonej/niepewnej przesłance '{stale_prem or 'unknown'}' (status: {st_enum.value}).")
            for prev_rec in prior_records:
                is_conf, note = cls._detect_pair_conflict(prev_rec, r, eff_arbiter)
                if is_conf:
                    conflicts += 1
                    notes.append(note)
                    break
            prior_records.append(r)
        mean_cos = cls._mean_pairwise_cosine(records)
        score = max(0.0, min(1.0, mean_cos * (1.0 - CANONICAL_CONSTANTS.quarter_weight * conflicts)))
        return round(score, 4), notes

def render_context_block(
    records: list[Any],
    max_object_chars: int = 1200,
    max_total_chars: int = 6000,
    include_provenance: bool = False,
    detail: bool = False,
    system2_plan: Any | None = None,
    epistemic_decision: str = "ADMIT",
    pre_coherence_notes: list[str] | None = None,
) -> str:
    """Buduje sformatowany markdown bloku kontekstu."""
    if not records:
        return ""
    lines = ["## ATLAS Memory Context"]
    lines.extend(_collect_foraging_alerts(records))
    if pre_coherence_notes is not None:
        coherence_notes = list(pre_coherence_notes)
    else:
        _, coherence_notes = EpistemicCoherenceWitness.inspect(records)
    if epistemic_decision == "CONFLICT_ESCALATE":
        lines.append("[EPISTEMIC CONFLICT ESCALATE: contradictory beliefs detected — manual verification required]")
    for note in coherence_notes:
        lines.append(f"[EPISTEMIC COHERENCE NOTE: {note}]")
    habit_sections = sop_sections(records)
    if habit_sections:
        lines.append(habit_sections[0])
    eff_detail = detail or (
        max_total_chars > 0
        and sum(len(str(_field(r, "object", "") or "")) for r in records) < int(max_total_chars * 0.50)
    )
    for r in records:
        formatted_line = _format_single_record_line(r, max_object_chars, include_provenance)
        if formatted_line:
            lines.append(formatted_line)
            meta = dict(_field(r, "metadata", {}) or {})
            causal_links = _field(r, "causal_links") or meta.get("causal_links") or []
            if isinstance(causal_links, (list, tuple)):
                for cl in causal_links[:4]:
                    src_e = _field(cl, "source", "")
                    pred_e = _field(cl, "predicate", "")
                    tgt_e = _field(cl, "target", "")
                    if src_e and pred_e and tgt_e:
                        conf_e = resolve_confidence(_field(cl, "confidence", None), default=MISSING_CONFIDENCE_DEFAULT)
                        risk_e = float(_field(cl, "risk", 0.0) or 0.0)
                        lines.append(
                            f"  └─ Causal Links: {src_e} --[{pred_e}]--> {tgt_e} (conf={conf_e:.2f}, risk={risk_e:.2f})"
                        )
            if eff_detail:
                detail_line = _format_epistemic_detail(r)
                if detail_line:
                    lines.append(detail_line)
    sys2_block = ""
    if system2_plan is not None:
        p_acts = _field(system2_plan, "optimal_policy_actions", None) or []
        if p_acts:
            g_val = float(_field(system2_plan, "expected_free_energy_G", 0.0) or 0.0)
            info_g = float(_field(system2_plan, "epistemic_info_gain", 0.0) or 0.0)
            haz_c = float(_field(system2_plan, "hazard_cost", 0.0) or 0.0)
            sys2_block = (
                "\n### [SYSTEM-2 ACTIVE INFERENCE & COUNTERFACTUAL GUARD]\n"
                f"- Optimal Policy: {' -> '.join(str(a) for a in p_acts[:3])} "
                f"(G(pi*)={g_val:.4f}, InfoGain={info_g:.4f}, Hazard={haz_c:.4f})"
            )
    result = "\n".join(lines)
    budget_body = max(0, max_total_chars - len(sys2_block)) if (max_total_chars > 0 and sys2_block) else max_total_chars
    if budget_body > 0 and len(result) > budget_body:
        cut_idx = result.rfind("\n", 0, budget_body)
        if cut_idx > len("## ATLAS Memory Context"):
            result = result[:cut_idx]
        else:
            result = result[:budget_body]
    return result + sys2_block

