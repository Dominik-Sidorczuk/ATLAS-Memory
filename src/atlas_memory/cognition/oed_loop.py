"""Ring 3 (cognition): Autonomous Active OED Experimental Loop (V360).

Ring 3 speaks the typed bus only. Causal edges leave as a ``pa.Table`` under
``substrate.arrow_causal.CAUSAL_EDGE_ARROW_SCHEMA`` (built by
``substrate.arrow_causal.causal_edges_from_graph``), the closed
observation leaves as a frozen ``bus.OedObservationResult``, and the epistemic frontier is
owned by ``ActiveSensingEngine``: entries are read through ``snapshot_open_frontier()`` and
released through ``close_frontier()``/``pop_frontier_entry()`` -- never popped from here.
"""
from __future__ import annotations

import math
import re
import threading
import time
from collections.abc import Sequence
from typing import Any, Final

import msgspec
import pyarrow as pa

from atlas_memory.math.causal_bn import (
    compile_causal_bayes_net,
    evaluate_oed_observation,
    format_oed_next_probe,
    rank_oed_experiments,
)
from atlas_memory.spec.bus import ConfidenceUpdate, OedObservationResult, OedProbeRecommendation, RecallReceipt
from atlas_memory.spec.protocols import emit_log_event as log_event
from atlas_memory.substrate.arrow_causal import CAUSAL_EDGE_ARROW_SCHEMA, causal_edges_from_graph
from atlas_memory.substrate.write_tx import execute_confidence_update

_OED_COST_ANOMALY_LOCK = threading.Lock()
_OED_COST_ANOMALY_COUNT = 0

#: Namespaces that are never causal evidence (self-model / engine-internal nodes).
_OED_BLOCKED_PREFIXES: Final[tuple[str, ...]] = ("self:", "atlas:", "module:")
#: Tokens that carry no domain signal when a focus node has to be fuzzy-matched.
_FOCUS_STOPWORDS: Final[frozenset[str]] = frozenset(
    {"obs", "fact", "user", "obserwacja", "atlas", "mnemosyne"}
)
#: Prior entropy of an unresolved binary hypothesis: the frontier's own uncertainty.
_FRONTIER_PRIOR_ENTROPY_NATS: Final[float] = math.log(2.0)
#: A reduction below this never releases a probe-selected frontier inquiry.
_FRONTIER_CLOSE_MIN_RATIO: Final[float] = 0.20


def get_oed_cost_anomaly_count() -> int:
    """Return the number of anomalously cheap OED recommendations observed process-wide."""
    with _OED_COST_ANOMALY_LOCK:
        return _OED_COST_ANOMALY_COUNT


def reset_oed_cost_anomaly_count() -> None:
    """Reset the process-wide anomalously cheap OED recommendation count."""
    global _OED_COST_ANOMALY_COUNT
    with _OED_COST_ANOMALY_LOCK:
        _OED_COST_ANOMALY_COUNT = 0


def _str_column(table: pa.Table, name: str) -> tuple[str, ...]:
    """One string column of an edge table as immutable strings (columnar read, no row export)."""
    return tuple(str(value) for value in table.column(name).to_numpy(zero_copy_only=False))


def _numeric_column(table: pa.Table, name: str) -> tuple[float, ...]:
    """One numeric column of an edge table as immutable floats (no row export)."""
    return tuple(float(value) for value in table.column(name).to_numpy(zero_copy_only=False))


def _binary_entropy_nats(p_true: float) -> float:
    """Binary posterior entropy H(p) in nats (round-off safe at both poles)."""
    p = max(1e-12, min(1.0 - 1e-12, float(p_true)))
    return float(-(p * math.log(p) + (1.0 - p) * math.log(1.0 - p)))


def _resolve_focus_seeds(nx_g: Any, focus_nodes: Sequence[str]) -> tuple[str, ...]:
    """Exact focus nodes first ('akwarium:obserwacja:no2' names); token fuzzy-match otherwise."""
    exact = tuple(
        dict.fromkeys(
            str(node).strip()
            for node in (focus_nodes or ())
            if str(node).strip() and str(node).strip() in nx_g
        )
    )
    if exact or not focus_nodes:
        return exact
    low_map = {str(node).strip().lower() for node in focus_nodes if str(node).strip()}
    for node in focus_nodes:
        for part in re.findall(r"[^\W_]{3,}", str(node or "").lower()):
            if part not in _FOCUS_STOPWORDS:
                low_map.add(part)
    return tuple(dict.fromkeys(str(name) for name in nx_g.nodes() if str(name).lower() in low_map))


def extract_causal_edges_from_graph(
    graph_store: Any,
    limit: int = 24,
    focus_nodes: Sequence[str] = (),
) -> pa.Table:
    """Extracts a bounded causal edge table around ``focus_nodes`` (2-hop O(deg)).

    The return is the canonical ``CAUSAL_EDGE_ARROW_SCHEMA`` table: the predicate and its
    derived polarity ride along, so ``compile_causal_bayes_net`` compiles
    INHIBITS/MITIGATES as suppressors instead of positive Noisy-OR activators. Focus and
    boundary resolution stay local (Ring 3 owns the seed choice) while the table itself is
    closed by ONE call to ``causal_edges_from_graph`` -- the Arrow layer finalizes the columns
    through ``causal_edge_columns``, so this module never builds row tuples.
    """
    nx_g = getattr(graph_store, "nx_graph", None) if graph_store is not None else None
    if nx_g is None or not hasattr(nx_g, "edges"):
        return CAUSAL_EDGE_ARROW_SCHEMA.empty_table()
    return causal_edges_from_graph(
        graph_store,
        focus_nodes=_resolve_focus_seeds(nx_g, focus_nodes),
        limit=int(limit),
        excluded_prefixes=_OED_BLOCKED_PREFIXES,
    )


def _select_top_oed_rec(recs: Sequence[OedProbeRecommendation], sensing: Any | None = None) -> OedProbeRecommendation:
    """Selects top I(theta;y|a)/max(0.5, cost) probe and logs WARNING on anomalous cost < 0.5."""
    global _OED_COST_ANOMALY_COUNT
    for rec in recs:
        raw_cost = float(rec.cost)
        if raw_cost < 0.5:
            log_event(
                "cognition.oed_loop",
                "WARNING",
                "OED anomalous cost < 0.5 clamped to 0.5 (probe=%s, raw_cost=%.4f)",
                rec.probe or "unknown",
                raw_cost,
            )
            with _OED_COST_ANOMALY_LOCK:
                _OED_COST_ANOMALY_COUNT += 1
            if sensing is not None and hasattr(sensing, "_oed_cost_anomaly_count"):
                sensing._oed_cost_anomaly_count = int(sensing._oed_cost_anomaly_count or 0) + 1
    return max(recs, key=lambda r: (float(r.info_gain_nats) / max(0.5, float(r.cost)), float(r.score)))


def select_next_oed_probe_for_sensing(
    sensing: Any,
    *,
    engine: Any,
    u_epist_nats: float,
    regime: str,
    token_budget: int = 1500,
) -> OedProbeRecommendation | None:
    """Selects top-1 I(theta;y|a)/cost probe when u_epist_nats > 0.85, open frontier > 0, regime != CRYSTALLIZED."""
    t0 = time.perf_counter()
    if str(regime or "").strip().upper() == "CRYSTALLIZED" or float(u_epist_nats) <= 0.85:
        return None
    open_inqs = sensing.snapshot_open_frontier()
    if not open_inqs:
        return None
    focus_nodes: list[str] = []
    for inq in open_inqs[:4]:
        for ent in inq.missing_or_conflicting_entities or ():
            es = str(ent).strip()
            if es and es not in focus_nodes:
                focus_nodes.append(es)
        for tok in str(inq.query or "").split():
            ts = tok.strip(".,:;!?()[]{}")
            if len(ts) >= 3 and ts not in focus_nodes:
                focus_nodes.append(ts)
    edges = extract_causal_edges_from_graph(
        getattr(engine, "graph", None) if engine is not None else None,
        limit=24,
        focus_nodes=focus_nodes,
    )
    if edges.num_rows == 0:
        return None
    sources = _str_column(edges, "source")
    targets = _str_column(edges, "target")
    dst_nodes = list(dict.fromkeys(targets))
    out_deg: dict[str, int] = {}
    in_deg: dict[str, int] = {}
    parents: dict[str, set[str]] = {}
    for s_n, t_n in zip(sources, targets, strict=True):
        out_deg[s_n] = out_deg.get(s_n, 0) + 1
        in_deg[t_n] = in_deg.get(t_n, 0) + 1
        parents.setdefault(t_n, set()).add(s_n)
    eff_target = ""
    dst_set = set(dst_nodes)
    for inq in open_inqs:
        q_low = str(inq.query or "").lower()
        for cand in (str(ent) for ent in inq.missing_or_conflicting_entities or ()):
            if cand in dst_set:
                eff_target = cand
                break
        if not eff_target:
            eff_target = next((dn for dn in dst_nodes if dn.lower() in q_low), "")
        if eff_target:
            break
    if not eff_target:
        eff_target = targets[0]
    probes = list(
        dict.fromkeys(
            node
            for s_n, t_n in zip(sources, targets, strict=True)
            for node in (s_n, t_n)
            if node != eff_target and not node.startswith("self:")
        )
    )[:8]
    if not probes:
        return None
    target_parents = parents.get(eff_target, set())
    costs = {p: round(1.0 + 0.35 * out_deg.get(p, 0) + (0.0 if p in target_parents else 0.75), 3) for p in probes}
    hazards = {p: round(min(0.85, 0.05 * out_deg.get(p, 0) + 0.02 * in_deg.get(p, 0)), 4) for p in probes}
    bn = compile_causal_bayes_net(edges)
    recs = rank_oed_experiments(bn, target=eff_target, candidate_probes=probes, costs=costs, hazards=hazards)
    if not recs:
        return None
    top = _select_top_oed_rec(recs, sensing=sensing)
    if float(top.info_gain_nats) <= 0.0:
        return None
    out = format_oed_next_probe(top, eff_target, token_budget=int(token_budget))
    recommendation = OedProbeRecommendation(
        probe=out.probe,
        target=eff_target,
        info_gain_nats=float(out.info_gain_nats),
        cost=float(out.cost),
        hazard=float(out.hazard),
        score=float(out.score),
        probe_line=out.probe_line,
        latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        inquiry_ids=tuple(str(inq.inquiry_id) for inq in open_inqs if inq.inquiry_id),
        edges=edges,
        token_budget=int(token_budget),
    )
    sensing.remember_oed_probe(recommendation)
    return recommendation


def maybe_inject_oed_probe(
    res: RecallReceipt,
    *,
    sensing: Any,
    engine: Any,
    u_epist_nats: float,
    regime: str,
    token_budget: int = 1500,
) -> RecallReceipt:
    """Injects concise [OED:NEXT_PROBE] directive into a frozen RecallReceipt."""
    eff_reg = str(regime or "CRYSTALLIZED")
    if hasattr(sensing, "select_next_oed_probe"):
        oed_p = sensing.select_next_oed_probe(
            engine=engine,
            u_epist_nats=float(u_epist_nats),
            regime=eff_reg,
            token_budget=int(token_budget),
        )
    else:
        oed_p = select_next_oed_probe_for_sensing(
            sensing,
            engine=engine,
            u_epist_nats=float(u_epist_nats),
            regime=eff_reg,
            token_budget=int(token_budget),
        )
    if oed_p is None:
        return res
    probe_line = str(oed_p.probe_line or "").strip()
    new_ctx = res.context_block
    if probe_line:
        prev_ctx = str(res.context_block or "").strip()
        new_ctx = f"{prev_ctx}\n{probe_line}".strip() if prev_ctx else probe_line
    return msgspec.structs.replace(res, oed_next_probe=oed_p, context_block=new_ctx)


def _binarize_observation(value: Any, confidence: float, observed_state: int | None) -> int:
    """Maps the committed value onto a binary probe state (explicit state wins)."""
    if observed_state is not None:
        return 1 if int(observed_state) > 0 else 0
    val_low = str(value or "").strip().lower()
    if val_low in ("1", "true", "yes", "high", "active", "confirmed", "ok", "present", "detected"):
        return 1
    if val_low in ("0", "false", "no", "low", "inactive", "absent", "none", "error", "failed", "failure", "offline", "down", "timeout", "degraded", "broken"):
        return 0
    return 1 if float(confidence) >= 0.5 else 0


def _posterior_observation(
    target: str,
    probe: str,
    observed_state: int,
    confidence: float,
) -> OedObservationResult:
    """Entropy reduction of a frontier resolution without any causal BN in the picture.

    An open inquiry IS the maximal binary uncertainty (``ln 2`` nats); the committed
    observation collapses it onto the recorded posterior ``p(1) = confidence``. The numbers
    are computed from the data that exists -- no edge, CPT or entropy value is invented --
    and ``status`` keeps them distinguishable from a Bayes-net measurement.
    """
    posterior = max(0.0, min(1.0, float(confidence)))
    h_after = _binary_entropy_nats(posterior)
    reduction = max(0.0, _FRONTIER_PRIOR_ENTROPY_NATS - h_after)
    return OedObservationResult(
        status="no_causal_bn",
        target=str(target),
        probe=str(probe),
        observed_state=int(observed_state),
        entropy_before_nats=round(_FRONTIER_PRIOR_ENTROPY_NATS, 6),
        entropy_after_nats=round(h_after, 6),
        entropy_reduction_nats=round(reduction, 6),
        entropy_reduction_ratio=round(min(1.0, reduction / _FRONTIER_PRIOR_ENTROPY_NATS), 6),
        posterior_target_1=round(posterior, 6),
    )


def _reachable_nodes(subject: str, sources: Sequence[str], targets: Sequence[str]) -> set[str]:
    """Descendants of ``subject`` inside the bounded edge table (columnar walk, no tuples)."""
    reaches: set[str] = set()
    frontier = [subject]
    while frontier:
        cur = frontier.pop()
        for s_n, t_n in zip(sources, targets, strict=True):
            if s_n == cur and t_n not in reaches:
                reaches.add(t_n)
                frontier.append(t_n)
    return reaches


def _strongest_child(subject: str, sources: Sequence[str], targets: Sequence[str], weights: Sequence[float]) -> str:
    """Strongest direct child of ``subject`` (ties keep the first strongest weighted edge)."""
    best, best_w = "", -1.0
    for s_n, t_n, w in zip(sources, targets, weights, strict=True):
        if s_n == subject and w > best_w:
            best, best_w = t_n, w
    return best


def _resolve_probe_node(
    subject: str,
    eff_target: str,
    sources: Sequence[str],
    targets: Sequence[str],
    cached_probe: str,
) -> str:
    """Matches the observed ``subject`` onto a real node of the bounded edge table."""
    graph_nodes = list(dict.fromkeys([*sources, *targets]))
    if not graph_nodes or subject in graph_nodes:
        return subject
    subj_low = str(subject or "").strip().lower()
    exact_low = next((n for n in graph_nodes if n.lower() == subj_low and n != eff_target), "")
    if exact_low:
        return exact_low
    seg_candidates: list[str] = []
    if ":" in subj_low:
        seg_candidates.extend(reversed([p.strip() for p in subj_low.split(":") if len(p.strip()) >= 2]))
    seg_candidates.extend(re.findall(r"[^\W_]{3,}", subj_low))
    for cand_tok in seg_candidates:
        matched = next(
            (n for n in graph_nodes if n != eff_target and (n.lower() == cand_tok or cand_tok in n.lower())),
            "",
        )
        if matched:
            return matched
    if cached_probe and cached_probe in graph_nodes and cached_probe != eff_target:
        return cached_probe
    return subject


def close_oed_observation_for_sensing(
    sensing: Any,
    *,
    subject: str,
    value: Any,
    confidence: float,
    source_id: str,
    kv_store: Any = None,
    graph_store: Any = None,
    target: str | None = None,
    observed_state: int | None = None,
) -> OedObservationResult:
    """Closes the OED loop on one observation: target entropy, source trust and frontier.

    Returns the frozen ``bus.OedObservationResult``. Every frontier entry this closes is
    released through the engine's own API (``resolve_matching_inquiries``/``close_frontier``)
    and the cached probe recommendation is dropped via ``clear_last_oed_probe`` -- Ring 3
    never mutates ``_epistemic_frontier`` or ``_last_oed_probe`` directly.
    """
    obs_bin = _binarize_observation(value, confidence, observed_state)
    cached = sensing.last_oed_probe()
    cached_target = str(cached.target or "") if cached is not None else ""
    cached_probe = str(cached.probe or "") if cached is not None else ""
    eff_target = str(target or cached_target or "").strip()
    focus = tuple(x for x in (subject, eff_target) if x)
    edges = extract_causal_edges_from_graph(graph_store, limit=24, focus_nodes=focus)
    if edges.num_rows == 0 and cached is not None:
        edges = cached.edges
    sources = _str_column(edges, "source")
    targets = _str_column(edges, "target")
    if not eff_target and targets:
        eff_target = next((t for s, t in zip(sources, targets, strict=True) if s == subject), targets[0])

    # V362-T6 (§14.5): the probe's target may be a node `subject` cannot reach (probe
    # AuxValve / target IntermPipe while ValveAlpha was observed) -- evaluating against it
    # yields a vacuous 0.0 reduction and the frontier never closes. Prefer a target the
    # subject causally reaches inside the local table.
    if eff_target and targets and subject and eff_target != subject:
        if subject in set(sources) and eff_target not in _reachable_nodes(subject, sources, targets):
            eff_target = _strongest_child(subject, sources, targets, _numeric_column(edges, "weight")) or eff_target

    probe_node = _resolve_probe_node(subject, eff_target, sources, targets, cached_probe)
    if eff_target and edges.num_rows:
        oed_eval = evaluate_oed_observation(compile_causal_bayes_net(edges), eff_target, probe_node, obs_bin)
    else:
        oed_eval = _posterior_observation(eff_target or subject, probe_node, obs_bin, confidence)

    trust_updated = False
    if kv_store is not None and hasattr(kv_store, "update_source_trust_sync"):
        outcome = "corroboration" if float(confidence) >= 0.50 else "falsification"
        wp_ref = getattr(sensing, "_write_path", None)
        if wp_ref is None:
            class _TrustProxy:
                def __init__(self, kv: Any) -> None:
                    self.kv_store = kv
            wp_ref = _TrustProxy(kv_store)
        upd_receipt = execute_confidence_update(
            wp_ref,
            ConfidenceUpdate(
                key="",
                source_id=str(source_id or "agent_inference"),
                source_trust_outcome=outcome,
                reason="oed_observation",
            ),
        )
        trust_updated = bool(upd_receipt.persisted)

    closed: list[str] = list(sensing.resolve_matching_inquiries(subject, value, confidence=confidence))
    if cached is not None and cached.inquiry_ids:
        reduction_ratio = float(oed_eval.entropy_reduction_ratio or 0.0)
        if reduction_ratio >= _FRONTIER_CLOSE_MIN_RATIO or cached_probe in (subject, probe_node):
            still_open = {env.inquiry_id for env in sensing.snapshot_open_frontier()}
            taken = tuple(iq for iq in cached.inquiry_ids if iq in still_open and iq not in closed)
            if taken:
                closed.extend(sensing.close_frontier(taken))
    if closed and cached is not None and cached_probe == subject:
        sensing.clear_last_oed_probe()
    return OedObservationResult(
        status=oed_eval.status,
        target=eff_target or oed_eval.target,
        probe=probe_node or oed_eval.probe,
        observed_state=obs_bin,
        entropy_before_nats=oed_eval.entropy_before_nats,
        entropy_after_nats=oed_eval.entropy_after_nats,
        entropy_reduction_nats=oed_eval.entropy_reduction_nats,
        entropy_reduction_ratio=oed_eval.entropy_reduction_ratio,
        posterior_target_1=oed_eval.posterior_target_1,
        closed_inquiries=len(closed),
        closed_ids=tuple(dict.fromkeys(closed)),
        open_count_after=len(sensing.snapshot_open_frontier()),
        source_trust_updated=trust_updated,
    )


__all__ = [
    "OedProbeRecommendation",
    "close_oed_observation_for_sensing",
    "extract_causal_edges_from_graph",
    "get_oed_cost_anomaly_count",
    "maybe_inject_oed_probe",
    "reset_oed_cost_anomaly_count",
    "select_next_oed_probe_for_sensing",
]
