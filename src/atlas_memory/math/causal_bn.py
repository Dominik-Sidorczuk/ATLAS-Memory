"""Ring 1 (math): Pearl Do-Calculus & Active Experimental Design via pyAgrum."""
from __future__ import annotations

import itertools
import math
import time
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Protocol, TypedDict, runtime_checkable

import numpy as np
import pyagrum as gum

from atlas_memory.spec.bus import (
    CausalEdge,
    CausalQueryResult,
    OedObservationResult,
    OedProbeRecommendation,
    causal_polarity,
)
from atlas_memory.spec.events import DiagnosticNote

_ROOT_PRIOR_TRUE = 0.30
_BASELINE_LEAK_PROB = 0.04
_NOISY_OR_GAIN = 0.92
_MAX_PROB_CLAMP = 0.96
_MIN_PROB_CLAMP = 0.02
_LOG_EPS = 1e-9
_TWIN_MAX_PARENTS = 4


def _sanitize_bn_name(name: str) -> str:
    raw = str(name or "").strip()
    out = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in raw)
    if not out or out[0].isdigit():
        out = f"v_{out}"
    return out


def _resolve_node_id(bn: gum.BayesNet, name: str) -> int | None:
    if bn.exists(name):
        return int(bn.idFromName(name))
    san = _sanitize_bn_name(name)
    if bn.exists(san):
        return int(bn.idFromName(san))
    name_map = getattr(bn, "_atlas_name_map", None)
    if name_map is not None and name in name_map and bn.exists(name_map[name]):
        return int(bn.idFromName(name_map[name]))
    return None


def _binary_entropy_nats(probs: np.ndarray | Sequence[float]) -> float:
    p_arr = np.clip(np.asarray(probs, dtype=np.float64).ravel(), _LOG_EPS, 1.0 - _LOG_EPS)
    return float(-np.sum(p_arr * np.log(p_arr)))


def _potential_array(potential: Any) -> np.ndarray:
    """Direct NumPy array access on a pyAgrum ``Potential`` or ndarray (zero ``.tolist()`` ping-pong)."""
    arr = potential.toarray() if hasattr(potential, "toarray") else potential
    return np.asarray(arr, dtype=np.float64).ravel()


@runtime_checkable
class CausalEdgeColumns(Protocol):
    """The ONLY tabular shape Ring 1 reads: parallel typed columns of an edge table.

    ``substrate.arrow_causal.CAUSAL_EDGE_ARROW_SCHEMA`` (source, target, weight, predicate, polarity) is the
    implementation that ships today, but Ring 1 never imports PyArrow: it asks for five
    named columns and converts them into numeric ``np.ndarray`` reads
    (``column(name).to_numpy(zero_copy_only=False)``). Row materialization
    (``to_pylist`` / ``to_pydict``) is structurally impossible through this interface, and a
    table input is detected structurally (method presence), never by ``isinstance`` on a
    concrete Arrow class or an ad-hoc ``hasattr`` probe.
    """

    def column(self, name: str) -> Any: ...

    def __len__(self) -> int: ...


def _numeric_column(table: CausalEdgeColumns, name: str) -> np.ndarray:
    """Read one edge-table column as an ndarray (Arrow strings arrive as object arrays)."""
    return np.asarray(table.column(name).to_numpy(zero_copy_only=False))


def typed_causal_edges(
    edges: CausalEdgeColumns | Iterable[CausalEdge],
) -> tuple[list[str], list[str], np.ndarray, list[str], np.ndarray]:
    """Project the typed bus input onto five parallel columns (never onto row tuples).

    The accepted shapes are exactly the ones the bus publishes: a ``CausalEdgeColumns``
    table (``CAUSAL_EDGE_ARROW_SCHEMA``) read column-by-column, or typed ``CausalEdge``
    structs. A loose tuple/dict is rejected because it drops the predicate, and a dropped
    predicate is what silently turned ``INHIBITS`` into a positive Noisy-OR parent.
    """
    if isinstance(edges, CausalEdgeColumns):
        return (
            [str(value) for value in _numeric_column(edges, "source")],
            [str(value) for value in _numeric_column(edges, "target")],
            _numeric_column(edges, "weight").astype(np.float64),
            [str(value) for value in _numeric_column(edges, "predicate")],
            _numeric_column(edges, "polarity").astype(np.int8),
        )
    sources: list[str] = []
    targets: list[str] = []
    predicates: list[str] = []
    weights: list[float] = []
    polarities: list[int] = []
    for edge in edges:
        if not isinstance(edge, CausalEdge):
            raise TypeError(f"loose causal row not allowed on the typed bus: {type(edge).__name__}")
        sources.append(edge.source)
        targets.append(edge.target)
        predicates.append(edge.predicate)
        weights.append(edge.weight)
        polarities.append(int(edge.polarity if edge.polarity is not None else causal_polarity(edge.predicate)))
    return (
        sources,
        targets,
        np.asarray(weights, dtype=np.float64),
        predicates,
        np.asarray(polarities, dtype=np.int8),
    )


def compile_causal_bayes_net(
    edges: CausalEdgeColumns | Iterable[CausalEdge],
    *,
    root_prior: float = _ROOT_PRIOR_TRUE,
    max_parents_per_node: int = 6,
) -> gum.BayesNet:
    """Compiles the typed causal edge bus into a bounded-fanin DAG pyAgrum BayesNet.

    Accepts ONLY a ``CausalEdgeColumns`` table (``substrate.arrow_causal.CAUSAL_EDGE_ARROW_SCHEMA``)
    or typed ``CausalEdge`` rows: a loose tuple/dict drops the predicate, and losing the predicate
    silently turned INHIBITS into a positive Noisy-OR parent (the inverted-sign regression).
    """
    bn = gum.BayesNet("atlas_causal_bn")
    name_to_var: dict[str, str] = {}
    used_sanitized: set[str] = set()
    fanin_cap = max(1, int(max_parents_per_node))

    def _ensure_var(label: str) -> str:
        clean = str(label or "").strip()
        if clean in name_to_var:
            return name_to_var[clean]
        base = _sanitize_bn_name(clean)
        cand = base
        suffix = 1
        while cand in used_sanitized:
            cand = f"{base}_{suffix}"
            suffix += 1
        used_sanitized.add(cand)
        name_to_var[clean] = cand
        bn.add(gum.LabelizedVariable(cand, clean, 2))
        return cand

    src_col, dst_col, weight_col, pred_col, polarity_col = typed_causal_edges(edges)
    # Columnar read: the polarity column already carries the predicate's sign, so no
    # per-row dict glue and no predicate re-derivation is needed here.
    parsed_edges: list[tuple[str, str, float, int]] = []
    for raw_src, raw_dst, raw_weight, raw_polarity in zip(src_col, dst_col, weight_col, polarity_col, strict=True):
        src_lbl = str(raw_src or "").strip()
        dst_lbl = str(raw_dst or "").strip()
        if not src_lbl or not dst_lbl or src_lbl == dst_lbl:
            continue
        # INHIBITS/MITIGATES are suppressors, not activators (V349 P1-2b sign contract).
        sign = -1 if int(raw_polarity) < 0 else 1
        parsed_edges.append((src_lbl, dst_lbl, max(0.05, min(1.0, abs(float(raw_weight)))), sign))
    # Keep strongest-confidence parents when capping high-fanin hub CPTs (avoids 2^k std::bad_alloc)
    parsed_edges.sort(key=lambda item: item[2], reverse=True)

    diagnostics: list[DiagnosticNote] = []
    parent_weights: dict[str, list[tuple[str, float, int]]] = {}
    for src_lbl, dst_lbl, weight, sign in parsed_edges:
        u_var = _ensure_var(src_lbl)
        v_var = _ensure_var(dst_lbl)
        u_id = bn.idFromName(u_var)
        v_id = bn.idFromName(v_var)
        if bn.existsArc(u_id, v_id) or len(bn.parents(v_id)) >= fanin_cap:
            continue
        try:
            bn.addArc(u_id, v_id)
            parent_weights.setdefault(v_var, []).append((u_var, weight, sign))
        except (gum.InvalidDirectedCycle, gum.GumException) as exc:
            diagnostics.append(
                DiagnosticNote(
                    code="bayesnet_arc_skipped",
                    severity="warning",
                    detail=f"{u_var}->{v_var}: {exc}",
                )
            )
            continue

    p0 = max(_MIN_PROB_CLAMP, min(_MAX_PROB_CLAMP, float(root_prior)))
    for node_id in bn.nodes():
        var_name = bn.variable(node_id).name()
        parents = [bn.variable(int(pid)).name() for pid in bn.parents(node_id)]
        if not parents:
            bn.cpt(node_id)[:] = [1.0 - p0, p0]
            continue
        w_lookup = {p_name: (float(w), int(s)) for p_name, w, s in parent_weights.get(var_name, [])}
        cpt = bn.cpt(node_id)
        for idx_tuple in cpt.loopIn():
            cell_dict = idx_tuple.todict()
            surv_false = 1.0 - _BASELINE_LEAK_PROB
            for p_name in parents:
                if int(cell_dict.get(p_name, 0)) == 1:
                    weight, sign = w_lookup.get(p_name, (0.50, 1))
                    p_effect = min(0.95, float(weight) * _NOISY_OR_GAIN)
                    if sign < 0:
                        # An active inhibitor suppresses the target's baseline activation.
                        surv_false *= (1.0 + p_effect)
                    else:
                        surv_false *= (1.0 - p_effect)
            p_true = max(_MIN_PROB_CLAMP, min(_MAX_PROB_CLAMP, 1.0 - surv_false))
            is_one = int(cell_dict.get(var_name, 0)) == 1
            cpt[idx_tuple] = float(p_true if is_one else (1.0 - p_true))

    parent_conf: dict[str, dict[str, float]] = {}
    parent_polarity: dict[str, dict[str, int]] = {}
    for child_var, plist in parent_weights.items():
        for parent_var, p_weight, p_sign in plist:
            parent_conf.setdefault(child_var, {})[parent_var] = float(p_weight)
            parent_polarity.setdefault(child_var, {})[parent_var] = int(p_sign)
    bn._atlas_name_map = name_to_var
    bn._atlas_diagnostics = diagnostics
    bn._atlas_edges = [(bn.variable(int(u)).name(), bn.variable(int(v)).name()) for u, v in bn.arcs()]
    bn._atlas_parent_conf = parent_conf
    bn._atlas_parent_polarity = parent_polarity
    return bn


def interventional_query_do(
    bn: gum.BayesNet,
    intervention: dict[str, int],
    target: str,
) -> CausalQueryResult:
    """Computes Pearl P(target | do(intervention)) via graph mutilation vs observational P(target | evidence).

    Missing information is ``None`` on the bus -- never a fabricated 0.0/0.5 value.
    """
    t_id = _resolve_node_id(bn, target)
    if t_id is None:
        return CausalQueryResult(status="target_not_found", target=target)

    obs_ev: dict[str, int] = {}
    do_nodes: list[tuple[int, str, int]] = []
    unresolved: list[str] = []
    for k, v in (intervention or {}).items():
        nid = _resolve_node_id(bn, str(k))
        if nid is None:
            unresolved.append(str(k))
            continue
        state = 1 if int(v) > 0 else 0
        v_name = bn.variable(nid).name()
        obs_ev[v_name] = state
        do_nodes.append((nid, v_name, state))

    if not do_nodes:
        # V349 (P1-2): no intervention node resolved -> the do-operator was never
        # applied. Reporting ate_shift=0.0 here fabricates "no causal effect" from
        # a model that was never manipulated; declare the null model instead.
        return CausalQueryResult(
            status="intervention_not_found" if unresolved else "empty_intervention",
            target=target,
        )

    ie_obs = gum.LazyPropagation(bn)
    if obs_ev:
        ie_obs.setEvidence(obs_ev)
    ie_obs.makeInference()
    p_obs = _potential_array(ie_obs.posterior(t_id))

    bn_do = gum.BayesNet(bn)
    for nid, _v_name, state in do_nodes:
        for p_id in list(bn_do.parents(nid)):
            bn_do.eraseArc(int(p_id), int(nid))
        bn_do.cpt(nid)[:] = [0.0, 1.0] if state == 1 else [1.0, 0.0]

    ie_do = gum.LazyPropagation(bn_do)
    ie_do.makeInference()
    p_do = _potential_array(ie_do.posterior(t_id))

    bn_do0 = gum.BayesNet(bn)
    for nid, _v_name, _state in do_nodes:
        for p_id in list(bn_do0.parents(nid)):
            bn_do0.eraseArc(int(p_id), int(nid))
        bn_do0.cpt(nid)[:] = [1.0, 0.0]
    ie_do0 = gum.LazyPropagation(bn_do0)
    ie_do0.makeInference()
    p_do0 = _potential_array(ie_do0.posterior(t_id))

    # V349 (P1-2c): the ATE is the contrast P(Y=1|do(X=1)) - P(Y=1|do(X=0)) no matter
    # which state the caller asked about; p_do - p_do0 collapsed to a constant 0.0
    # whenever the requested state was already 0.
    bn_do1 = gum.BayesNet(bn)
    for nid, _v_name, _state in do_nodes:
        for p_id in list(bn_do1.parents(nid)):
            bn_do1.eraseArc(int(p_id), int(nid))
        bn_do1.cpt(nid)[:] = [0.0, 1.0]
    ie_do1 = gum.LazyPropagation(bn_do1)
    ie_do1.makeInference()
    p_do1 = _potential_array(ie_do1.posterior(t_id))

    confounding_shift = round(float(p_do[1]) - float(p_obs[1]), 6)
    ate_effect = round(float(p_do1[1]) - float(p_do0[1]), 6)
    return CausalQueryResult(
        status="ok",
        target=target,
        p_do=round(float(p_do[1]), 6),
        p_do_zero=round(float(p_do0[1]), 6),
        p_obs=round(float(p_obs[1]), 6),
        do_calculus_ate=ate_effect,
        do_calculus_confounding_shift=confounding_shift,
    )


def rank_oed_experiments(
    bn: gum.BayesNet,
    *,
    target: str,
    candidate_probes: Sequence[str],
    costs: dict[str, float] | None = None,
    hazards: dict[str, float] | None = None,
    hazard_lambda: float = 1.0,
) -> list[OedProbeRecommendation]:
    """Ranks Optimal Experimental Design probes by expected information gain per unit cost/hazard."""
    t_id = _resolve_node_id(bn, target)
    if t_id is None:
        return []

    ie_prior = gum.LazyPropagation(bn)
    ie_prior.makeInference()
    h_target = _binary_entropy_nats(_potential_array(ie_prior.posterior(t_id)))

    results: list[OedProbeRecommendation] = []
    for probe in candidate_probes or ():
        p_id = _resolve_node_id(bn, str(probe))
        cost = float((costs or {}).get(probe, 1.0) or 1.0)
        hazard = float((hazards or {}).get(probe, 0.0) or 0.0)
        if p_id is None:
            results.append(
                OedProbeRecommendation(
                    probe=str(probe),
                    target=str(target),
                    info_gain_nats=0.0,
                    cost=cost,
                    hazard=hazard,
                    score=-float(hazard_lambda) * hazard,
                )
            )
            continue
        p_name = bn.variable(p_id).name()
        p_marg = _potential_array(ie_prior.posterior(p_id))
        cond_h = 0.0
        for state_idx in (0, 1):
            prob_s = max(0.0, min(1.0, float(p_marg[state_idx])))
            if prob_s <= _LOG_EPS:
                continue
            ie_cond = gum.LazyPropagation(bn)
            ie_cond.setEvidence({p_name: state_idx})
            ie_cond.makeInference()
            post_t = _potential_array(ie_cond.posterior(t_id))
            cond_h += prob_s * _binary_entropy_nats(post_t)
        info_gain = max(0.0, h_target - cond_h)
        utility = (info_gain / max(0.5, cost)) - float(hazard_lambda) * hazard
        results.append(
            OedProbeRecommendation(
                probe=str(probe),
                target=str(target),
                info_gain_nats=round(info_gain, 6),
                cost=cost,
                hazard=hazard,
                score=round(utility, 6),
            )
        )

    results.sort(key=lambda r: (-float(r.score), -float(r.info_gain_nats), str(r.probe)))
    return results


def compute_target_entropy_nats(
    bn: gum.BayesNet,
    target: str,
    evidence: dict[str, int] | None = None,
) -> float:
    """Computes binary target posterior entropy H(target | evidence) in nats via LazyPropagation."""
    t_id = _resolve_node_id(bn, str(target))
    if t_id is None:
        return math.log(2.0)
    ie = gum.LazyPropagation(bn)
    mapped_ev: dict[str, int] = {}
    for k, v in (evidence or {}).items():
        nid = _resolve_node_id(bn, str(k))
        if nid is not None:
            mapped_ev[bn.variable(nid).name()] = 1 if int(v) > 0 else 0
    try:
        if mapped_ev:
            ie.setEvidence(mapped_ev)
        ie.makeInference()
        post = _potential_array(ie.posterior(t_id))
        return _binary_entropy_nats(post)
    except gum.GumException:
        return math.log(2.0)


def evaluate_oed_observation(
    bn: gum.BayesNet,
    target: str,
    probe: str,
    observed_state: int,
) -> OedObservationResult:
    """Evaluates posterior entropy reduction on target after observing probe=observed_state."""
    state = 1 if int(observed_state) > 0 else 0
    t_id = _resolve_node_id(bn, str(target))
    p_id = _resolve_node_id(bn, str(probe))
    if t_id is None or p_id is None:
        # Unresolved nodes stay explicit ``None`` -- an entropy of 0.0 would read as
        # "the observation taught us nothing" instead of "the model has no such node".
        return OedObservationResult(
            status="node_not_found",
            target=str(target),
            probe=str(probe),
            observed_state=state,
        )
    h_before = compute_target_entropy_nats(bn, target)
    p_name = bn.variable(p_id).name()
    ie = gum.LazyPropagation(bn)
    diagnostics: list[DiagnosticNote] = []
    try:
        ie.setEvidence({p_name: state})
        ie.makeInference()
        post = _potential_array(ie.posterior(t_id))
        h_after = _binary_entropy_nats(post)
        p1 = float(post[1]) if post.size > 1 else 0.5
        status = "ok"
    except gum.GumException as exc:
        diagnostics.append(
            DiagnosticNote(
                code="bayesnet_oed_inference_failed",
                severity="warning",
                detail=str(exc),
            )
        )
        h_after = h_before
        p1 = 0.5
        status = "inference_error"
    # Keep signed entropy change: a surprising observation may increase uncertainty.
    # Clamp only tiny round-off noise; hiding a genuine negative gain as zero is false data.
    entropy_change = h_before - h_after
    red_nats = 0.0 if abs(entropy_change) < 1e-12 else entropy_change
    red_ratio = red_nats / max(h_before, _LOG_EPS) if h_before > _LOG_EPS else 0.0
    return OedObservationResult(
        status=status,
        target=str(target),
        probe=str(probe),
        observed_state=state,
        entropy_before_nats=round(h_before, 6),
        entropy_after_nats=round(h_after, 6),
        entropy_reduction_nats=round(red_nats, 6),
        entropy_reduction_ratio=round(min(1.0, red_ratio), 6),
        posterior_target_1=round(p1, 6),
    )


def format_oed_next_probe(
    recommendation: OedProbeRecommendation | OedObservationResult,
    target: str,
    token_budget: int = 1500,
) -> OedProbeRecommendation:
    """Formats a compact ``OedProbeRecommendation`` strictly capped <= 3% of token_budget."""
    budget = max(100, int(token_budget))
    max_tokens = max(8, int(math.floor(0.03 * float(budget))))
    max_chars = max(32, max_tokens * 4)
    if isinstance(recommendation, OedProbeRecommendation):
        probe = recommendation.probe.strip()
        ig = float(recommendation.info_gain_nats)
        cost = float(recommendation.cost)
        hazard = float(recommendation.hazard)
        score = float(recommendation.score)
        inq_ids = recommendation.inquiry_ids
        edges = recommendation.edges
    else:
        probe = str(recommendation.probe or "").strip()
        ig = float(recommendation.entropy_reduction_nats or 0.0)
        cost = 1.0
        hazard = 0.0
        score = float(recommendation.entropy_reduction_ratio or 0.0)
        inq_ids = ()
        edges = None
    line = f"[OED:NEXT_PROBE] observe={probe} target={target} ig={ig:.3f} cost={cost:.2f}"
    if len(line) > max_chars:
        line = f"[OED:NEXT_PROBE] observe={probe} target={target}"[:max_chars]
    return OedProbeRecommendation(
        probe=probe,
        target=str(target),
        info_gain_nats=round(ig, 6),
        cost=round(cost, 4),
        hazard=round(hazard, 4),
        score=round(score, 6),
        probe_line=line,
        inquiry_ids=inq_ids,
        edges=edges,
        token_budget=budget,
    )


def _select_twin_subgraph_nodes(
    bn: gum.BayesNet,
    seed_ids: Sequence[int],
    max_nodes: int = 16,
) -> list[int]:
    keep: set[int] = set(int(nid) for nid in seed_ids)
    queue = list(keep)
    while queue and len(keep) < max_nodes:
        cur = queue.pop(0)
        for pid in bn.parents(cur):
            ip = int(pid)
            if ip not in keep:
                keep.add(ip)
                queue.append(ip)
                if len(keep) >= max_nodes:
                    break
    return [int(nid) for nid in bn.topologicalOrder() if int(nid) in keep]


class CounterfactualS3Result(TypedDict, total=False):
    """Typed Pearl Level-3 twin-network counterfactual result."""

    target: str
    evidence: dict[str, int | float | bool]
    intervention: dict[str, int | float | bool]
    p_counterfactual_1: float
    p_interventional_do_1: float
    counterfactual_s3_shift: float
    abduction_performed: bool
    approximated_parents: bool
    truncated_parent_count: int
    latency_ms: float
    status: str
    diagnostics: list[str]


def counterfactual_query_s3(
    bn: gum.BayesNet,
    evidence: Mapping[str, int | float | bool],
    intervention: Mapping[str, int | float | bool],
    target: str,
) -> CounterfactualS3Result:
    """Computes Pearl Level-3 counterfactual P(target_{intervention} | evidence) via Twin Network abduction."""
    t0 = time.perf_counter()
    t_id = _resolve_node_id(bn, target)
    if t_id is None:
        return {
            "target": target,
            "evidence": dict(evidence or {}),
            "intervention": dict(intervention or {}),
            "p_counterfactual_1": 0.5,
            "p_interventional_do_1": 0.5,
            "counterfactual_s3_shift": 0.0,
            "abduction_performed": False,
            "approximated_parents": False,
            "truncated_parent_count": 0,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4),
            "status": "target_not_found",
            "diagnostics": [],
        }
    t_var = bn.variable(t_id).name()

    mapped_ev: dict[str, int] = {}
    seed_ids: list[int] = [t_id]
    for k, v in (evidence or {}).items():
        nid = _resolve_node_id(bn, str(k))
        if nid is not None:
            mapped_ev[bn.variable(nid).name()] = 1 if int(v) > 0 else 0
            seed_ids.append(nid)

    mapped_do: dict[str, int] = {}
    for k, v in (intervention or {}).items():
        nid = _resolve_node_id(bn, str(k))
        if nid is not None:
            mapped_do[bn.variable(nid).name()] = 1 if int(v) > 0 else 0
            seed_ids.append(nid)

    do_res = interventional_query_do(bn, intervention or {}, target)
    p_do_1 = float(do_res.p_do) if do_res.p_do is not None else 0.5
    if not mapped_do:
        return {
            "target": target,
            "evidence": dict(evidence or {}),
            "intervention": dict(intervention or {}),
            "p_counterfactual_1": p_do_1,
            "p_interventional_do_1": p_do_1,
            "counterfactual_s3_shift": 0.0,
            "abduction_performed": False,
            "approximated_parents": False,
            "truncated_parent_count": 0,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4),
            "status": "empty_intervention",
        }

    selected_ids = (
        [int(nid) for nid in bn.topologicalOrder()]
        if int(bn.size()) <= 16
        else _select_twin_subgraph_nodes(bn, seed_ids, max_nodes=16)
    )
    selected_set = set(selected_ids)
    approximated_parents = False
    truncated_parent_count = 0

    twin = gum.BayesNet("atlas_pearl_s3_twin")
    for v_id in selected_ids:
        v_name = bn.variable(v_id).name()
        total_bn_parents = len(bn.parents(v_id))
        all_selected_pa = [bn.variable(int(p)).name() for p in bn.parents(v_id) if int(p) in selected_set]
        pa_names = all_selected_pa[:_TWIN_MAX_PARENTS]
        if len(pa_names) < total_bn_parents:
            dropped = total_bn_parents - len(pa_names)
            truncated_parent_count += dropped
            approximated_parents = True

        # Build exact quantile/inverse-CDF exogenous mechanism U_V matching bn.cpt(v_id)
        p_by_pa: dict[tuple[int, ...], float] = {}
        raw_cpt = bn.cpt(v_id)
        if not pa_names:
            arr = _potential_array(raw_cpt).reshape(-1, 2).mean(axis=0)
            p_by_pa[()] = max(_LOG_EPS, min(1.0 - _LOG_EPS, float(arr[1])))
        else:
            for pa_vals in itertools.product((0, 1), repeat=len(pa_names)):
                sel = {pn: int(pv) for pn, pv in zip(pa_names, pa_vals, strict=True)}
                arr = _potential_array(raw_cpt[sel]).reshape(-1, 2).mean(axis=0)
                p_by_pa[pa_vals] = max(_LOG_EPS, min(1.0 - _LOG_EPS, float(arr[1])))

        cuts: list[float] = [0.0, 1.0]
        for pv in p_by_pa.values():
            if all(abs(pv - c) > 1e-9 for c in cuts):
                cuts.append(pv)
        cuts.sort()
        m_u = max(1, len(cuts) - 1)
        u_probs = [max(1e-12, cuts[r + 1] - cuts[r]) for r in range(m_u)]
        u_sum = sum(u_probs)
        u_probs = [up / u_sum for up in u_probs]

        u_name = f"U__{v_name}"
        cf_name = f"{v_name}__cf"
        twin.add(gum.LabelizedVariable(u_name, f"exog_{v_name}", m_u))
        twin.add(gum.LabelizedVariable(v_name, v_name, 2))
        twin.add(gum.LabelizedVariable(cf_name, cf_name, 2))
        twin.cpt(u_name)[:] = u_probs

        # Factual node: V = f_V(Pa_V, U_V)
        twin.addArc(u_name, v_name)
        for pn in pa_names:
            twin.addArc(pn, v_name)
        f_cpt = twin.cpt(v_name)
        for pa_vals in itertools.product((0, 1), repeat=len(pa_names)):
            thresh = p_by_pa[pa_vals]
            base_sel = {pn: int(pv) for pn, pv in zip(pa_names, pa_vals, strict=True)}
            for r in range(m_u):
                mid = 0.5 * (cuts[r] + cuts[r + 1])
                f_cpt[{**base_sel, u_name: r}] = [0.0, 1.0] if mid < thresh else [1.0, 0.0]

        # Counterfactual node: Mutilate incoming arcs if intervened; else share U_V and cf parents
        if v_name in mapped_do:
            do_val = int(mapped_do[v_name])
            twin.cpt(cf_name)[:] = [0.0, 1.0] if do_val == 1 else [1.0, 0.0]
        else:
            twin.addArc(u_name, cf_name)
            for pn in pa_names:
                twin.addArc(f"{pn}__cf", cf_name)
            c_cpt = twin.cpt(cf_name)
            for pa_vals in itertools.product((0, 1), repeat=len(pa_names)):
                thresh = p_by_pa[pa_vals]
                base_sel = {f"{pn}__cf": int(pv) for pn, pv in zip(pa_names, pa_vals, strict=True)}
                for r in range(m_u):
                    mid = 0.5 * (cuts[r] + cuts[r + 1])
                    c_cpt[{**base_sel, u_name: r}] = [0.0, 1.0] if mid < thresh else [1.0, 0.0]

    diagnostics: list[DiagnosticNote] = []
    ie = gum.LazyPropagation(twin)
    ev_twin: dict[str, int] = dict(mapped_ev)
    for k_do, v_do in mapped_do.items():
        ev_twin[f"{k_do}__cf"] = int(v_do)
    try:
        if ev_twin:
            ie.setEvidence(ev_twin)
        ie.makeInference()
        p_cf_arr = _potential_array(ie.posterior(f"{t_var}__cf"))
        p_cf_1 = float(p_cf_arr[1]) if p_cf_arr.size > 1 else 0.5
        status = "approximated" if approximated_parents else "ok"
    except gum.GumException as exc:
        diagnostics.append(
            DiagnosticNote(
                code="bayesnet_counterfactual_evidence_fallback",
                severity="warning",
                detail=str(exc),
            )
        )
        p_cf_1 = p_do_1
        status = "inconsistent_evidence_fallback"

    return {
        "target": target,
        "evidence": dict(evidence or {}),
        "intervention": dict(intervention or {}),
        "p_counterfactual_1": round(p_cf_1, 6),
        "p_interventional_do_1": round(p_do_1, 6),
        "counterfactual_s3_shift": round(abs(p_cf_1 - p_do_1), 6),
        "abduction_performed": status in ("ok", "approximated"),
        "approximated_parents": approximated_parents,
        "truncated_parent_count": truncated_parent_count,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        "status": status,
        "diagnostics": diagnostics,
    }


__all__ = [
    "compile_causal_bayes_net",
    "compute_target_entropy_nats",
    "counterfactual_query_s3",
    "evaluate_oed_observation",
    "format_oed_next_probe",
    "interventional_query_do",
    "rank_oed_experiments",
]
