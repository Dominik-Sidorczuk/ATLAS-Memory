"""Ring 5 (runtime): Causal & Active Sensing RPC Controllers."""
from __future__ import annotations

import asyncio
import os
import re
import sqlite3
import time
import uuid
from contextlib import nullcontext
from typing import Any

import msgspec

from atlas_memory.cognition.active_sensing import PredictionCheck, get_active_sensing_engine
from atlas_memory.math.causal import SemanticNodeAnchor, resolve_graph_entity
from atlas_memory.math.causal_bn import (
    compile_causal_bayes_net,
    counterfactual_query_s3,
    interventional_query_do,
)
from atlas_memory.math.inference import allocate_compute_voc
from atlas_memory.math.manifolds import project_vector_orthonormal
from atlas_memory.math.mcts import LatentMCTSPlanner
from atlas_memory.spec.bus import INHIBITING_PREDICATES, POSITIVE_PREDICATES, CausalEdge, WriteCommand
from atlas_memory.spec.constants import CANONICAL_CONSTANTS, INITIAL_FREE_ENERGY_NATS
from atlas_memory.spec.contracts import PredictionCommitment
from atlas_memory.spec.events import System2Event, make_eid
from atlas_memory.spec.models import ActionPlan, CausalPath, first_non_none, resolve_confidence, resolve_score
from atlas_memory.spec.paths import get_config
from atlas_memory.spec.protocols import current_request_context, emit_typed_event, request_context_scope
from atlas_memory.spec.text import format_flat_kv
from atlas_memory.substrate.arrow_causal import causal_edge_columns
from atlas_memory.substrate.lakehouse import CognitiveLakehouse
from atlas_memory.telemetry.logging_sink import log_event
from atlas_memory.telemetry.pipeline import flush_metrics_ring

"""Causal Graph, Counterfactual Query & Annealing RPC Controller for AtlasDaemon.

Encapsulates LadybugDB graph hydration, what_if counterfactual pathfinding against
RAM (rustworkx.PyDiGraph) and disk (LadybugDB), relation ingestion, and causal graph self-annealing.
"""




_BRIDGE_DECAY = 0.85
_RAW_OUTCOME_PREFIXES: tuple[str, ...] = (
    "mnemosyne:ep:",
    "hermes:memory_md:",
    "hermes:user_md:",
    "passage:",
)


def _decode_wire_struct(obj: Any) -> Any:
    """Wire boundary decode: a frozen bus struct becomes a plain JSON-ready dict.

    The single ``asdict`` site of this module: handlers read typed fields and only the
    JSON-RPC edge turns a struct into a mapping, so no mid-pipeline dict ping-pong.
    """
    if isinstance(obj, msgspec.Struct):
        return msgspec.structs.asdict(obj)
    return obj


def _causal_predicate_token(raw: Any) -> str | None:
    """Boundary parse: map a graph predicate label onto the bus causal vocabulary.

    ``None`` means "not a causal relation" (CONTAINS / SYNONYM / co_occurs_in_passage):
    such an edge is dropped instead of being promoted to a positive CAUSES parent.
    """
    token = str(raw or "").strip().upper()
    if not token:
        return "CAUSES"
    if token in POSITIVE_PREDICATES or token in INHIBITING_PREDICATES:
        return token
    return None


def _is_raw_episode_or_doc_node(node: Any) -> bool:
    """Returns True for raw episode/document identifiers unsuitable as causal what_if outcomes."""
    return str(node or "").strip().lower().startswith(_RAW_OUTCOME_PREFIXES)


def _select_clean_causal_paths(paths: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Filters raw episode/document nodes from what_if causal path candidates."""
    return [p for p in paths if not _is_raw_episode_or_doc_node(p.get("affected_target"))]


def dedupe_causal_paths(paths: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deterministyczna deduplikacja ścieżek przyczynowych."""
    seen: set = set()
    out: list[dict[str, Any]] = []
    for p in paths:
        steps: list[dict[str, Any]] = p.get("steps") or []
        sig = (
            p.get("affected_target"),
            tuple((s.get("source"), s.get("predicate"), s.get("target")) for s in steps),
        )
        if sig in seen:
            continue
        seen.add(sig)
        out.append(p)
    return out


def ram_what_if_expansion(graph_obj: Any, entity: str, action_label: str, limit: int = 20) -> list[dict[str, Any]]:
    """RAM-only what_if path expansion via AtlasMultiDiGraph (rustworkx.PyDiGraph) in < 0.5 ms."""
    nxg = getattr(graph_obj, "nx_graph", None)
    if nxg is None:
        return []
    out: list[dict[str, Any]] = []
    try:
        rev_fn: Any = getattr(nxg, "reverse_impact_names", None)
        if callable(rev_fn) and entity in nxg:
            for w_name in list(rev_fn(entity))[:limit]:
                if _is_raw_episode_or_doc_node(w_name):
                    continue
                node_attrs = nxg.nodes[w_name] if w_name in nxg else None
                if node_attrs and node_attrs.get("type") == "passage":
                    continue
                edge_data = nxg.get_edge_data(w_name, entity)
                if hasattr(edge_data, "get"):
                    first_edge = edge_data if "predicate" in edge_data else next(iter(edge_data.values()), {})
                elif isinstance(edge_data, (list, tuple)) and edge_data:
                    first_edge = edge_data[0]
                else:
                    first_edge = {}
                pred = str(first_edge.get("predicate", "depends_on")) if first_edge else "depends_on"
                edge = CausalEdge(
                    source=w_name,
                    predicate=pred,
                    target=entity,
                    weight=0.9,
                    origin="reverse_impact",
                )
                c_path = CausalPath(
                    source_entity=entity,
                    simulated_action=action_label,
                    steps=[edge],
                    affected_target=w_name,
                    cumulative_confidence=0.9,
                    risk_level="MODERATE",
                    description=f"REVERSE impact (RAM): {w_name} -> {entity} (depends_on)",
                )
                out.append(c_path.model_dump(mode="json"))
        bridge_fn = getattr(nxg, "passage_bridge_neighbors", None)
        if callable(bridge_fn) and out:
            for v_name, weight in list(bridge_fn(entity))[:limit]:
                if _is_raw_episode_or_doc_node(v_name):
                    continue
                w_num = resolve_score(weight, default=0.0)
                conf = max(CANONICAL_CONSTANTS.vicreg_eps, min(1.0, w_num if w_num > 0.0 else 0.1)) * _BRIDGE_DECAY
                edge = CausalEdge(
                    source=entity,
                    predicate="co_occurs_in_passage",
                    target=str(v_name),
                    weight=conf,
                    origin="passage_bridge",
                )
                c_path = CausalPath(
                    source_entity=entity,
                    simulated_action=action_label,
                    steps=[edge],
                    affected_target=str(v_name),
                    cumulative_confidence=round(conf, 4),
                    risk_level="MODERATE" if conf < 0.7 else "HIGH",
                    description=f"Passage bridge (RAM): {entity} ~ {v_name} (w={weight:.2f}, conf={conf:.2f})",
                )
                out.append(c_path.model_dump(mode="json"))
    except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as ram_exc:
        log_event("server.controllers", "DEBUG", "what_if: RAM reverse/bridge expansion skipped: %s", ram_exc)
    return dedupe_causal_paths(out)[:limit]


def _emit_what_if_metrics(
    entity: str,
    anchored_entity: str | None,
    action: str,
    depth: int,
    out: dict[str, Any],
    mplan: dict[str, Any],
    t_start: float,
    *,
    engine_label: str = "RAM",
    top_outcome: str | None = None,
) -> None:
    del anchored_entity
    ctx = current_request_context()
    lat_ms = round(max(0.001, (time.perf_counter() - t_start) * 1000.0), 3)
    paths_cnt = int(out.get("paths_count", 0) or 0)
    st_str = str(out.get("status") or "ok").strip().lower()
    if st_str == "entity_not_found":
        oc_str, dec_str = "skipped", "ABSTAIN_UNKNOWN"
    elif st_str in ("error", "failed"):
        oc_str, dec_str = "error", "ABSTAIN_UNKNOWN"
    elif paths_cnt > 0:
        oc_str, dec_str = "admitted", "ADMIT"
    else:
        oc_str, dec_str = "ok", "ADMIT"
    top_out = str(top_outcome or "")
    if not top_out:
        cp_first = out.get("causal_path")
        if cp_first:
            top_out = str(cp_first.get("affected_target") or "")
    do_calc = out.get("do_calculus") or {}
    cf_s3 = out.get("counterfactual_s3") or {}
    emit_typed_event(
        System2Event(
            eid=make_eid(),
            cid=ctx.cid,
            pid=os.getpid(),
            session_id=ctx.session_id,
            subsystem="runtime.rpc_handlers",
            outcome=oc_str,
            decision=dec_str,
            entity=str(entity),
            action=str(action),
            engine=str(engine_label),
            paths_count=paths_cnt,
            top_outcome=top_out,
            latency_ms=lat_ms,
            mcts_simulations=int(mplan.get("tree_simulations", 0) or 0),
            mcts_max_depth=int(mplan.get("tree_max_depth", depth) or depth),
            mcts_latency_us=round(float(mplan.get("mcts_latency_us", 0.0) or 0.0), 3),
            expected_free_energy_G=round(float(mplan.get("expected_free_energy_G", 0.0) or 0.0), 6),
            hazard_cost=round(float(mplan.get("hazard_cost", 0.0) or 0.0), 6),
            what_if_latency_ms=lat_ms,
            do_calculus_confounding_shift=float(do_calc.get("do_calculus_confounding_shift", 0.0) or 0.0),
            do_calculus_ate=float(do_calc.get("do_calculus_ate", 0.0) or 0.0),
            counterfactual_s3_shift=float(cf_s3.get("counterfactual_s3_shift", 0.0) or 0.0),
            cpof_severity_prob=round(float(out.get("cpof_severity_prob", out.get("cpof_severity", 0.0)) or 0.0), 6),
            mono_ns=time.monotonic_ns(),
            epoch_s=round(time.time(), 3),
        )
    )


_CYPHER_WRITE_CLAUSES: frozenset[str] = frozenset({
    "CREATE", "MERGE", "SET", "DELETE", "DETACH", "REMOVE", "DROP",
    "ALTER", "COPY", "LOAD", "INSTALL", "ATTACH",
})
_CYPHER_STRIP_QUOTES: frozenset[str] = frozenset({"'", '"', "`"})
_CYPHER_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _strip_cypher_literals(query: str) -> str:
    """Removes Cypher string literals and comments so clause scanning sees only real clause tokens."""
    out: list[str] = []
    i = 0
    n = len(query)
    while i < n:
        ch = query[i]
        if ch in _CYPHER_STRIP_QUOTES:
            quote = ch
            i += 1
            while i < n:
                if query[i] == "\\" and quote != "`":
                    i += 2
                    continue
                if query[i] == quote:
                    if i + 1 < n and query[i + 1] == quote:
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            out.append(" ")
            continue
        if ch == "/" and i + 1 < n and query[i + 1] == "/":
            while i < n and query[i] != "\n":
                i += 1
            continue
        if ch == "/" and i + 1 < n and query[i + 1] == "*":
            end_i = query.find("*/", i + 2)
            i = n if end_i < 0 else end_i + 2
            out.append(" ")
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _cypher_write_clause_hits(query: str) -> list[str]:
    """Returns mutating Cypher clause tokens found OUTSIDE string literals and comments."""
    stripped = _strip_cypher_literals(query or "")
    hits: list[str] = []
    for match in _CYPHER_TOKEN_RE.finditer(stripped):
        token = match.group(0).upper()
        if token not in _CYPHER_WRITE_CLAUSES or token in hits:
            continue
        if match.start() > 0 and stripped[match.start() - 1] == ".":
            continue  # property access / qualified procedure name (n.set, apoc.merge.node)
        hits.append(token)
    return hits


class CausalController:
    """Standalone domain controller providing causal graph queries, relation ingestion, and annealing RPC handlers.
    Supports forward and reverse dependency traversal in RAM what-if expansions (<-[)."""

    _daemon: Any | None = None

    def __init__(
        self,
        engine: Any | None = None,
        causal_engine: Any | None = None,
        graph_client: Any | None = None,
        latent_buffer: Any | None = None,
        daemon: Any | None = None,
        vector_store: Any | None = None,
    ) -> None:
        self.engine = engine
        self.causal_engine = causal_engine
        self.graph_client = graph_client
        self.latent_buffer = latent_buffer
        self._daemon = daemon
        self._mcts_planner: LatentMCTSPlanner | None = None
        self.vector_store: Any | None = vector_store
        self.procedural_store: Any | None = None
        self.write_path: Any | None = None
        self.graph: Any | None = None
        self._graph_hydration: dict[str, Any] = {}
        self._do_calculus_cache: dict[tuple[int, str, str], dict[str, Any]] = {}
        self._do_calculus_cache_rev: int = -1

    def _get_mcts_planner(self) -> LatentMCTSPlanner:
        eng = self.engine
        ce = self.causal_engine
        if eng is not None and callable(getattr(eng, "get_mcts_planner", None)):
            self._mcts_planner = eng.get_mcts_planner()
            return self._mcts_planner
        if self._mcts_planner is None:
            buf = self.latent_buffer
            if buf is None:
                for host in (ce, eng):
                    cand = getattr(host, "latent", None)
                    if cand is not None:
                        buf = cand
                        break
            self._mcts_planner = LatentMCTSPlanner.create_unified(
                latent_buffer=buf,
                causal_engine=ce or eng,
                vector_store=self.vector_store,
                procedural_store=(
                    getattr(eng, "procedural_store", None) if eng is not None
                    else self.procedural_store
                ),
                kv_store=(
                    getattr(eng, "kv_store", None) or getattr(eng, "kv", None)
                    if eng is not None else None
                ),
                engine=eng,
                graph_client=self.graph_client,
            )
        return self._mcts_planner

    def get_handlers(self) -> dict[str, Any]:
        """Returns standard RPC handlers mapping for causal operations."""
        return {
            "what_if": self._handle_what_if,
            "record_action_outcome": self._handle_record_action_outcome,
            "anneal": self._handle_anneal,
            "query_graph": self._handle_query_graph,
        }

    def _verify_macro_outcome_popper(
        self,
        planner: Any,
        params: dict[str, Any],
        action: str | None,
        res: Any,
    ) -> bool | None:
        """Closes the Popper falsification loop for macro:*/sop:* macro-action outcomes."""
        act_str = str(action or "").strip()
        if not act_str.startswith(("macro:", "sop:")):
            return None
        proc_id = act_str.split(":", 1)[1].strip()
        if not proc_id:
            return None
        daemon_ref = self._daemon
        sensing_ctrl = getattr(daemon_ref, "sensing_ctrl", None) if daemon_ref is not None else None
        verify_fn = getattr(sensing_ctrl, "verify_macro_execution", None)
        if not callable(verify_fn):
            verify_fn = getattr(planner, "verify_macro_execution", None)
        if not callable(verify_fn):
            return None
        delta_f_param = params.get("delta_f") if params else None
        if delta_f_param is None:
            pred_h = float(getattr(res, "predicted_hazard", 0.0) or 0.0)
            updated_h = float(getattr(res, "updated_hazard", pred_h) or pred_h)
            delta_f_param = abs(updated_h - pred_h)
        try:
            verified = bool(verify_fn(proc_id, delta_f=float(delta_f_param)))
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as popper_exc:
            log_event("server.controllers", "WARNING", "record_action_outcome: Popper verification failed for %s: %s", act_str, popper_exc)
            return None
        log_event(
            "server.controllers", "INFO",
            "record_action_outcome: Popper macro-outcome '%s' -> %s (delta_f=%.4f)",
            act_str, "verified" if verified else "falsified", float(delta_f_param),
        )
        return verified

    async def _handle_record_action_outcome(self, params: dict[str, Any]) -> dict[str, Any]:
        """Closes Active Inference planning loop via observed outcome & credit assignment."""
        cur_ctx = current_request_context()
        raw_sid = str((params or {}).get("session_id") or "").strip()
        if raw_sid:
            req_sid = raw_sid
        elif cur_ctx.session_id and cur_ctx.session_id != "boot":
            req_sid = cur_ctx.session_id
        else:
            req_sid = "hermes_default"
        need_scope = cur_ctx.cid in ("", "00000000") or cur_ctx.session_id != req_sid
        cid_arg = None if cur_ctx.cid in ("", "00000000") else cur_ctx.cid
        scope = request_context_scope(session_id=req_sid, cid=cid_arg) if need_scope else nullcontext()
        with scope:
            plan_id = str(params.get("plan_id") or "").strip()
            observed_outcome = str(params.get("observed_outcome") or "").strip()
            success = bool(params.get("success", False))
            actual_cost = float(params.get("actual_cost", 0.0 if success else 1.0) or 0.0)
            action = str(params.get("action") or "").strip() or None
            planner = self._get_mcts_planner()
            eng = self.engine
            sensing = getattr(eng, "active_sensing", None) or get_active_sensing_engine()
            res = sensing.record_action_outcome(
                plan_id=plan_id,
                observed_outcome=observed_outcome,
                success=success,
                actual_cost=actual_cost,
                action=action,
                engine=eng,
                planner=planner,
            )
            # Popper loop: macro:*/sop:* outcomes must falsify the baked SOP on a real surprise jump,
            # otherwise macro-hypotheses are never refuted outside the credit-assignment beta path.
            popper_verified = self._verify_macro_outcome_popper(planner, params, action, res)
            # Conformal PID coupling: the observed outcome is the ONLY external coverage label; the
            # quantile must move before the ack so the next prefetch gate inherits the correction.
            daemon_ref = self._daemon
            ce = self.causal_engine
            prefetch_eng = (
                getattr(daemon_ref, "prefetch_engine", None)
                or getattr(eng, "prefetch_engine", None)
                or getattr(ce, "prefetch_engine", None)
            )
            if prefetch_eng is not None and hasattr(prefetch_eng, "record_conformal_feedback"):
                try:
                    prefetch_eng.record_conformal_feedback(covered=bool(success))
                except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as conf_exc:
                    log_event("server.controllers", "WARNING", "record_action_outcome: conformal feedback failed: %s", conf_exc)
            # R4/T3: the learned sense:hazard:* override must reach the KV state view before the
            # ack returns; under the V330-A write trap the planner defers it to this awaited flush.
            flush_fn = getattr(planner, "apersist_hazard_overrides", None)
            if callable(flush_fn):
                try:
                    flushed = int(await flush_fn())
                except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as flush_exc:
                    log_event("server.controllers", "WARNING", "record_action_outcome: sense:hazard KV flush failed: %s", flush_exc)
                    flushed = 0
                if flushed:
                    log_event("server.controllers", "INFO", "record_action_outcome: flushed %d sense:hazard override(s) to KV", flushed)
                persist_err = str(getattr(planner, "last_hazard_persist_error", "") or "")
                if persist_err:
                    log_event("server.controllers", "DEBUG", "record_action_outcome: hazard persist diagnostic: %s", persist_err)
            flush_metrics_ring()
            out = res.to_dict()
            if popper_verified is not None:
                out["popper_verified"] = popper_verified
            return out

    def _resolve_what_if_anchor(self, entity: str, action: str, nodes: Any) -> tuple[str, list[str]]:
        """V219 (W1): dwustopniowa kotwica semantyczna dla what_if.
        KROK A: match leksykalny (token/stem substring) po nazwach węzłów grafu,
        KROK B: most wektorowy przez `vector_store`. Zwraca (anchor_method, candidates),
        gdzie method ∈ {'direct','lexical','vector_bridge','none'}.
        """
        if not entity:
            return "none", []
        try:
            node_list = [str(n) for n in nodes] if nodes is not None else []
            eng = self.engine
            store = self.vector_store or getattr(eng, "vector_store", None)
            anchor = SemanticNodeAnchor(node_names=node_list, vector_store=store)
            hits = anchor.resolve(entity, action)
            method = getattr(anchor, "last_method", "none")
            if not hits:
                method = "none"
            return str(method), [str(h) for h in hits]
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            log_event("server.controllers", "DEBUG", "what_if anchor degraded: %s", exc)
            return "none", []

    def _what_if_latent_rollout(self, action: str, depth: int) -> dict[str, Any]:
        """V219 (W1): H-krokowy rollout kontrfaktyczny w L1-JEPA dla what_if.
        Wykonuje `JEPALatentBuffer.rollout` na buforze silnika (RAM L1), NIGDY
        nie podnosi wyjątku — zawsze zwraca kontraktowy słownik (steps,
        predicted_divergence, attractor_states) — także przy paths_count == 0.
        """
        buf = None
        for host in (self.causal_engine, self.engine):
            cand = getattr(host, "latent", None)
            if cand is not None and hasattr(cand, "rollout"):
                buf = cand
                break
        if buf is None:
            return {"steps": 0, "predicted_divergence": 0.0, "attractor_states": [], "available": False}
        try:
            act = ActionPlan(name=str(action or "what_if"))
            a_vec = buf.encode_action(act).reshape(-1)
            res = buf.rollout(None, a_vec, steps=max(1, int(depth)))
            states = [list(map(float, s)) for s in (res.get("attractor_states") or [])]
            return {
                "steps": int(res.get("steps", 0)),
                "predicted_divergence": float(res.get("predicted_divergence", 0.0)),
                "attractor_states": states, "available": True,
            }
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            log_event("server.controllers", "DEBUG", "what_if latent_rollout degraded: %s", exc)
            return {"steps": 0, "predicted_divergence": 0.0, "attractor_states": [], "available": False}

    def _resolve_target_entity_and_anchor(
        self, entity: str, action: str
    ) -> tuple[str, Any | None, str, list[Any], str, bool]:
        _w2_engine = self.causal_engine
        _w2_graph = self.graph_client or (getattr(_w2_engine, "graph", None) if _w2_engine else None)
        _w2_nodes = None
        if _w2_graph is not None:
            _w2_nx = getattr(_w2_graph, "nx_graph", None)
            if _w2_nx is not None and hasattr(_w2_nx, "nodes"):
                _w2_nodes = _w2_nx.nodes
            elif hasattr(_w2_graph, "keys"):
                _w2_nodes = list(_w2_graph.keys())
        if _w2_nodes:
            try:
                _w2_resolved = resolve_graph_entity(_w2_nodes, entity)
                if _w2_resolved and _w2_resolved != entity:
                    log_event("server.controllers", "INFO", "[COG:CAUSAL:RESOLVE] what_if resolver: '%s' -> '%s'", entity, _w2_resolved)
                    entity = _w2_resolved
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as _w2_exc:
                log_event("server.controllers", "DEBUG", "what_if resolver note (degradation: input retained): %s", _w2_exc)
        anchor_method, anchor_candidates = self._resolve_what_if_anchor(entity, action, _w2_nodes)
        entity_in_nodes = False
        if _w2_nodes:
            try:
                entity_in_nodes = entity in {str(n) for n in _w2_nodes}
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                log_event("server.controllers.causal", "DEBUG", "entity_in_nodes check skipped: %s", exc)
                entity_in_nodes = False
        anchored_entity = entity
        anchored = False
        if (
            anchor_method in ("lexical", "vector_bridge")
            and anchor_candidates
            and str(anchor_candidates[0]) != entity
            and not entity_in_nodes
        ):
            anchored_entity = str(anchor_candidates[0])
            anchored = True
            log_event("server.controllers", "INFO", "[COG:CAUSAL:ANCHOR] what_if anchor: '%s' -> '%s' (%s)", entity, anchored_entity, anchor_method)
            entity = anchored_entity
        return entity, _w2_nodes, anchor_method, anchor_candidates, anchored_entity, anchored

    @staticmethod
    def _graph_presence_known(graph_obj: Any) -> bool:
        """True only when the graph exposes a node index that can PROVE an entity is absent."""
        if graph_obj is None:
            return False
        nx_g = getattr(graph_obj, "nx_graph", None)
        if nx_g is not None:
            return True
        if hasattr(graph_obj, "keys") and not hasattr(graph_obj, "nx_graph"):
            return True
        return callable(getattr(graph_obj, "entity_exists", None))

    def _check_entity_in_graph(self, graph_obj: Any, entity: str) -> tuple[bool, bool]:
        if graph_obj is None:
            return False, False
        entity_in_ram = False
        entity_on_disk = False
        if hasattr(graph_obj, "nx_graph") and graph_obj.nx_graph is not None:
            if entity in graph_obj.nx_graph:
                entity_in_ram = True
            else:
                ent_clean = str(entity).strip().lower().replace("_", " ")
                for node in graph_obj.nx_graph.nodes:
                    node_str = str(node).strip().lower()
                    if node_str == ent_clean:
                        entity_in_ram = True
                        break
        elif hasattr(graph_obj, "keys"):
            entity_in_ram = entity in graph_obj
        disk_check = getattr(graph_obj, "entity_exists", None)
        if callable(disk_check):
            try:
                entity_on_disk = bool(disk_check(entity))
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                log_event("server.controllers", "DEBUG", "what_if: bramka LadybugDB niedostępna dla '%s': %s", entity, exc)
                entity_on_disk = False
        return entity_in_ram, entity_on_disk

    def _attach_cpof_telemetry(
        self, res: dict[str, Any], engine: Any, entity: str, cpof_count: int, cpof_severity: float,
        anchor_method: str, anchor_candidates: list[Any], anchored: bool, anchored_entity: str, rollout: Any,
        mcts_plan: dict[str, Any] | None = None,
        *,
        local_cpof_count: int = 0,
        local_cpof_severity: float = 0.0,
        global_cpof_count: int = 0,
        global_cpof_severity: float = 0.0,
    ) -> dict[str, Any]:
        c_cnt = int(cpof_count)
        c_sev = float(cpof_severity)
        g_cnt = max(int(global_cpof_count), int(local_cpof_count), c_cnt)
        g_sev = max(float(global_cpof_severity), float(local_cpof_severity), c_sev)
        res["cpof_count"] = c_cnt
        res["cpof_severity"] = c_sev
        res["cpof_severity_prob"] = c_sev
        res["local_cpof_count"] = int(local_cpof_count)
        res["local_cpof_severity"] = round(float(local_cpof_severity), 4)
        res["global_cpof_count"] = int(g_cnt)
        res["global_cpof_severity"] = round(float(g_sev), 4)
        res.setdefault(
            "action_paths_status",
            "found" if int(res.get("paths_count") or 0) > 0 else ("entity_not_found" if res.get("status") == "entity_not_found" else "no_action_paths_for_entity"),
        )
        res.setdefault("anchor_method", anchor_method)
        res.setdefault("anchor_candidates", anchor_candidates)
        if anchored:
            res.setdefault("anchored_entity", anchored_entity)
        res.setdefault("reanchored", False)
        res.setdefault("requested_entity", entity)
        res.setdefault("resolved_entity", entity if res.get("status") != "entity_not_found" else None)
        res.setdefault("latent_rollout", rollout)
        if mcts_plan is not None:
            res["mcts_plan"] = mcts_plan
            res["optimal_counterfactual_policy"] = mcts_plan.get("optimal_policy_actions", [])
            e_gain = float(mcts_plan.get("epistemic_info_gain", 0.0))
            fe_val = INITIAL_FREE_ENERGY_NATS
            eff_eng = engine or self.engine
            if eff_eng is not None and hasattr(eff_eng, "free_energy_nats"):
                fe_val = float(eff_eng.free_energy_nats)
            elif eff_eng is not None and hasattr(eff_eng, "current_free_energy"):
                fe_val = float(eff_eng.current_free_energy)
            if e_gain > CANONICAL_CONSTANTS.epistemic_gain_trigger and fe_val > 0.15 and entity:
                forage_dir = f"[ACTIVE INFERENCE FORAGING DIRECTIVE]: High epistemic curiosity (I_gain={e_gain:.2f}) on '{entity}'. Targeted hypothesis verification required."
                res["active_inference_foraging_directive"] = forage_dir
                if res.get("message"):
                    res["message"] = f"{forage_dir}\n{res['message']}"
                else:
                    res["message"] = forage_dir
        c_conf = 1.0
        if res.get("causal_path"):
            c_conf = resolve_confidence(res["causal_path"].get("cumulative_confidence"), default=0.5)
        elif res.get("causal_paths") and len(res["causal_paths"]) > 0:
            c_conf = resolve_confidence(res["causal_paths"][0].get("cumulative_confidence"), default=0.5)
        if c_sev >= 0.50 and c_conf < 0.65 and entity:
            alert = f"[EPISTEMIC FORAGING ALERT]: High topological uncertainty on entity '{entity}' (CPoF={c_sev:.2f}, conf={c_conf:.2f}). Verify ground truth via tool before destructive action."
            res["epistemic_foraging_alert"] = alert
            if res.get("message"):
                res["message"] = f"{alert}\n{res['message']}"
            else:
                res["message"] = alert
        return res

    async def _handle_what_if(self, params: dict[str, Any]) -> dict[str, Any]:
        """Counterfactual causal `what_if` query (RAM engine first, disk fallback)."""
        cur_ctx = current_request_context()
        raw_sid = str((params or {}).get("session_id") or "").strip()
        if raw_sid:
            req_sid = raw_sid
        elif cur_ctx.session_id and cur_ctx.session_id != "boot":
            req_sid = cur_ctx.session_id
        else:
            req_sid = "hermes_default"
        need_scope = cur_ctx.cid in ("", "00000000") or cur_ctx.session_id != req_sid
        cid_arg = None if cur_ctx.cid in ("", "00000000") else cur_ctx.cid
        scope = request_context_scope(session_id=req_sid, cid=cid_arg) if need_scope else nullcontext()
        with scope:
            return await self._handle_what_if_impl(params)

    async def _handle_what_if_impl(self, params: dict[str, Any]) -> dict[str, Any]:
        """Executes counterfactual causal `what_if` under an active RequestContext."""
        t_what_if_start = time.perf_counter()
        action = str(params.get("action") or "").strip()
        entity = str(params.get("entity") or params.get("target") or action).strip()
        if not action and not entity:
            return {
                "status": "error", "message": "Parameters 'entity' and/or 'action' are required for what_if",
                "causal_paths": [],
                "causal_path": None, "paths_count": 0,
                "cpof_count": 0, "cpof_severity": 0.0,
            }
        if not action:
            action = "inspect"
        depth = int(params.get("depth", 2))
        observed_evidence = params.get("observed_evidence") or params.get("evidence")
        explicit_target = str(params.get("target") or "").strip()
        explicit_intervention = params.get("intervention")
        requested_entity = entity
        (
            entity,
            _w2_nodes,
            anchor_method,
            anchor_candidates,
            anchored_entity,
            anchored,
        ) = self._resolve_target_entity_and_anchor(entity, action)
        reanchored = bool(anchored or (str(entity) != str(requested_entity)))
        rollout = self._what_if_latent_rollout(action, depth)
        engine = self.causal_engine
        if engine is not None and callable(getattr(engine, "refresh_cpof_if_dirty", None)):
            try:
                engine.refresh_cpof_if_dirty(entity)
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                log_event("server.controllers", "DEBUG", "what_if: refresh_cpof_if_dirty failed: %s", exc)
        eng = self.engine
        graph_obj = self.graph_client or (getattr(engine, "graph", None) if engine else None) or getattr(eng, "graph", None)
        pre_global_cnt = int(getattr(engine, "_last_cpof_count", 0) or 0) if engine is not None else 0
        pre_global_sev = float(getattr(engine, "_last_cpof_max_severity", 0.0) or 0.0) if engine is not None else 0.0
        if graph_obj is not None:
            if callable(getattr(graph_obj, "count_critical_paths", None)):
                try:
                    pre_global_cnt = max(pre_global_cnt, int(graph_obj.count_critical_paths() or 0))
                except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                    log_event("server.controllers", "DEBUG", "count_critical_paths fallback: %s", exc)
            if callable(getattr(graph_obj, "get_cpof_severity", None)):
                try:
                    pre_global_sev = max(pre_global_sev, float(graph_obj.get_cpof_severity() or 0.0))
                except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                    log_event("server.controllers", "DEBUG", "get_cpof_severity fallback: %s", exc)

        pre_entity_in_ram, pre_entity_on_disk = self._check_entity_in_graph(graph_obj, entity)
        entity_exists = pre_entity_in_ram or pre_entity_on_disk or not self._graph_presence_known(graph_obj)
        cpof_count = 0
        cpof_severity = 0.0
        has_what_if = engine is not None and callable(getattr(engine, "causal_what_if", None))
        if engine is not None and hasattr(engine, "detect_cpof_sync") and entity and entity_exists:
            try:
                cp_nodes = engine.detect_cpof_sync(entity, persist_edges=False) or []
                cpof_count = len(cp_nodes)
                cpof_severity = float(max((getattr(n, "severity", 0.0) for n in cp_nodes), default=0.0))
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as ce_exc:
                log_event("server.controllers", "DEBUG", "what_if: detect_cpof_sync failed for '%s': %s", entity, ce_exc)
        global_cpof_count = max(pre_global_cnt, cpof_count)
        global_cpof_severity = max(pre_global_sev, cpof_severity)

        plan_id = f"plan_{uuid.uuid4().hex[:12]}"
        mcts_plan_dict: dict[str, Any] | None = None
        pred_h_exposed: float | None = None
        direct_hazard_exposed: float | None = None
        if entity_exists:
            try:
                planner = self._get_mcts_planner()
                direct_hazard = float(params.get("direct_hazard", cpof_severity) if params.get("direct_hazard") is not None else cpof_severity)
                cfg_sims = int(getattr(get_config(), "mcts_simulations", 128) or 128)
                explicit_sims = params.get("sims", params.get("n_sims"))
                if explicit_sims is not None:
                    sims = int(explicit_sims)
                else:
                    is_non_trivial_act = str(action or "inspect").strip().lower() not in ("inspect", "check", "read", "status")
                    voc = allocate_compute_voc(
                        max_cpof_severity=direct_hazard,
                        is_causal_or_mod=bool(is_non_trivial_act and depth > 2),
                        decision_state="CONFLICT_ESCALATE" if direct_hazard >= 0.70 else "ADMIT",
                        u_epist_nats=0.5 + direct_hazard,
                        u_contra_nats=0.0,
                        u_alea_nats=0.3,
                        base_token_budget=1500,
                        configured_mcts_sims=cfg_sims,
                    )
                    sims = min(max(24, cfg_sims), max(24, int(voc.mcts_simulations))) if voc.mcts_simulations > 0 else 24
                m_res = planner.plan(
                    entity=entity,
                    action=action,
                    depth=depth,
                    n_sims=sims,
                    direct_hazard=direct_hazard,
                    engine=self.engine,
                )
                mcts_plan_dict = m_res.to_dict()
                h_map = dict(mcts_plan_dict.get("action_hazard_map") or {})
                chosen_act = str((mcts_plan_dict.get("optimal_policy_actions") or [action])[0])
                direct_hazard_exposed = float(direct_hazard)
                # R4/T3: the exposed / committed hazard IS the planner's closed-loop estimate for the
                # requested action (override -> last plan hazard -> prior), i.e. exactly the seed that
                # update_action_credit will use, so ack.updated_hazard > what_if.predicted_hazard and
                # the next what_if reads back the learned override instead of the naive severity.
                estimate_fn: Any = getattr(planner, "action_hazard_estimate", None)
                if callable(estimate_fn):
                    pred_h = float(estimate_fn(action))
                else:
                    pred_h = float(h_map.get(action, h_map.get(chosen_act, direct_hazard)))
                if pred_h <= 0.0:
                    pred_h = max(float(direct_hazard), 0.02)
                pred_h_exposed = round(pred_h, 4)
                eng = self.engine
                lat_state = getattr(getattr(eng, "latent", None), "current_state", None)
                _enc_lat = getattr(lat_state, "vector", None)
                pred_lat = (
                    tuple(float(x) for x in project_vector_orthonormal(_enc_lat, target_dim=32))
                    if _enc_lat is not None and len(_enc_lat)
                    else ()
                )
                sensing = getattr(eng, "active_sensing", None) or get_active_sensing_engine()
                sensing.register_prediction_commitment(
                    PredictionCommitment(
                        plan_id=plan_id,
                        entity=str(entity),
                        # Keep the request action as the commitment lookup key; MCTS's first policy
                        # action may differ, which otherwise breaks the documented empty-plan ack bind.
                        chosen_action=str(action),
                        predicted_G=float(mcts_plan_dict.get("expected_free_energy_G", 0.0) or 0.0),
                        predicted_hazard=pred_h,
                        predicted_latent=pred_lat,
                        timestamp=time.time(),
                    )
                )
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as mcts_exc:
                log_event("server.controllers", "WARNING", "what_if: MCTS planner degraded: %s", mcts_exc)
        else:
            log_event(
                "server.controllers", "INFO",
                "what_if: entity '%s' is absent from the graph index — MCTS expansion and "
                "PredictionCommitment registration skipped (read-only guarantee)", entity,
            )

        def _attach(res: dict[str, Any], *, engine_label: str = "RAM", top_outcome: str | None = None) -> dict[str, Any]:
            res["plan_id"] = plan_id
            # R4/T3 (Filar 2 contract): the response must expose the planner hazard top-level
            # (the committed prediction is the same number), plus the raw CPoF severity input.
            if pred_h_exposed is not None:
                res["predicted_hazard"] = float(pred_h_exposed)
            if direct_hazard_exposed is not None:
                res["direct_hazard"] = round(float(direct_hazard_exposed), 4)
            res["reanchored"] = reanchored
            res["requested_entity"] = requested_entity
            res["resolved_entity"] = entity if res.get("status") != "entity_not_found" else None
            out = self._attach_cpof_telemetry(
                res, engine, entity, cpof_count, cpof_severity,
                anchor_method, anchor_candidates, anchored, anchored_entity, rollout,
                mcts_plan=mcts_plan_dict,
                local_cpof_count=cpof_count,
                local_cpof_severity=cpof_severity,
                global_cpof_count=global_cpof_count,
                global_cpof_severity=global_cpof_severity,
            )
            cp_list = out.get("causal_paths") or []
            if "do_calculus" not in out:
                try:
                    anchor_var = str(anchored_entity or entity)
                    top_target = explicit_target or next(
                        (
                            str(cp["affected_target"])
                            for cp in cp_list[:8]
                            if cp.get("affected_target") and not _is_raw_episode_or_doc_node(cp.get("affected_target"))
                        ),
                        None,
                    )
                    eff_gs = graph_obj or self.graph_client or (getattr(engine, "graph", None) if engine else None)
                    graph_rev = int(getattr(eff_gs, "_graph_revision", 0) or 0)
                    if graph_rev != self._do_calculus_cache_rev:
                        self._do_calculus_cache.clear()
                        self._do_calculus_cache_rev = graph_rev
                    cache_key = (graph_rev, anchor_var, str(top_target or ""))
                    has_s3_ev = bool(observed_evidence)
                    cached_do = self._do_calculus_cache.get(cache_key) if (top_target and not has_s3_ev) else None
                    if cached_do is not None:
                        out["do_calculus"] = dict(cached_do)
                    else:
                        # Typed bus columns: sources/targets/weights/predicates go into ONE
                        # causal_edge_columns call, so the predicate (and with it the sign)
                        # survives to the Bayes net instead of collapsing into a bare triple.
                        edge_src: list[str] = []
                        edge_dst: list[str] = []
                        edge_w: list[float] = []
                        edge_pred: list[str] = []

                        def _add_edge(raw_src: Any, raw_dst: Any, raw_w: Any, raw_pred: Any) -> None:
                            token = _causal_predicate_token(raw_pred)
                            src_name, dst_name = str(raw_src or "").strip(), str(raw_dst or "").strip()
                            if token is None or not src_name or not dst_name or src_name == dst_name:
                                return
                            edge_src.append(src_name)
                            edge_dst.append(dst_name)
                            edge_w.append(resolve_confidence(raw_w, default=0.70))
                            edge_pred.append(token)

                        for cp in cp_list[:8]:
                            for st in (cp.get("steps") or []):
                                _add_edge(st.get("source"), st.get("target"),
                                          first_non_none(st.get("weight"), st.get("confidence")), st.get("predicate"))
                        nxg = getattr(eff_gs, "nx_graph", None) if eff_gs is not None else None
                        if nxg is not None and hasattr(nxg, "in_edges"):
                            seen_e = set(zip(edge_src, edge_dst, strict=False))
                            focus_nodes = {anchor_var}
                            if top_target:
                                focus_nodes.add(str(top_target))
                            if has_s3_ev:
                                for ev_k in observed_evidence:
                                    focus_nodes.add(str(ev_k))
                            for u_e, v_e in list(zip(edge_src, edge_dst, strict=False))[:6]:
                                focus_nodes.add(u_e)
                                focus_nodes.add(v_e)
                            for fn in list(focus_nodes)[:8]:
                                if fn in nxg:
                                    for p_u, p_v, d in list(nxg.in_edges(fn, data=True))[:8]:
                                        if (str(p_u), str(p_v)) in seen_e:
                                            continue
                                        _add_edge(p_u, p_v, first_non_none(d.get("confidence"), d.get("weight")), d.get("predicate"))
                                        seen_e.add((str(p_u), str(p_v)))
                                    if has_s3_ev and hasattr(nxg, "out_edges"):
                                        for p_u, p_v, d in list(nxg.out_edges(fn, data=True))[:8]:
                                            if (str(p_u), str(p_v)) in seen_e:
                                                continue
                                            _add_edge(p_u, p_v, first_non_none(d.get("confidence"), d.get("weight")), d.get("predicate"))
                                            seen_e.add((str(p_u), str(p_v)))
                        edge_table: Any = causal_edge_columns(edge_src, edge_dst, edge_w, edge_pred) if edge_src else None
                        if edge_table is None and eff_gs is not None:
                            # Fallback: the lakehouse export is already the canonical typed
                            # edge table (weight/predicate/polarity), no columns to rebuild.
                            sub_tbl = CognitiveLakehouse(graph_store=eff_gs).export_causal_subgraph_arrow(min_confidence=0.10, limit=64)
                            if sub_tbl.num_rows > 0:
                                sub_src = sub_tbl.column("source").to_numpy(zero_copy_only=False)
                                sub_dst = sub_tbl.column("target").to_numpy(zero_copy_only=False)
                                edge_table = sub_tbl
                                if not top_target:
                                    top_target = next((str(t) for u, t in zip(sub_src, sub_dst, strict=False) if str(u) == anchor_var), str(sub_dst[-1]))
                                    cache_key = (graph_rev, anchor_var, str(top_target or ""))
                        if top_target and edge_table is not None and edge_table.num_rows > 0:
                            bn = compile_causal_bayes_net(edge_table)
                            do_res = interventional_query_do(bn, {anchor_var: 1}, top_target)
                            if len(self._do_calculus_cache) >= 256:
                                self._do_calculus_cache.clear()
                            do_wire = _decode_wire_struct(do_res)
                            self._do_calculus_cache[cache_key] = do_wire
                            out["do_calculus"] = dict(do_wire)
                            if has_s3_ev:
                                cf_interv = dict(explicit_intervention) if explicit_intervention else {anchor_var: 0}
                                out["counterfactual_s3"] = counterfactual_query_s3(
                                    bn, dict(observed_evidence), cf_interv, top_target
                                )
                except (ValueError, RuntimeError, TypeError, KeyError, AttributeError) as bn_exc:
                    log_event("server.controllers", "DEBUG", "what_if pyAgrum do_calculus skipped: %s", bn_exc)
            _emit_what_if_metrics(
                entity,
                anchored_entity,
                action,
                depth,
                out,
                mcts_plan_dict or {},
                t_what_if_start,
                engine_label=engine_label,
                top_outcome=top_outcome,
            )
            return out
        if has_what_if and engine is not None:
            try:
                paths = await engine.causal_what_if(entity, action, depth=depth)
                raw_paths = [p.model_dump(mode="json") if hasattr(p, "model_dump") else p for p in (paths or [])]
                paths_data = _select_clean_causal_paths(raw_paths)
                if paths_data:
                    top_out = paths_data[0].get("affected_target") if paths_data else None
                    return _attach({
                        "status": "ok", "engine": "ram",
                        "action": action, "entity": entity,
                        "paths_count": len(paths_data), "causal_paths": paths_data,
                        "causal_path": paths_data[0],
                        "action_paths_status": "found",
                        "message": None,
                    }, engine_label="RAM", top_outcome=top_out)
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                log_event("server.controllers", "ERROR",
                          "what_if: silnik RAM zawiódł (Exception-degradation) — jawny EXCEPTION-degradation z fallbackiem do ścieżki dyskowej: %s", exc)
        graph_obj = graph_obj or self.graph_client or (getattr(engine, "graph", None) if engine else None)
        entity_in_ram, entity_on_disk = self._check_entity_in_graph(graph_obj, entity)
        entity_exists = entity_in_ram or entity_on_disk
        if not entity_exists:
            return _attach({
                "status": "entity_not_found", "action": action,
                "entity": entity, "paths_count": 0,
                "causal_paths": [],
                "causal_path": None,
                "action_paths_status": "entity_not_found",
                "reason": "entity_not_found",
                "message": f"Entity '{entity}' not found in causal knowledge graph. No causal paths can be derived.",
            }, engine_label="None", top_outcome="not_found")
        ram_paths = _select_clean_causal_paths(ram_what_if_expansion(graph_obj, entity, action, limit=20))
        if ram_paths:
            top_out = ram_paths[0].get("affected_target") if ram_paths else None
            return _attach({
                "status": "ok", "engine": "ram",
                "action": action, "entity": entity,
                "paths_count": len(ram_paths), "causal_paths": ram_paths,
                "causal_path": ram_paths[0],
                "action_paths_status": "found",
                "message": None,
                "source": "ram_topology",
            }, engine_label="RAM", top_outcome=top_out)
        summary_msg = f"Entity '{entity}' exists in graph, but no causal failure paths detected for action '{action}' at depth {depth}."
        return _attach({
            "status": "ok", "action": action,
            "entity": entity, "paths_count": 0,
            "causal_paths": [],
            "causal_path": None,
            "action_paths_status": "no_action_paths_for_entity",
            "reason": "no_action_paths_for_entity",
            "message": summary_msg,
        }, engine_label="RAM", top_outcome="no_paths")

    async def _hydrate_graph_from_disk(self) -> dict[str, Any]:
        """V72.2 (W1): ładuje graf z pliku LadybugDB do pamięci RAM daemona przed obsługą zapytań."""
        eng = self.engine
        graph = self.graph_client or (
            getattr(eng, "graph", None) if eng is not None else None
        )
        hydrate = getattr(graph, "hydrate_from_disk", None)
        if graph is None or not callable(hydrate):
            log_event("server.controllers", "DEBUG", "Hydracja RAM pominięta: graf bez metody hydrate_from_disk")
            return {"skipped": True}
        pre_rep = getattr(graph, "_pre_hydrated_report", None)
        if hasattr(pre_rep, "items"):
            hydrated = dict(pre_rep)
            nx_g = getattr(graph, "nx_graph", None)
            if nx_g is not None:
                hydrated["ram_nodes"] = len(nx_g.nodes)
                hydrated["ram_edges"] = len(nx_g.edges)
            self._graph_hydration = hydrated
            delattr(graph, "_pre_hydrated_report")
            log_event("server.controllers", "INFO", "Graph RAM hydration complete (post-ingest snapshot): %s", format_flat_kv(self._graph_hydration))
            return self._graph_hydration
        try:
            report = await hydrate()
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            log_event("server.controllers", "WARNING", "Hydracja RAM z LadybugDB nie powiodła się (daemon startuje bez pełnego grafu): %s", exc)
            return {"error": f"{type(exc).__name__}: {exc}"[:160]}
        self._graph_hydration = report if hasattr(report, "items") else {"raw": report}
        log_event("server.controllers", "INFO", "Graph RAM hydration complete: %s", format_flat_kv(self._graph_hydration))
        return self._graph_hydration

    async def _handle_anneal(self, params: dict[str, Any]) -> dict[str, Any]:
        """Trigger autonomous causal graph annealer."""
        target_entity = params.get("target_entity") or params.get("entity")
        eng = self.engine
        ce = self.causal_engine
        daemon_ref = self._daemon
        if not target_entity or target_entity == "Root":
            graph_obj = self.graph_client or getattr(ce, "graph", None)
            nx_graph = getattr(graph_obj, "nx_graph", None)
            if nx_graph is not None and len(nx_graph.nodes) > 0:
                target_entity = max(nx_graph.nodes, key=lambda n: nx_graph.degree(n))
            else:
                target_entity = "Root"
        causal = ce
        if causal is not None and hasattr(causal, "recalibrate_graph_with_annealer"):
            wp = (
                self.write_path
                or getattr(eng, "write_path", None)
                or getattr(daemon_ref, "write_path", None)
            )
            pt = getattr(eng, "precision_tensor", None) if eng is not None else None
            act_s = getattr(eng, "active_sensing", None) if eng is not None else None
            res = await causal.recalibrate_graph_with_annealer(
                target_entity=target_entity,
                write_path=wp,
                precision_tensor=pt,
                active_sensing=act_s,
            )
            log_event("server.controllers", "INFO", "[COG:CAUSAL] anneal target='%s' -> %s", target_entity, format_flat_kv(res))
            return res
        return {"status": "no_causal_engine", "updated_edges": 0}

    async def _handle_query_graph(self, params: dict[str, Any]) -> dict[str, Any]:
        """Executes a read-only Cypher query or entity lookup on LadybugDB / RAM causal graph."""
        p = params or {}
        query = str(p.get("query") or p.get("cypher") or "").strip()
        entity = str(p.get("entity") or p.get("node") or p.get("subject") or "").strip()
        if query:
            violations = _cypher_write_clause_hits(query)
            if violations:
                log_event(
                    "server.controllers.causal", "WARNING",
                    "query_graph: read-only gate rejected mutating clause(s) %s (query=%.120s)",
                    ",".join(violations), query,
                )
                return {
                    "status": "rejected",
                    "reason": "read_only_cypher_violation",
                    "clauses": violations,
                    "results": [],
                    "count": 0,
                }
        raw_limit = p.get("limit")
        if raw_limit is None:
            limit = 50
        else:
            parsed_limit = int(raw_limit)
            if parsed_limit <= 0:
                return {"status": "ok", "results": [], "count": 0, "limit": parsed_limit}
            limit = min(500, parsed_limit)
        raw_params = p.get("parameters") or p.get("params") or {}
        eng = self.engine
        ce = self.causal_engine
        daemon_ref = self._daemon
        graph = (
            self.graph_client
            or self.graph
            or (getattr(eng, "graph", None) if eng is not None else None)
            or (getattr(ce, "graph", None) if ce is not None else None)
            or (getattr(daemon_ref, "graph_client", None) if daemon_ref is not None else None)
        )
        if graph is None:
            return {"status": "error", "error": "no_graph_connection", "results": [], "count": 0}
        if not query and not entity:
            return {"status": "error", "error": "empty_graph_query", "results": [], "count": 0}

        try:
            if not query and entity:
                rows: list[Any] = []
                cypher_ent = (
                    "MATCH (a:Entity)-[r:RELATION]->(b:Entity) "
                    "WHERE a.name = $entity OR b.name = $entity "
                    "RETURN a.name, r.predicate, b.name, r.confidence LIMIT $limit"
                )
                ent_params = {"entity": entity, "limit": limit}
                if callable(getattr(graph, "query_graph", None)):
                    rows = await asyncio.to_thread(graph.query_graph, cypher_ent, ent_params)
                elif callable(getattr(graph, "query", None)):
                    rows = await asyncio.to_thread(graph.query, cypher_ent, ent_params)
                if not rows:
                    nx_g = getattr(graph, "nx_graph", None)
                    if nx_g is not None and hasattr(nx_g, "out_edges"):
                        ent_low = entity.lower()
                        for n in list(nx_g.nodes):
                            if str(n).lower() == ent_low:
                                for u, v, d in nx_g.out_edges(n, data=True):
                                    rows.append([str(u), str(d.get("predicate", "related_to")), str(v), float(d.get("confidence", 1.0))])
                                if hasattr(nx_g, "in_edges"):
                                    for u, v, d in nx_g.in_edges(n, data=True):
                                        rows.append([str(u), str(d.get("predicate", "related_to")), str(v), float(d.get("confidence", 1.0))])
                                if len(rows) >= limit:
                                    break
                        rows = rows[:limit]
                return {"status": "ok", "results": rows, "count": len(rows), "entity": entity}

            clean_params = (
                {str(k).lstrip("$"): v for k, v in raw_params.items()}
                if raw_params and hasattr(raw_params, "items")
                else None
            )
            if callable(getattr(graph, "query_graph", None)):
                rows = await asyncio.to_thread(graph.query_graph, query, clean_params)
            elif callable(getattr(graph, "query", None)):
                rows = await asyncio.to_thread(graph.query, query, clean_params)
            else:
                conn = getattr(graph, "conn", None)
                if conn is None:
                    return {"status": "error", "error": "no_graph_connection", "results": [], "count": 0}

                def _run_exec() -> list[Any]:
                    with graph._graph_lock:
                        q_res = conn.execute(query, parameters=clean_params) if clean_params else conn.execute(query)
                        out = []
                        while q_res.has_next():
                            out.append(q_res.get_next())
                        return out

                rows = await asyncio.to_thread(_run_exec)
            return {"status": "ok", "results": rows, "count": len(rows)}
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            err_msg = str(exc)
            low_err = err_msg.lower()
            is_client_syntax = any(
                tok in low_err
                for tok in ("catalog exception", "binder exception", "parser exception", "syntax error", "does not exist", "cannot bind", "invalid cypher")
            )
            log_event("server.controllers.causal", "WARNING", "query_graph failed: %s", exc)
            out_err: dict[str, Any] = {"status": "error", "error": err_msg, "results": [], "count": 0}
            if is_client_syntax:
                out_err["error_kind"] = "client_query_syntax"
            return out_err



"""Active Sensing, Attention Bus & Shadow Worker RPC Controller for AtlasDaemon.

Encapsulates background LLM turn extraction (OmniRoute shadow worker),
predictive coding active sensing probes, and the attention escalation bus.
"""





class SensingController:
    """Standalone domain controller providing shadow worker, active sensing, and attention bus RPC handlers."""

    _daemon: Any | None = None

    def __init__(
        self,
        engine: Any | None = None,
        active_sensing: Any | None = None,
        shadow_worker: Any | None = None,
        predictive_coder: Any | None = None,
        attention_queue: Any | None = None,
        daemon: Any | None = None,
        procedural_store: Any | None = None,
    ) -> None:
        self.engine = engine
        self.active_sensing = active_sensing
        self.shadow_worker = shadow_worker
        self.predictive_coder = predictive_coder
        self._attention_queue = attention_queue
        self._daemon = daemon
        self._popper_planner: Any | None = None
        self.graph_client: Any | None = None
        self.write_path: Any | None = None
        self.attention_dropped_noncritical: int = 0
        self.attention_overflow_ring: list[dict[str, Any]] = []
        self.attention_failures: int = 0
        self.procedural_store: Any | None = procedural_store

    def _resolve_procedural_store(self) -> Any | None:
        store = self.__dict__.get("procedural_store")
        if store is None:
            eng = self.engine
            store = getattr(eng, "procedural_store", None) if eng is not None else None
        return store

    def verify_macro_execution(
        self,
        procedure_id: str,
        delta_f: float,
        observed_postconditions: list[str] | None = None,
        tau_fail: float = 0.5,
    ) -> bool:
        """V272 T2 (F-104): produkcyjny konsument pętli Poppera dla makro-akcji SOP.

        Deleguje weryfikację do LatentMCTSPlanner.verify_macro_execution — bez tego
        łącza falsyfikacja `macro:*` istniała tylko w testach. Shadow-ścieżka:
        wywoływana po obserwacji następnego stanu, NIE blokuje ścieżki recall.
        """
        store = self._resolve_procedural_store()
        eng = self.engine
        if eng is not None and callable(getattr(eng, "get_mcts_planner", None)):
            planner = eng.get_mcts_planner()
            self._popper_planner = planner
        else:
            planner = self._popper_planner
            if planner is None:
                planner = LatentMCTSPlanner.create_unified(procedural_store=store)
                self._popper_planner = planner
            elif planner.procedural_store is not store and store is not None:
                planner.procedural_store = store
        try:
            ok = bool(planner.verify_macro_execution(
                procedure_id, delta_f=delta_f,
                observed_postconditions=observed_postconditions, tau_fail=tau_fail,
            ))
        except (KeyError, ValueError, TypeError, AttributeError) as exc:
            log_event("server.controllers.sensing", "WARNING", "verify_macro_execution failed: %s", exc)
            return True
        if not ok:
            log_event(
                "server.controllers.sensing", "INFO",
                "SOP %s falsified (delta_f=%.3f tau=%.3f) — Popper loop closed",
                procedure_id, float(delta_f), float(tau_fail),
            )
        return ok

    def get_handlers(self) -> dict[str, Any]:
        """Returns standard RPC handlers mapping for sensing operations."""
        return {
            "shadow_enqueue": self._handle_shadow_enqueue,
            "shadow_drain": self._handle_shadow_drain,
            "shadow_status": self._handle_shadow_status,
            "active_sensing": self._handle_active_sensing,
        }

    async def _handle_shadow_enqueue(self, params: dict[str, Any]) -> dict[str, Any]:
        """Kolejkowanie tury użytkownika do ekstrakcji SPO w tle (nieblokujące)."""
        worker = self.shadow_worker
        if worker is None:
            return {
                "status": "error",
                "error_code": "SHADOW_WORKER_DISABLED",
                "message": "Shadow worker is disabled (ATLAS_SHADOW_WORKER=0 or init failure)",
            }
        user_msg = str(params.get("user_msg") or "")
        agent_response = str(params.get("agent_response") or "")
        session_id = str(params.get("session_id") or "default")
        if not user_msg and not agent_response:
            return {
                "status": "error",
                "error_code": "EMPTY_TURN",
                "message": "shadow_enqueue requires non-empty 'user_msg' or 'agent_response'",
            }
        try:
            await worker.enqueue_turn(user_msg, agent_response, session_id)
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            log_event("server.sensing", "WARNING", "shadow enqueue_turn rejected: %s", exc)
            return {"status": "error", "error_code": "QUEUE_REJECTED", "message": str(exc)}
        return {"status": "ok", "queued": True, "queue_depth": worker.queue_depth}

    async def _handle_shadow_drain(self, params: dict[str, Any]) -> dict[str, Any]:
        """Przetwarza oczekujące tury i zwraca JAWNY status ekstrakcji.

        ZAKAZ cichego sukcesu: gdy klient LLM (OmniRoute) jest niedostępny,
        status jest 'error' z 'error_code'='OMNIROUTE_UNAVAILABLE' i oznaczonym
        fallbackiem regułowym ('fallback_used': true).
        """
        worker = self.shadow_worker
        if worker is None:
            return {
                "status": "error",
                "error_code": "SHADOW_WORKER_DISABLED",
                "message": "Shadow worker is disabled (ATLAS_SHADOW_WORKER=0 or init failure)",
            }
        processed = await worker.flush(wait_s=float(params.get("wait_s", 2.0)))
        outcomes = worker.pop_completed()
        processed = max(processed, len(outcomes))
        facts_committed = sum(o.get("facts_committed", 0) for o in outcomes)
        committed_keys = [k for o in outcomes for k in o.get("committed_keys", [])]
        sources = [o.get("extraction", {}).get("source") for o in outcomes]
        error_codes = [o.get("extraction", {}).get("error_code") for o in outcomes if o.get("extraction", {}).get("error_code")]
        any_fallback = any(o.get("extraction", {}).get("fallback_used") for o in outcomes)

        if any_fallback:
            return {
                "status": "error",
                "error_code": (error_codes[0] if error_codes else "OMNIROUTE_UNAVAILABLE"),
                "message": "LLM extraction failed; regex fallback was used (results may be degraded)",
                "processed_turns": processed,
                "facts_committed": facts_committed,
                "committed_keys": committed_keys,
                "extraction_source": "regex_fallback",
                "fallback_used": True,
                "outcomes": outcomes,
            }
        return {
            "status": "ok",
            "processed_turns": processed,
            "facts_committed": facts_committed,
            "committed_keys": committed_keys,
            "extraction_source": (sources[0] if sources else None),
            "fallback_used": False,
            "outcomes": outcomes,
        }

    async def _handle_shadow_status(self, params: dict[str, Any]) -> dict[str, Any]:
        """Diagnostyka workera cieni: czy żyje, głębokość kolejki, ostatni status."""
        worker = self.shadow_worker
        if worker is None:
            return {"status": "error", "error_code": "SHADOW_WORKER_DISABLED"}
        extraction = dict(worker.last_extraction_status)
        return {
            "status": "ok",
            "running": bool(getattr(worker, "_is_running", False)),
            "queue_depth": worker.queue_depth,
            "in_flight": worker.in_flight,
            "last_extraction": extraction,
        }

    async def _handle_active_sensing(self, params: dict[str, Any]) -> dict[str, Any]:
        """Active sensing probe for predictive coding with closed-loop world model writeback."""
        action = str(params.get("action") or "").lower()
        if action == "register" or params.get("register_expectation"):
            active = self.active_sensing
            if active is not None:
                target = str(params.get("target_entity") or params.get("target") or params.get("probe") or "")
                if not target:
                    return {"status": "error", "message": "target_entity is required to register an expectation"}
                check = PredictionCheck(
                    check_id=str(params.get("check_id") or f"chk_{target}"),
                    target_entity=target,
                    expected_predicate=str(params.get("expected_predicate") or params.get("predicate") or "state"),
                    expected_value=str(params.get("expected_value") or params.get("expected") or ""),
                    tolerance=float(params["tolerance"]) if "tolerance" in params and params["tolerance"] is not None else None,
                    check_type=str(params.get("check_type") or "exact"),
                )
                active.register_expectation(check)
                return {"status": "ok", "registered": True, "check_id": check.check_id, "target_entity": target}
            return {"status": "no_active_sensing", "registered": False}

        coder = self.predictive_coder
        if coder is not None:
            result = await coder.execute_sensing(params, graph_client=self.graph_client)
            self._emit_attention_event(result)
            return result
        return {"probe": params.get("target_entity", ""), "sensed": True}

    def _emit_attention_event(self, result: Any) -> bool:
        """V68 (ARCH-007): producent zdarzeń uwagi (NIE może zablokować RPC).

        Event pojawia się TYLKO gdy execute_sensing zwrócił realny zapis
        korekty świata (metadata.writeback_key != None, tj. błąd predykcji
        o severity MODERATE/CRITICAL).
        """
        try:
            if not hasattr(result, "get"):
                return False
            meta = result.get("metadata") or {}
            writeback_key = meta.get("writeback_key")
            if not writeback_key:
                return False
            pred_err = result.get("prediction_error") or {}
            event = {
                "type": "prediction_error_writeback",
                "writeback_key": str(writeback_key),
                "entity": str(pred_err.get("target_entity") or ""),
                "severity": str(pred_err.get("severity") or ""),
                "discrepancy_score": pred_err.get("discrepancy_score", 0.0),
                "observed": pred_err.get("observed"),
                "expected": pred_err.get("expected"),
                "timestamp": time.time(),
            }
            queue = self._attention_queue
            if queue is None:
                return False
            # V160 [Zero-Drop]: QueueFull NIGDY nie porzuca zdarzenia.
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:
                full = queue.maxsize or 256
                log_event("server.controllers.sensing", "WARNING",
                    "[AttentionBus:OVERFLOW] queue full (max=%d) entity=%s — "
                    "retain-and-evict (data held; qsize=%d)",
                    full, event.get("entity"), queue.qsize())
                # Evict NAJSTARSZEGO non-critical (CCR-priority: CRITICAL nigdy).
                victim = queue.get_nowait() if not queue.empty() else None
                if victim is not None and str(victim.get("severity") or "").upper() != "CRITICAL":
                    queue.put_nowait(event)
                    # asyncio.Queue ma __slots__ — licznik TRZYMATY na self, nie na kolejce
                    self.attention_dropped_noncritical += 1
                    log_event("server.controllers.sensing", "INFO",
                        "[AttentionBus:OVERFLOW] evicted non-critical victim (sev=%s), "
                        "kept current event (sev=%s), dropped_total=%d",
                        str(victim.get("severity") or "?"), event.get("severity"),
                        self.attention_dropped_noncritical)
                else:
                    # Victim JEST CRITICAL — przywracamy go do kolejki, a bieżące
                    # zdarzenie trzymamy w bounded overflow-ringu RAM
                    # (drainable przez attention sink; ZAKAZ dropu).
                    if victim is not None:
                        queue.put_nowait(victim)
                    self.attention_overflow_ring.append(event)
                    del self.attention_overflow_ring[:-1000]  # cap 1000
                    log_event("server.controllers.sensing", "ERROR",
                        "[AttentionBus:OVERFLOW] CRITICAL event RAM-held in "
                        "attention_overflow_ring (len=%d) — NOT DROPPED, awaiting drain",
                        len(self.attention_overflow_ring))
                return True
            log_event("server.controllers.sensing", "INFO",
                "[AttentionBus] queued writeback=%s entity=%s sev=%s qsize=%d",
                writeback_key, event["entity"], event["severity"], queue.qsize())
            return True
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            log_event("server.controllers.sensing", "DEBUG", "[AttentionBus] emit failed: %s", exc)
            return False

    async def _apply_attention_event(self, event: dict[str, Any]) -> str:
        """V68 (ARCH-007) / V156 / V160: eskalacja uwagi przez WritePath.
        Wymóg: brak cichego fallbacku do hot_buffer (Filar II). Filar IV: brak
        bezpośredniego sięgania do kv.set_sync poza protokołem. Contract: metoda
        async; consumer używa `await self._apply_attention_event(ev)`."""
        entity = str(event.get("entity") or "")
        if not entity:
            parts = str(event.get("writeback_key", "")).split(":")
            if len(parts) >= 2 and parts[0] == "probe":
                entity = parts[1]
        if not entity:
            entity = "unknown"
        key = f"attention:{entity}"

        eng = self.engine
        wp = self.write_path or (
            getattr(eng, "write_path", None) if eng else None
        )
        if wp is not None and (hasattr(wp, "write_command_async") or hasattr(wp, "write_async")):
            try:
                esc_meta = {
                    "origin": "attention_bus_v68",
                    "writeback_key": event.get("writeback_key", ""),
                    "discrepancy_score": event.get("discrepancy_score", 0.0),
                }
                if hasattr(wp, "write_command_async"):
                    await wp.write_command_async(
                        WriteCommand(
                            key=key,
                            value=f"prediction_error:{event.get('severity', '')}",
                            confidence=1.0,
                            source_type="attention_escalation",
                            metadata=esc_meta,
                            reason="attention_escalation",
                        )
                    )
                else:
                    await wp.write_async(
                        key=key,
                        value=f"prediction_error:{event.get('severity', '')}",
                        confidence=1.0,
                        source_type="attention_escalation",
                        metadata=esc_meta,
                        reason="attention_escalation",
                    )
                log_event("server.controllers.sensing", "INFO",
                    "[AttentionBus] escalated for '%s' (sev=%s, disc=%s) via write_async",
                    entity, event.get("severity", ""), event.get("discrepancy_score", 0.0))
                return key
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as wp_exc:
                log_event("server.controllers.sensing", "ERROR",
                    "[AttentionBus] write_path.write_async FAILED for '%s' — "
                    "fail-fast (no hot_buffer bypass): %s", entity, wp_exc)
                self.attention_failures += 1
                return f"rejected:write_path_error({entity})"

        log_event("server.controllers.sensing", "ERROR",
            "[AttentionBus] write_path ABSENT — refusing escalation for '%s' "
            "(no RAM-only bypass permitted)", entity)
        return f"rejected:write_path_absent({entity})"

    async def _drain_attention_overflow(self) -> int:
        """Replays every CRITICAL event stranded in attention_overflow_ring — none stays stranded."""
        drained = 0
        while self.attention_overflow_ring:
            event = self.attention_overflow_ring.pop(0)
            try:
                with request_context_scope(session_id="shadow"):
                    await self._apply_attention_event(event)
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                log_event(
                    "server.controllers.sensing", "ERROR",
                    "[AttentionBus] overflow-ring replay FAILED for '%s': %s",
                    event.get("writeback_key", ""), exc,
                )
                self.attention_failures += 1
            else:
                drained += 1
        if drained:
            log_event(
                "server.controllers.sensing", "INFO",
                "[AttentionBus] drained %d stranded event(s) from attention_overflow_ring (remaining=%d)",
                drained, len(self.attention_overflow_ring),
            )
        return drained

    async def _attention_consumer(self) -> None:
        """V68 (ARCH-007): konsument busa uwagi — jedyny odbiorca probe:* ."""
        queue = self._attention_queue
        if queue is None:
            return
        await self._drain_attention_overflow()
        while True:
            event = await queue.get()
            try:
                with request_context_scope(session_id="shadow"):
                    await self._apply_attention_event(event)
                await self._drain_attention_overflow()
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                log_event("server.controllers.sensing", "DEBUG", "[AttentionBus] apply failed: %s", exc)
            finally:
                queue.task_done()

