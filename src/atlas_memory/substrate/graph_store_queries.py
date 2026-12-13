"""Ring 2 (substrate) graph_storequeries: LadybugGraphQueries — path/pagerank/topology read path on the LadybugDB store."""
from __future__ import annotations

import re
import sqlite3
from typing import Any

from rapidfuzz import distance as _rf_distance
from rapidfuzz import process as _rf_process

from atlas_memory.spec.protocols import emit_log_event as log_event
from atlas_memory.spec.protocols import get_telemetry_sink
from atlas_memory.substrate.graph_store_core import _as_float


def _pagerank(graph: Any, alpha: float = 0.85, personalization: dict[Any, float] | None = None,
              max_iter: int = 100, tol: float = 1.0e-6) -> dict[Any, float]:
    """Zamiennik nx.pagerank: power iteration na następcach (deterministyczna kolejność)."""
    nodes = list(graph.nodes)
    n = len(nodes)
    if n == 0:
        return {}
    p: dict[Any, float]
    if personalization:
        p = {u: max(0.0, float(personalization.get(u, 0.0))) for u in nodes}
        p_sum = sum(p.values())
        if p_sum <= 0.0:
            p = {u: 1.0 / n for u in nodes}
        else:
            p = {u: v / p_sum for u, v in p.items()}
    else:
        p = {u: 1.0 / n for u in nodes}
    succ_map = {u: list(dict.fromkeys(graph.successors(u))) for u in nodes}
    x = dict(p)
    for _ in range(max_iter):
        dangling = sum(x[u] for u in nodes if not succ_map[u])
        x_new: dict[Any, float] = {}
        for u in nodes:
            incoming = 0
            preds = dict.fromkeys(graph.predecessors(u))
            for pv in preds:
                nbrs = succ_map[pv]
                if nbrs:
                    incoming += x[pv] / len(nbrs)
            x_new[u] = (1.0 - alpha) * p[u] + alpha * (incoming + dangling * p[u])
        err = sum(abs(x_new[u] - x[u]) for u in nodes)
        x = x_new
        if err <= n * tol:
            break
    return x

class LadybugGraphQueries:
    """Cypher multi-hop queries, Personalized PageRank, and subgraph extraction."""

    def __init__(self, store: Any = None) -> None:
        self._store = store
        self._ladybug_txn_depth: int = 0

    @property
    def conn(self) -> Any:
        return self._store.conn

    @property
    def nx_graph(self) -> Any:
        return self._store.nx_graph

    @property
    def _lock(self) -> Any:
        return self._store._lock

    @property
    def _graph_lock(self) -> Any:
        return self._store._graph_lock

    @staticmethod
    def _drain(result: Any) -> list[list[Any]]:
        """Wyczerpuje kursor LadybugDB do końca."""
        rows: list[list[Any]] = []
        if result is None:
            return rows
        if hasattr(result, "has_next"):
            while result.has_next():
                rows.append(list(result.get_next()))
        elif hasattr(result, "fetchall"):
            rows = [list(r) for r in result.fetchall()]
        return rows

    async def get_subgraph_relations(  # Boundary I/O: LadybugDB/RAM graph query result
        self,
        active_entities: list[str],
        max_depth: int = 2,
    ) -> dict[str, Any]:
        async with self._lock:
            with self._graph_lock:
                subgraph_nodes: set[str] = set()
                matched_roots: set[str] = set()

                for entity in active_entities:
                    if not entity:
                        continue
                    # 1. Exact match
                    if entity in self.nx_graph:
                        matched_roots.add(entity)

                    # 2. Case-insensitive & token/substring matching
                    ent_clean = str(entity).strip().lower().replace("_", " ")
                    ent_tokens = set(w for w in ent_clean.split() if len(w) >= 2)

                    for node in self.nx_graph.nodes:
                        node_str = str(node).strip().lower()
                        if node_str == ent_clean or (len(ent_clean) >= 5 and ent_clean in node_str):
                            matched_roots.add(node)
                        elif ent_tokens:
                            node_tokens = set(w for w in re.findall(r'\w+', node_str) if len(w) >= 3)
                            common = ent_tokens & node_tokens
                            if len(common) >= 2 or (len(ent_tokens) == 1 and common):
                                matched_roots.add(node)

                for root in matched_roots:
                    subgraph_nodes.add(root)
                    curr_layer = {root}
                    for _ in range(max(1, max_depth)):
                        next_layer = set()
                        for node in curr_layer:
                            succ = set(self.nx_graph.successors(node))
                            pred = set(self.nx_graph.predecessors(node))
                            next_layer.update(succ | pred)
                        next_layer -= subgraph_nodes
                        if not next_layer:
                            break
                        subgraph_nodes.update(next_layer)
                        curr_layer = next_layer

                sub_g = self.nx_graph.subgraph(subgraph_nodes)
                edges_list = []
                for u, v, data in sub_g.edges(data=True):
                    edges_list.append({
                        "subject": u,
                        "predicate": data.get("predicate", "related_to"),
                        "object": v,
                        "confidence": data.get("confidence", 1.0),
                        "timestamp": data.get("timestamp", 0.0),
                        "session_id": data.get("session_id"),
                    })
                return {
                    "active_roots": list(matched_roots) if matched_roots else active_entities,
                    "matched_nodes_count": len(subgraph_nodes), "nodes": list(subgraph_nodes),
                    "relations": edges_list,
                }


    async def get_node_relations(self, subject: str, predicate: str | None = None) -> list[dict[str, str | float | None]]:
        with self._graph_lock:
            if not self.nx_graph.has_node(subject):
                return []
            results = []
            for _, v, data in self.nx_graph.out_edges(subject, data=True):
                if predicate is None or data.get("predicate") == predicate:
                    results.append({
                        "subject": subject, "predicate": data.get("predicate"),
                        "object": v,
                        "confidence": data.get("confidence", 1.0),
                        "timestamp": data.get("timestamp", 0.0),
                        "session_id": data.get("session_id"),
                    })
            return results


    @staticmethod
    def _fuzzy_needle(name: str) -> str:
        """Normalizacja pod fuzzy-match — TA SAM reguła co w gałęzi RAM (``what_if``)."""
        return str(name).strip().lower().replace("_", " ")

    @staticmethod
    def _fuzzy_needle_regex_body(needle: str) -> str:
        """
"""
        meta = set(".^$*+?()[]{}|\\")
        parts: list[str] = []
        for ch in str(needle):
            if ch in " _":
                parts.append("[_ ]")
            elif ch in meta:
                parts.append("\\" + ch)
            else:
                parts.append(ch)
        return "".join(parts)

    def count_entities(self, name: str) -> int:
        """
"""
        with self._graph_lock:
            if self.conn is None:
                return 0
            try:
                res = self.conn.execute(
                    "MATCH (e:Entity) WHERE e.name = $name RETURN count(e)", {"name": str(name)}
                )
                rows = self._drain(res)
                exact = int(rows[0][0]) if rows else 0
                if exact:
                    return exact

                needle = self._fuzzy_needle(name)
                if len(needle) < 3:
                    return 0
                body = self._fuzzy_needle_regex_body(needle)
                # Próg 5 znaków jest częścią kontraktu (RAM robi tak samo): krótki
                # stock liczy się WYŁĄCZNIE jako równość, nie jako podciąg.
                rx = ("(?i)" + body) if len(needle) >= 5 else ("(?i)^" + body + "$")
                rows = self._drain(self.conn.execute(
                    "MATCH (e:Entity) WHERE e.name =~ $rx RETURN count(e)", {"rx": rx}
                ))
                return int(rows[0][0]) if rows else 0
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                get_telemetry_sink().record_swallow("l2_semantic.ladybug.graph_queries.count_entities", name, exc)
                log_event('l2_semantic.ladybug', 'ERROR', '[REPORTED SWALLOW] Ladybug count_entities error (%s): %s', name, exc)
                return 0

    def entity_exists(self, name: str) -> bool:
        """W2 (V72.2): encja istnieje NA DYSKU (LadybugDB). RAM to osobna gałąź bramki."""
        return self.count_entities(name) > 0

    def resolve_entity_names_on_disk(self, name: str, limit: int = 10) -> list[str]:
        """Nazwy węzłów z LadybugDB pasujące do ``name`` (dokładnie, inaczej fuzzy) — do odczytu ścieżek."""
        with self._graph_lock:
            if self.conn is None:
                return []
            try:
                rows = self._drain(self.conn.execute(
                    "MATCH (e:Entity) WHERE e.name = $name RETURN e.name LIMIT 1", {"name": str(name)}
                ))
                if rows:
                    return [str(r[0]) for r in rows]
                needle = self._fuzzy_needle(name)
                if len(needle) < 3:
                    return []
                body = self._fuzzy_needle_regex_body(needle)
                rx = ("(?i)" + body) if len(needle) >= 5 else ("(?i)^" + body + "$")
                # LIMIT wstawiany jako int() — parametr w LIMIT nie jest wspierany
                # w każdym wariancie Cyphera LadybugDB; int() czyni wstrzyknięcie niemożliwym.
                lim = max(1, int(limit))
                rows = self._drain(self.conn.execute(
                    "MATCH (e:Entity) WHERE e.name =~ $rx RETURN e.name LIMIT " + str(lim),
                    {"rx": rx},
                ))
                if rows:
                    return [str(r[0]) for r in rows]
                # V220 W2: zero trafień regexa = literówka/fleksja poza podciąg.
                # rapidfuzz Levenshtein ≤1 (process.cdist, score_cutoff=1) po próbkowanym
                # słowniku na dysku — zamiast ręcznej pętli `needle in nazwa` w Pythonie.
                return self._rapidfuzz_entity_names_locked(needle, lim)
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                get_telemetry_sink().record_swallow("l2_semantic.ladybug.graph_queries.resolve_entity_names", name, exc)
                log_event('l2_semantic.ladybug', 'ERROR', '[REPORTED SWALLOW] Ladybug resolve_entity_names error (%s): %s', name, exc)
                return []

    def _rapidfuzz_entity_names_locked(self, needle: str, limit: int) -> list[str]:
        """V220 W2: fallback fuzzy rozwiązywania nazw przez rapidfuzz (LEVENSHTEIN ≤1).

        Wywoływana wyłącznie POD ``self._graph_lock`` (ktoś musiał trzymać blokadę),
        sama NIE synchronizuje ponownie (lock nie-reentrancyjny)."""
        if self.conn is None:
            return []
        try:
            rows = self._drain(self.conn.execute(
                "MATCH (e:Entity) RETURN e.name LIMIT 5000",
            ))
            names = [str(r[0]) for r in rows if r and r[0] is not None]
            if not names:
                return []
            corpus = [self._fuzzy_needle(n) for n in names]
            matrix = _rf_process.cdist(
                [needle],
                corpus,
                scorer=_rf_distance.Levenshtein.distance,
                score_cutoff=1,
                workers=1,
            )
            hits = [names[int(j)] for j in range(len(corpus)) if matrix[0][j] <= 1]
            return hits[: max(1, int(limit))]
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            log_event("l2_semantic.ladybug", "DEBUG", "fuzzy_match_entities skipped: %s", exc)
            return []

    def get_relations_on_disk(self, name: str, limit: int = 50) -> list[dict[str, str | float | None]]:
        """
"""
        cap = max(1, min(int(limit), 500))
        if self.conn is None:
            return []
        names = self.resolve_entity_names_on_disk(name)
        if not names:
            return []
        out: list[dict[str, Any]] = []
        with self._graph_lock:
            for resolved in names:
                try:
                    rows = self._drain(self.conn.execute(
                        f"""
                        MATCH (a:Entity)-[r:RELATION]->(b:Entity)
                        WHERE a.name = $name OR b.name = $name
                        RETURN a.name, r.predicate, b.name, r.confidence, r.timestamp, r.session_id
                        LIMIT {cap}
                        """,
                        {"name": resolved},
                    ))
                except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                    get_telemetry_sink().record_swallow("l2_semantic.ladybug.graph_queries.get_relations_on_disk", resolved, exc)
                    log_event('l2_semantic.ladybug', 'ERROR', '[REPORTED SWALLOW] Ladybug get_relations_on_disk error (%s): %s', resolved, exc)
                    continue
                for subj, pred, obj, conf, ts, sess in rows:
                    out.append({
                        "subject": str(subj), "predicate": str(pred) if pred is not None else "related_to",
                        "object": str(obj),
                        "confidence": _as_float(conf, 1.0),
                        "timestamp": _as_float(ts, 0.0),
                        "session_id": str(sess) if sess is not None else None,
                    })
                    if len(out) >= cap:
                        return out
        return out

    def personalized_pagerank(
        self,
        personalization: dict[str, float] | None = None,
        alpha: float = 0.85,
    ) -> dict[str, float]:
        """Compute Personalized PageRank over the in-memory causal graph."""
        with self._graph_lock:
            if self.nx_graph.number_of_nodes() == 0:
                return {}
            return _pagerank(self.nx_graph, alpha=alpha, personalization=personalization)

    def query_graph(self, query: str, params: dict[str, Any] | None = None) -> list[Any]:  # Boundary I/O: Cypher parameter binding
        """Executes a Cypher query on LadybugDB with native parameter binding."""
        if not self.conn or not query:
            return []
        clean_params = (
            {str(k).lstrip("$"): v for k, v in params.items()}
            if params
            else None
        )
        with self._graph_lock:
            if clean_params:
                q_res = self.conn.execute(query, parameters=clean_params)
            else:
                q_res = self.conn.execute(query)
            rows = []
            while q_res.has_next():
                rows.append(q_res.get_next())
            return rows


