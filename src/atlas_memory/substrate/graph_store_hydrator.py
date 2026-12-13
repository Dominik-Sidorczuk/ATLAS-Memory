"""Ring 2 (substrate) graph_storehydrator: LadybugRamHydrator — boot-time disk->RAM multigraph hydration."""
from __future__ import annotations

import re
import sqlite3
import time
from typing import Any

from atlas_memory.spec.protocols import emit_log_event as log_event
from atlas_memory.spec.protocols import get_telemetry_sink
from atlas_memory.spec.text import (
    ALLOWED_TABLE_NAMES,
    is_valid_graph_entity,
    prime_pos_batch,
    validate_sql_identifier,
)
from atlas_memory.substrate.graph_store_core import GRAPH_ENGINE_BACKEND, _as_float, drain_cursor


class LadybugRamHydrator:
    """In-memory NetworkX hydration and telemetry stats from LadybugDB disk storage."""

    def __init__(self, store: Any = None) -> None:
        self._store = store
        self._ladybug_stats_cache: dict[str, Any] | None = None
        self._ladybug_stats_cache_rev: int | None = None
        self._ladybug_txn_depth: int = 0
        # Set by hydrate_from_disk_sync(); declared here so consumers (orphan GC)
        # can read the fuse on a store that has never hydrated yet.
        self._hydration_partial: bool = False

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

    @property
    def db_path(self) -> Any:
        return self._store.db_path

    @property
    def buffer_pool_size(self) -> Any:
        return self._store.buffer_pool_size

    def _hydrate_nodes_phase(self, invalid_disk_entities: set[str], t_boot: float) -> tuple[int, int, bool]:
        loaded_nodes = 0
        disk_nodes = 0
        partial = False
        node_rows = []
        try:
            _t0_nodes = time.perf_counter()
            node_rows = self._hydrate_arrow("MATCH (e:Entity) RETURN e.name, e.entity_type ORDER BY e.name")
            _cand = {str(_row[0]).lower().strip("._-:;,()[]{}\"' ") for _row in node_rows if _row and _row[0]}
            _cand_morpho = {w for w in _cand if "_" not in w and "-" not in w and " " not in w and not any(ch.isdigit() for ch in w)}
            prime_pos_batch(_cand_morpho)
            for row in node_rows:
                name = row[0] if row else None
                if not name or str(name) == "":
                    continue
                name_s = str(name)
                if not is_valid_graph_entity(name_s) or name_s.startswith("ver:") or len(name_s) > 64:
                    invalid_disk_entities.add(name_s)
                    continue
                disk_nodes += 1
                if name_s in self.nx_graph:
                    continue
                etype = row[1] if len(row) > 1 and row[1] is not None else "entity"
                self.nx_graph.add_node(name_s, type=str(etype))
                loaded_nodes += 1
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            partial = True
            log_event("l2_semantic.ladybug", "WARNING", "hydrate_from_disk: skan WĘZŁÓW zawiódł (%s)", exc)
        return loaded_nodes, disk_nodes, partial

    def _hydrate_relations_phase(self, invalid_disk_entities: set[str]) -> tuple[int, int, int, int, bool]:
        loaded_nodes = 0
        loaded_edges = 0
        disk_edges = 0
        disk_pairs = 0
        partial = False
        try:
            rel_rows = self._hydrate_arrow(
                "MATCH (a:Entity)-[r:RELATION]->(b:Entity) "
                "RETURN a.name, b.name, r.predicate, r.confidence, r.timestamp, r.session_id "
                "ORDER BY a.name, b.name, r.predicate"
            )
            _cand2: set[str] = set()
            for _row in rel_rows:
                if _row:
                    for _f in (_row[0], _row[1] if len(_row) > 1 else None):
                        if _f:
                            _cand2.add(str(_f).lower().strip("._-:;,()[]{}\"' "))
            _cand2_morpho = {w for w in _cand2 if "_" not in w and "-" not in w and " " not in w and not any(ch.isdigit() for ch in w)}
            prime_pos_batch(_cand2_morpho)

            valid_rel_rows = []
            known_nodes = self.nx_graph._node_data
            pair_set = set()
            for r in rel_rows:
                if r[0] is None or r[1] is None:
                    continue
                s_n, o_n = str(r[0]), str(r[1])
                if s_n not in known_nodes and (not is_valid_graph_entity(s_n) or s_n.startswith("ver:") or len(s_n) > 64):
                    invalid_disk_entities.add(s_n)
                    continue
                if o_n not in known_nodes and (not is_valid_graph_entity(o_n) or o_n.startswith("ver:") or len(o_n) > 64):
                    invalid_disk_entities.add(o_n)
                    continue
                valid_rel_rows.append(r)
                pair_set.add((s_n, o_n))
            disk_pairs = len(pair_set)

            for r in valid_rel_rows:
                subj, obj, pred, conf, ts, sess = r[0], r[1], r[2], r[3], r[4], r[5]
                subj, obj = str(subj), str(obj)
                disk_edges += 1
                predicate = str(pred) if pred not in (None, "") else "related_to"
                confidence = _as_float(conf, 1.0)
                stamp = _as_float(ts, 0.0)

                if subj not in self.nx_graph:
                    self.nx_graph.add_node(subj, type="entity")
                    loaded_nodes += 1
                if obj not in self.nx_graph:
                    self.nx_graph.add_node(obj, type="entity_or_value")
                    loaded_nodes += 1

                prev = self.nx_graph.get_edge_data(subj, obj, key=predicate)
                if prev is None:
                    self.nx_graph.add_edge(
                        subj, obj, key=predicate, predicate=predicate,
                        confidence=confidence, timestamp=stamp,
                        session_id=str(sess) if sess is not None else None,
                    )
                    loaded_edges += 1
                else:
                    prev_conf = _as_float(prev.get("confidence"), 0.0)
                    prev_ts = _as_float(prev.get("timestamp"), 0.0)
                    self.nx_graph.add_edge(
                        subj, obj, key=predicate, predicate=predicate,
                        confidence=max(prev_conf, confidence),
                        timestamp=max(prev_ts, stamp),
                        session_id=prev.get("session_id") or (str(sess) if sess is not None else None),
                    )
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            partial = True
            log_event("l2_semantic.ladybug", "WARNING", "hydrate_from_disk: skan KRAWĘDZI zawiódł (%s)", exc)
        return loaded_nodes, loaded_edges, disk_edges, disk_pairs, partial

    def _hydrate_passages_phase(self) -> int:
        loaded_nodes = 0
        try:
            passage_rows = self._hydrate_arrow(
                "MATCH (p:Passage) RETURN p.passage_id, p.source_key, p.text, p.session_id ORDER BY p.passage_id"
            )
            for pid, skey, txt, psess in (tuple(r) for r in passage_rows if len(r) >= 4):
                if not pid or str(pid) == "":
                    continue
                pid_s = str(pid)
                was_in_graph = pid_s in self.nx_graph
                self.nx_graph.add_node(
                    pid_s, type="passage", source_key=str(skey or pid_s),
                    text=str(txt or ""), session_id=str(psess) if psess is not None else None,
                )
                if not was_in_graph:
                    loaded_nodes += 1
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            log_event("l2_semantic.ladybug", "ERROR", "[SWALLOW] hydrate_from_disk: Passage scan skipped (%s)", exc)
        return loaded_nodes

    def _hydrate_contains_phase(self, invalid_disk_entities: set[str]) -> int:
        loaded_edges = 0
        try:
            contains_rows = self._hydrate_arrow(
                "MATCH (p:Passage)-[c:CONTAINS]->(e:Entity) RETURN p.passage_id, e.name, c.weight, c.session_id ORDER BY p.passage_id, e.name"
            )
            for pid, ename, weight, csess in (tuple(r) for r in contains_rows if len(r) >= 4):
                if pid is None or ename is None:
                    continue
                pid_s, ename_s = str(pid), str(ename)
                if not is_valid_graph_entity(ename_s) or ename_s.startswith("ver:") or len(ename_s) > 64:
                    invalid_disk_entities.add(ename_s)
                    continue
                w_val = _as_float(weight, 1.0)
                if pid_s not in self.nx_graph:
                    self.nx_graph.add_node(pid_s, type="passage", source_key=pid_s, text="")
                if ename_s not in self.nx_graph:
                    self.nx_graph.add_node(ename_s, type="entity")
                self.nx_graph.add_edge(
                    pid_s, ename_s, key="CONTAINS", predicate="CONTAINS",
                    confidence=w_val, weight=w_val, timestamp=0.0,
                    session_id=str(csess) if csess is not None else None,
                )
                loaded_edges += 1
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            log_event("l2_semantic.ladybug", "ERROR", "[SWALLOW] hydrate_from_disk: CONTAINS scan skipped (%s)", exc)
        return loaded_edges

    def _hydrate_synonyms_phase(self) -> int:
        loaded_edges = 0
        try:
            syn_rows = self._hydrate_arrow(
                "MATCH (a:Entity)-[s:SYNONYM]->(b:Entity) RETURN a.name, b.name, s.sim ORDER BY a.name, b.name"
            )
            for ea, eb, sim_v in (tuple(r) for r in syn_rows if len(r) >= 3):
                if ea is None or eb is None:
                    continue
                ea_s, eb_s = str(ea), str(eb)
                if not is_valid_graph_entity(ea_s) or not is_valid_graph_entity(eb_s):
                    continue
                s_val = _as_float(sim_v, 0.85)
                if ea_s not in self.nx_graph:
                    self.nx_graph.add_node(ea_s, type="entity")
                if eb_s not in self.nx_graph:
                    self.nx_graph.add_node(eb_s, type="entity")
                self.nx_graph.add_edge(
                    ea_s, eb_s, key="SYNONYM", predicate="SYNONYM",
                    confidence=s_val, sim=s_val, timestamp=0.0,
                )
                loaded_edges += 1
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            log_event("l2_semantic.ladybug", "DEBUG", "hydrate_from_disk: SYNONYM scan skipped (%s)", exc)
        return loaded_edges

    def _purge_invalid_entities_phase(self, invalid_disk_entities: set[str]) -> None:
        if not invalid_disk_entities or self.conn is None:
            return
        purged_cnt = 0
        for bad_ent in list(invalid_disk_entities):
            try:
                self.conn.execute("MATCH (e:Entity {name: $name}) DETACH DELETE e", {"name": bad_ent})
                purged_cnt += 1
                if bad_ent in self.nx_graph:
                    self.nx_graph.remove_node(bad_ent)
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                get_telemetry_sink().record_swallow("l2_semantic.ladybug.ram_multigraph.purge_invalid_entity", str(bad_ent), exc)
        if purged_cnt > 0:
            log_event("l2_semantic.ladybug", "INFO", "[GRAPH:PURGE] Purged %d invalid Entity nodes from disk", purged_cnt)
            try:
                self.conn.execute("CHECKPOINT")
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                get_telemetry_sink().record_swallow("l2_semantic.ladybug.ram_multigraph.checkpoint_post_purge", str(purged_cnt), exc)

    def hydrate_from_disk_sync(self, reconcile: bool = True) -> dict[str, int]:
        """W1 (V72.2/V231): wczytuje CAŁY graf z pliku LadybugDB/Ladybug do self.nx_graph."""
        with self._graph_lock:
            t_boot = time.perf_counter()
            if self.conn is None:
                log_event("l2_semantic.ladybug", "DEBUG", "hydrate_from_disk: Silnik niedostępny — RAM bez zmian")
                return {
                    "loaded_nodes": 0, "loaded_entities": 0, "loaded_passages": 0,
                    "loaded_edges": 0,
                    "ladybug_nodes": 0, "ladybug_passages": 0, "ladybug_edges": 0, "ladybug_pairs": 0,
                    "partial": False,
                }

            if reconcile and self._store is not None and hasattr(self._store, "reconcile_graph_drift_sync"):
                try:
                    self._store.reconcile_graph_drift_sync()
                except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as rec_err:
                    log_event("l2_semantic.ladybug", "DEBUG", "reconcile on boot note: %s", rec_err)

            invalid_disk_entities: set[str] = set()
            loaded_nodes, disk_nodes, part1 = self._hydrate_nodes_phase(invalid_disk_entities, t_boot)
            ln_add, loaded_edges, disk_edges, disk_pairs, part2 = self._hydrate_relations_phase(invalid_disk_entities)
            loaded_nodes += ln_add

            loaded_nodes += self._hydrate_passages_phase()
            loaded_edges += self._hydrate_contains_phase(invalid_disk_entities)
            loaded_edges += self._hydrate_synonyms_phase()

            self._purge_invalid_entities_phase(invalid_disk_entities)

            loaded_passages = sum(1 for _, d in self.nx_graph.nodes(data=True) if d and d.get("type") == "passage")
            loaded_entities = len(self.nx_graph.nodes) - loaded_passages
            loaded_nodes = loaded_entities + loaded_passages
            disk_passages = loaded_passages
            disk_contains = sum(1 for _, _, d in self.nx_graph.edges(data=True) if d and d.get("predicate") == "CONTAINS")
            disk_synonyms = sum(1 for _, _, d in self.nx_graph.edges(data=True) if d and d.get("predicate") == "SYNONYM")
            if hasattr(self.nx_graph, "clear_pending_edge_deltas"):
                self.nx_graph.clear_pending_edge_deltas()

            partial = part1 or part2
            self._hydration_partial = bool(partial)
            return {
                "loaded_nodes": loaded_nodes,
                "loaded_entities": loaded_entities,
                "loaded_passages": loaded_passages,
                "loaded_edges": loaded_edges,
                "ladybug_nodes": disk_nodes,
                "ladybug_passages": disk_passages,
                "ladybug_edges": disk_edges,
                "ladybug_contains": disk_contains,
                "ladybug_synonyms": disk_synonyms,
                "ladybug_pairs": disk_pairs,
                "partial": partial,
            }

    def _hydrate_arrow(self, base_stmt: str) -> list:
        """V226: Zero-Copy PyArrow Scan do silnika grafowego ('DuckDB dla G"""
        if self.conn is None:
            return []
        try:
            res = self.conn.execute(base_stmt)
            if hasattr(res, "get_as_arrow"):
                tbl = res.get_as_arrow()
                if tbl is not None and tbl.num_rows > 0:
                    cols = [col.to_numpy(zero_copy_only=False).tolist() for col in tbl.columns]  # Boundary serialize: Arrow hydrator rows
                    return [list(r) for r in zip(*cols, strict=False)]
                return []
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            log_event("l2_semantic.ladybug", "DEBUG", "hydrate_from_disk: Arrow scan fallback to paged (%s)", exc)
        return self._hydrate_paged(base_stmt)

    def _hydrate_paged(self, base_stmt: str, page: int = 512) -> list:
        """Paginated Kùzu fallback scan with deterministic ORDER BY before SKIP/LIMIT."""
        if self.conn is None:
            return []
        stmt = base_stmt.strip()
        if "ORDER BY" not in stmt.upper():
            ret_idx = stmt.upper().rfind("RETURN ")
            first_expr = stmt[ret_idx + 7 :].split(",")[0].strip() if ret_idx >= 0 else ""
            if first_expr:
                as_match = re.search(r"\s+AS\s+([A-Za-z_][A-Za-z0-9_]*)\s*$", first_expr, re.IGNORECASE)
                if as_match:
                    order_expr = as_match.group(1)
                elif first_expr.upper().startswith("DISTINCT "):
                    order_expr = first_expr[9:].strip()
                else:
                    order_expr = first_expr
                if order_expr:
                    stmt = f"{stmt} ORDER BY {order_expr}"
        rows: list = []
        offset = 0
        limit = max(64, int(page))
        while True:
            try:
                got = drain_cursor(self.conn.execute(f"{stmt} SKIP {offset} LIMIT {limit}"))
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError):
                if limit <= 64:
                    raise
                limit = max(64, limit // 2)
                log_event("l2_semantic.ladybug", "WARNING", "hydrate_from_disk: strona skanu zawiodła — zmniejszam limit do %d", limit)
                continue
            rows.extend(got)
            if len(got) < limit:
                break
            offset += len(got)
        return rows

    async def hydrate_from_disk(self) -> dict:
        """W1 (V72.2): asynchroniczny wrapper hydracji (kolejność blokad: _lock -> _graph_lock)."""
        async with self._lock:
            return self.hydrate_from_disk_sync()

    def get_stats_sync(self) -> dict[str, int | bool | str | None]:
        """Returns node and edge counts adhering strictly to _graph_lock."""
        stats: dict[str, Any] = {
            "ram_nodes": None,
            "ram_edges": None,
            "ladybug_nodes": None,
            "ladybug_edges": None,
            "ladybug_available": False,
            "graph_engine_backend": GRAPH_ENGINE_BACKEND,
            "in_memory_topology_engine": "rustworkx",
        }
        if self.nx_graph is not None:
            try:
                stats["ram_nodes"] = int(self.nx_graph.number_of_nodes())
                stats["ram_edges"] = int(self.nx_graph.number_of_edges())
                if hasattr(self.nx_graph, "compute_semantic_density"):
                    stats["semantic_density"] = float(self.nx_graph.compute_semantic_density())
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                log_event("l2_semantic.ladybug", "DEBUG", "graph stats (RAM) error: %s", exc)

        if self.conn is None:
            return stats

        with self._graph_lock:
            cached = self._ladybug_stats_cache
            cached_rev = self._ladybug_stats_cache_rev
            current_rev = self.nx_graph._revision if self.nx_graph is not None else -1
            if cached is not None and cached_rev == current_rev and current_rev != -1:
                stats.update(cached)
                return stats

            try:
                try:
                    res_nodes = self.conn.execute(
                        "MATCH (e:Entity) RETURN e.name AS id UNION MATCH (p:Passage) RETURN p.passage_id AS id"
                    )
                    arrow_nodes = res_nodes.get_as_arrow()
                    total_nodes = arrow_nodes.num_rows
                except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError):
                    total_nodes = 0
                    for n_tbl in ("Entity", "Passage"):
                        try:
                            clean_n_tbl = validate_sql_identifier(n_tbl, ALLOWED_TABLE_NAMES)
                            n_res = self.conn.execute(f"MATCH (n:{clean_n_tbl}) RETURN count(n)")
                            if n_res.has_next():
                                total_nodes += int(n_res.get_next()[0])
                        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as _node_cnt_err:
                            log_event("l2_semantic.ladybug", "DEBUG", "Node count query ignored: %s", _node_cnt_err)
                stats["ladybug_nodes"] = total_nodes

                total_edges = 0
                for r_tbl in ("RELATION", "CONTAINS", "SYNONYM"):
                    try:
                        clean_r_tbl = validate_sql_identifier(r_tbl, ALLOWED_TABLE_NAMES)
                        r_res = self.conn.execute(f"MATCH ()-[r:{clean_r_tbl}]->() RETURN count(r)")
                        if r_res.has_next():
                            total_edges += int(r_res.get_next()[0])
                    except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as _edge_cnt_err:
                        log_event("l2_semantic.ladybug", "DEBUG", "Edge count query ignored: %s", _edge_cnt_err)
                stats["ladybug_edges"] = total_edges
                stats["ladybug_available"] = True
                stats["ladybug_nodes"] = total_nodes
                stats["ladybug_edges"] = total_edges
                stats["ladybug_available"] = True
                ram_n = stats.get("ram_nodes") or 0
                ram_e = stats.get("ram_edges") or 0
                stats["graph_drift"] = max(0, abs(total_nodes - ram_n)) + max(0, abs(total_edges - ram_e))
                self._ladybug_stats_cache = {
                    "ladybug_nodes": total_nodes,
                    "ladybug_edges": total_edges,
                    "ladybug_available": True,
                    "graph_drift": stats["graph_drift"],
                }
                self._ladybug_stats_cache_rev = current_rev
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                log_event("l2_semantic.ladybug", "DEBUG", "graph stats (LadybugDB COUNT) error: %s", exc)
                stats["ladybug_nodes"] = None
                stats["ladybug_edges"] = None
                stats["ladybug_available"] = False
                stats["ladybug_nodes"] = None
                stats["ladybug_edges"] = None
                stats["ladybug_available"] = False
        return stats

    async def get_stats(self) -> dict[str, int | bool | str | None]:
        """Asynchronously returns graph statistics preserving lock hierarchy (_lock -> _graph_lock)."""
        async with self._lock:
            return self.get_stats_sync()

    @property
    def node_count(self) -> int:
        st = self.get_stats_sync()
        return int(st.get("ladybug_nodes") or 0)

    @property
    def edge_count(self) -> int:
        st = self.get_stats_sync()
        return int(st.get("ladybug_edges") or 0)

