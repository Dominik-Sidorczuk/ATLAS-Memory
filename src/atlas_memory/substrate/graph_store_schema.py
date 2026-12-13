"""Ring 2 (substrate) graph_storeschema: LadybugSchemaDriver — dual-write schema path and transactional guard."""
from __future__ import annotations

import time
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any

import pyarrow as pa

from atlas_memory.spec.bus import SUPERSEDED_FLAG_FIELD, CausalEdge
from atlas_memory.spec.models import MISSING_CONFIDENCE_DEFAULT, metrics, resolve_confidence
from atlas_memory.spec.protocols import emit_log_event as log_event
from atlas_memory.spec.protocols import get_telemetry_sink
from atlas_memory.spec.text import (
    build_synonym_edges,
    extract_openie_phrases_and_triples,
    is_valid_graph_entity,
)
from atlas_memory.substrate.arrow_causal import causal_edges_from_arrow
from atlas_memory.substrate.graph_store_core import LadybugWriteError, _enforce_direct_graph_write_trap

_CANONICAL_PREDICATES: frozenset[str] = frozenset({
    "causes",
    "inhibits",
    "leads_to",
    "requires",
    "enables",
    "prevents",
    "triggers",
    "depends_on",
    "part_of",
    "related_to",
})


def normalize_graph_predicate(raw: Any) -> str:
    """Strips literal/real control characters, collapses whitespace, and lowercases canonical predicates."""
    s = str(raw or "")
    for ctrl in ("\\r", "\\n", "\\t", "\r", "\n", "\t"):
        s = s.replace(ctrl, " ")
    s = " ".join(s.split()).strip()
    if not s:
        return ""
    low = s.lower()
    if low in _CANONICAL_PREDICATES:
        return low
    return s


class LadybugSchemaDriver:
    """LadybugDB DDL schema initialization, Dual-Node passage/synonym indexing, and orphan GC."""

    def __init__(self, store: Any = None) -> None:
        self._store = store
        self._ladybug_txn_depth: int = 0
        # Native transaction state, owned EXCLUSIVELY by begin/commit/rollback below.
        # The depth counter alone cannot prove that the native transaction is still open
        # (a statement error or an out-of-band COMMIT closes it while depth stays > 0);
        # this flag is the pre-COMMIT desync guard source of truth.
        self._ladybug_txn_native_open: bool = False
        self._projection_rejected_count: int = 0

    @property
    def projection_rejected_count(self) -> int:
        # Kontrakt: store zawsze inicjalizuje licznik w __init__ (`self.projection_rejected_count = 0`).
        if self._store is not None:
            return int(self._store.projection_rejected_count)
        return int(self._projection_rejected_count)

    @projection_rejected_count.setter
    def projection_rejected_count(self, value: int) -> None:
        val = int(value)
        self._projection_rejected_count = val
        if self._store is not None:
            self._store.projection_rejected_count = val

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
    def _graph_revision(self) -> int:
        nx = self.nx_graph
        return int(nx.revision) if nx is not None else 0

    @property
    def revision(self) -> int:
        nx = self.nx_graph
        return int(nx.revision) if nx is not None else 0

    def bump_revision(self) -> int:
        nx = self.nx_graph
        if nx is not None and hasattr(nx, "bump_revision"):
            return nx.bump_revision()
        return 0

    def create_entity(self, name: str, entity_type: str = "entity") -> None:
        if self._store is not None:
            self._store.create_entity(name, entity_type=entity_type)

    def invalidate_ladybug_counts_cache(self) -> None:
        if self._store is not None:
            if hasattr(self._store, "invalidate_ladybug_counts_cache"):
                self._store.invalidate_ladybug_counts_cache()
            if hasattr(self._store, "bump_revision"):
                self._store.bump_revision()

    def begin_ladybug_txn(self) -> bool:
        """V221 (F-54): otwiera transakcję LadybugDB dla zewnętrznego write-path.
        Reentrancja: najbardziej zewnętrzne wywołanie wysyła ``BEGIN TRANSACTION``,
        kolejne tylko podnoszą licznik ``_ladybug_txn_depth``. Zwraca True jeżeli ta
        warstwa rzeczywiście otworzyła transakcję (depth był 0)."""
        if self.conn is None:
            return False
        depth = int(self._ladybug_txn_depth)
        if depth > 0 and self._ladybug_txn_native_open:
            self._ladybug_txn_depth = depth + 1
            return False
        if depth > 0:
            log_event(
                "l2_semantic.ladybug",
                "WARNING",
                "Transaction state desynchronized before nested BEGIN; resetting stale depth=%d",
                depth,
            )
            self._ladybug_txn_depth = 0
        conn = self.conn
        try:
            conn.execute("BEGIN TRANSACTION")
        except (RuntimeError, OSError, ValueError, KeyError) as exc:
            self._ladybug_txn_depth = 0
            self._ladybug_txn_native_open = False
            log_event("l2_semantic.ladybug", "ERROR", "BEGIN TRANSACTION failed: %s", exc)
            get_telemetry_sink().record_swallow("l2_semantic.ladybug.schema_driver.begin_ladybug_txn", "tx", exc)
            return False
        self._ladybug_txn_depth = 1
        self._ladybug_txn_native_open = True
        return True

    def commit_ladybug_txn(self) -> bool:
        """Domyka tylko aktywną natywnie transakcję; desync jest wykrywany przed COMMIT."""
        depth = int(self._ladybug_txn_depth)
        if depth > 1:
            if not self._ladybug_txn_native_open:
                self._ladybug_txn_depth = 0
                log_event(
                    "l2_semantic.ladybug",
                    "WARNING",
                    "Transaction depth/native state desync before nested COMMIT (depth=%d)",
                    depth,
                )
                return False
            self._ladybug_txn_depth = depth - 1
            return False
        if depth != 1:
            self._ladybug_txn_depth = 0
            self._ladybug_txn_native_open = False
            return False
        conn = self.conn
        native_open = bool(self._ladybug_txn_native_open)
        if conn is None or not native_open:
            self._ladybug_txn_depth = 0
            self._ladybug_txn_native_open = False
            log_event(
                "l2_semantic.ladybug",
                "WARNING",
                "Transaction depth/native state desync before COMMIT (depth=%d native_open=%s conn=%s); COMMIT suppressed, depth converged to 0",
                depth,
                native_open,
                conn is not None,
            )
            return False
        self._ladybug_txn_depth = 0
        self._ladybug_txn_native_open = False
        try:
            conn.execute("COMMIT")
        except (RuntimeError, OSError, ValueError, KeyError) as exc:
            log_event("l2_semantic.ladybug", "ERROR", "COMMIT failed: %s", exc)
            get_telemetry_sink().record_swallow("l2_semantic.ladybug.schema_driver.commit_ladybug_txn", "tx", exc)
            return False
        self.invalidate_ladybug_counts_cache()
        return True

    def rollback_ladybug_txn(self) -> bool:
        """Awaryjny ROLLBACK, bez wysyłania SQL jeśli natywna transakcja już nie istnieje."""
        depth = int(self._ladybug_txn_depth)
        native_open = self._ladybug_txn_native_open
        self._ladybug_txn_depth = 0
        self._ladybug_txn_native_open = False
        conn = self.conn
        if depth <= 0 or conn is None or not native_open:
            if depth > 0 and not native_open:
                log_event(
                    "l2_semantic.ladybug",
                    "WARNING",
                    "Transaction depth/native state desync before ROLLBACK (depth=%d)",
                    depth,
                )
            return False
        try:
            conn.execute("ROLLBACK")
        except (RuntimeError, OSError, ValueError, KeyError) as exc:
            log_event("l2_semantic.ladybug", "ERROR", "ROLLBACK failed: %s", exc)
            get_telemetry_sink().record_swallow("l2_semantic.ladybug.schema_driver.rollback_ladybug_txn", "tx", exc)
            return False
        return True

    def _has_property(self, table_name: str, property_name: str) -> bool:
        """Introspects LadybugDB schema to check if property exists on a node/rel table."""
        if self.conn is None:
            return False
        try:
            res = self.conn.execute(f'CALL table_info("{table_name}") RETURN *')
            while res.has_next():
                row = res.get_next()
                if len(row) > 1 and str(row[1]).lower() == property_name.lower():
                    return True
        except (RuntimeError, OSError, ValueError, KeyError) as exc:
            log_event(
                "l2_semantic.ladybug",
                "DEBUG",
                "Schema introspection failed for",
                fields={"table": table_name, "property": property_name, "error": repr(exc)},
            )
        return False

    def mark_entity_superseded(self, name: str, superseded_at: float | None = None) -> bool:
        """Oznacza węzeł Entity(name) właściwościami tombstone w LadybugDB oraz RAM."""
        ent = str(name or "").strip()
        if not ent:
            return False
        ts = float(superseded_at if superseded_at is not None else time.time())
        marked_disk = False
        if self.conn is not None:
            try:
                with self._graph_lock:
                    self.conn.execute(
                        "MATCH (e:Entity {name: $name}) SET e.is_superseded = true, e.superseded_at = $ts",
                        {"name": ent, "ts": ts},
                    )
                marked_disk = True
            except (RuntimeError, OSError, ValueError, KeyError) as exc:
                get_telemetry_sink().record_swallow("l2_semantic.ladybug.schema_driver.mark_entity_superseded", ent, exc)
        nx_graph = self.nx_graph
        if nx_graph is not None:
            try:
                with self._graph_lock:
                    if ent in nx_graph:
                        nx_graph.nodes[ent][SUPERSEDED_FLAG_FIELD] = True
                        nx_graph.nodes[ent]["superseded_at"] = ts
                    else:
                        log_event("l2_semantic.ladybug", "DEBUG", "Node not in RAM, tombstone preserved on disk: %s", ent)
            except (RuntimeError, OSError, ValueError, KeyError) as exc:
                log_event(
                    "l2_semantic.ladybug",
                    "DEBUG",
                    "Ladybug RAM entity tombstone skipped for",
                    fields={"entity": ent, "error": repr(exc)},
                )
        return marked_disk

    def _filter_valid_triples_batch(
        self,
        edges: Sequence[CausalEdge] | pa.Table,
        ts: float,
        sess: str,
    ) -> list[dict[str, Any]]:
        valid_batch: list[dict[str, Any]] = []
        if isinstance(edges, pa.Table):
            iter_edges = list(causal_edges_from_arrow(edges))
        else:
            iter_edges = list(edges or ())
        for edge in iter_edges:
            if not isinstance(edge, CausalEdge):
                raise TypeError(f"commit_relations_batch_sync requires CausalEdge or pa.Table, got {type(edge).__name__}")
            s_s = str(edge.source or "").strip()
            p_s = normalize_graph_predicate(edge.predicate)
            o_s = str(edge.target or "").strip()
            c_val = resolve_confidence(edge.weight, default=MISSING_CONFIDENCE_DEFAULT)
            lag_val = max(0, int(edge.lag or 0))
            if not p_s or p_s.upper() in ("CONTAINS", "SYNONYM"):
                continue
            if (
                not s_s
                or len(s_s) > 64
                or s_s.startswith("ver:")
                or "\n" in s_s
                or not is_valid_graph_entity(s_s)
            ):
                continue
            if (
                not o_s
                or len(o_s) > 64
                or o_s.startswith("ver:")
                or "\n" in o_s
                or not is_valid_graph_entity(o_s)
            ):
                continue
            if s_s == o_s:
                continue
            valid_batch.append({
                "s": s_s, "p": p_s,
                "o": o_s,
                "c": max(0.0, min(1.0, c_val)),
                "ts": ts, "sess": sess,
                "lag": lag_val,
            })
        return valid_batch

    def _sync_batch_to_nx_graph(self, nx_graph: Any, valid_batch: list[dict[str, Any]]) -> None:
        for row in valid_batch:
            try:
                s_node = row["s"]
                o_node = row["o"]
                p_val = row["p"]
                c_val = row["c"]
                sess_val = row["sess"]
                ts_val = row["ts"]
                lag_val = int(row.get("lag", 0) or 0)
                if not nx_graph.has_node(s_node):
                    nx_graph.add_node(s_node, type="entity", is_superseded=False)
                if not nx_graph.has_node(o_node):
                    nx_graph.add_node(o_node, type="entity_or_val", is_superseded=False)
                edge_updated = False
                if hasattr(nx_graph, "get_edge_data"):
                    edata = nx_graph.get_edge_data(s_node, o_node)
                    if edata:
                        for _k, d in edata.items():
                            if d and d.get("predicate") == p_val:
                                d["confidence"] = c_val
                                d["session_id"] = sess_val
                                d["timestamp"] = ts_val
                                d["lag"] = lag_val
                                edge_updated = True
                                break
                if not edge_updated:
                    nx_graph.add_edge(
                        s_node,
                        o_node,
                        key=p_val,
                        predicate=p_val,
                        confidence=c_val,
                        session_id=sess_val,
                        timestamp=ts_val,
                        lag=lag_val,
                    )
            except (RuntimeError, OSError, ValueError, KeyError) as nx_err:
                get_telemetry_sink().record_swallow("l2_semantic.ladybug.schema_driver.commit_relations_batch_sync_nx", row["s"], nx_err)

    def commit_relations_batch_sync(
        self,
        edges: Sequence[CausalEdge] | pa.Table,
        session_id: str | None = None,
        timestamp: float | None = None,
    ) -> int:
        """V206 / V259: Batched relation commit using idempotent MERGE to prevent duplicate edge inflation."""
        _enforce_direct_graph_write_trap()
        if edges is None or (isinstance(edges, pa.Table) and edges.num_rows == 0) or (not isinstance(edges, pa.Table) and not edges):
            return 0
        ts = float(timestamp if timestamp is not None else time.time())
        sess = str(session_id or "")
        valid_batch = self._filter_valid_triples_batch(edges, ts, sess)
        if not valid_batch:
            return 0
        with self._graph_lock:
            nx_graph = self.nx_graph
            disk_batch = valid_batch
            if nx_graph is not None:
                # V278: RAM-first update (< 0.2 ms) & deduplicate against RAM _node_to_idx / edges
                disk_batch = []
                for row in valid_batch:
                    s, p, o, c = row["s"], row["p"], row["o"], float(row["c"])
                    already_exact = False
                    if s in nx_graph and o in nx_graph and nx_graph.has_edge(s, o):
                        edata = nx_graph.get_edge_data(s, o)
                        if edata:
                            for d in edata.values():
                                if (
                                    d is not None
                                    and d.get("predicate") == p
                                    and abs(float(d.get("confidence", 1.0)) - c) < 1e-4
                                    and int(d.get("lag", 0) or 0) == int(row.get("lag", 0) or 0)
                                ):
                                    already_exact = True
                                    break
                    if not already_exact:
                        disk_batch.append(row)
                self._sync_batch_to_nx_graph(nx_graph, valid_batch)
            if disk_batch:
                self.invalidate_ladybug_counts_cache()
            if self.conn is not None and disk_batch:
                try:
                    self.conn.execute("""
                        UNWIND $batch AS row
                        MERGE (u:Entity {name: row.s}) ON CREATE SET u.entity_type = "entity"
                        MERGE (v:Entity {name: row.o}) ON CREATE SET v.entity_type = "entity_or_val"
                        MERGE (u)-[r:RELATION {predicate: row.p}]->(v)
                        ON CREATE SET r.confidence = row.c, r.timestamp = row.ts, r.session_id = row.sess, r.lag = row.lag
                        ON MATCH SET r.confidence = row.c, r.timestamp = row.ts, r.session_id = row.sess, r.lag = row.lag
                    """, {"batch": disk_batch})
                except (RuntimeError, OSError, ValueError, KeyError) as exc:
                    get_telemetry_sink().record_swallow("l2_semantic.ladybug.schema_driver.commit_relations_batch_sync", "batch", exc)
            self.bump_revision()
        return len(valid_batch)

    def has_passage(self, passage_id: str) -> bool:
        """Checks whether a Passage node (`passage_id` or `source_key`) already exists."""
        pid = str(passage_id).strip()
        if not pid:
            return False
        alt_pid = pid if pid.startswith("passage:") else f"passage:{pid}"
        with self._graph_lock:
            for cand in (pid, alt_pid):
                if cand in self.nx_graph and self.nx_graph.nodes[cand].get("type") == "passage":
                    return True
            if self.conn is not None:
                try:
                    res = self.conn.execute(
                        "MATCH (p:Passage) WHERE p.passage_id = $pid OR p.passage_id = $alt OR p.source_key = $pid RETURN count(p)",
                        {"pid": pid, "alt": alt_pid},
                    )
                    if res.has_next() and int(res.get_next()[0]) > 0:
                        return True
                except (RuntimeError, OSError, ValueError, KeyError) as exc:
                    log_event("l2_semantic.ladybug", "DEBUG", "has_relation Cypher check fallback: %s", exc)
                    return False
        return False

    def rollback_dual_node_record(self, passage_id: str, created_entities: list[str] | None = None) -> None:
        """Atomically rolls back Passage, CONTAINS, and newly created Entities/SYNONYMs on write failure."""
        pid = str(passage_id).strip()
        alt_pid = pid if pid.startswith("passage:") else f"passage:{pid}"
        with self._graph_lock:
            for cand in (pid, alt_pid):
                if cand in self.nx_graph:
                    self.nx_graph.remove_node(cand)
            for ent in created_entities or []:
                if ent in self.nx_graph:
                    self.nx_graph.remove_node(ent)
            if self.conn is not None:
                for cand in (pid, alt_pid):
                    try:
                        self.conn.execute(
                            "MATCH (p:Passage {passage_id: $pid}) DETACH DELETE p",
                            {"pid": cand},
                        )
                    except (RuntimeError, OSError, ValueError, KeyError) as exc:
                        log_event("l2_semantic.ladybug", "DEBUG", "Ladybug rollback Passage cleanup warning: %s", exc)
                for ent in created_entities or []:
                    try:
                        self.conn.execute(
                            "MATCH (e:Entity {name: $ename}) DETACH DELETE e",
                            {"ename": str(ent)},
                        )
                    except (RuntimeError, OSError, ValueError, KeyError) as exc:
                        log_event("l2_semantic.ladybug", "DEBUG", "Ladybug rollback Entity cleanup warning: %s", exc)
            # Disk row counts just changed: drop the stale counts cache (V201).
            self.invalidate_ladybug_counts_cache()

    def _extract_passage_entities(
        self,
        skey: str,
        txt: str,
        passage_id: str,
        explicit_entities: list[str] | None,
        gist: str | None,
    ) -> list[str]:
        unique_ents: list[str] = []
        if explicit_entities is not None:
            for ent in explicit_entities:
                ent_s = str(ent).strip()
                if ent_s and ent_s not in unique_ents:
                    unique_ents.append(ent_s)
        else:
            extraction = extract_openie_phrases_and_triples(
                source_key=skey,
                text=txt,
                gist=gist if gist else None,
                passage_id=passage_id,
            )
            for ent in extraction.entities:
                ent_s = str(ent).strip()
                if ent_s and ent_s not in unique_ents:
                    unique_ents.append(ent_s)
        return unique_ents[:16]

    def _link_passage_synonyms(
        self,
        valid_ents: list[str],
        explicit_synonyms: list[tuple[str, str, float]] | None,
    ) -> int:
        edges_added = 0
        if not valid_ents:
            return 0
        existing_ents: list[str] = list(valid_ents)
        if self.nx_graph is not None:
            for n_id, n_data in list(self.nx_graph.nodes(data=True))[:8]:
                if n_data and n_data.get("type") == "passage":
                    continue
                n_str = str(n_id).strip()
                if n_str and n_str not in existing_ents:
                    existing_ents.append(n_str)
        syn_pairs = build_synonym_edges(
            existing_ents,
            sim_threshold=0.80,
            max_pairs_per_entity=3,
        )
        if explicit_synonyms:
            for sp in explicit_synonyms:
                if isinstance(sp, (list, tuple)) and len(sp) >= 3:
                    syn_pairs.append((str(sp[0]), str(sp[1]), float(sp[2])))
        capped_set = set(valid_ents)
        syn_rows: list[dict[str, Any]] = []
        seen_syn: set[tuple[str, str]] = set()
        nx_g = self.nx_graph
        for ea, eb, sim_val in syn_pairs:
            if ea in capped_set or eb in capped_set:
                for u_e, v_e in ((ea, eb), (eb, ea)):
                    if (u_e, v_e) in seen_syn:
                        continue
                    seen_syn.add((u_e, v_e))
                    already_linked = False
                    if nx_g is not None:
                        if u_e not in nx_g:
                            nx_g.add_node(u_e, type="entity")
                        if v_e not in nx_g:
                            nx_g.add_node(v_e, type="entity")
                        already_linked = any(
                            d and d.get("predicate") == "SYNONYM"
                            for d in (nx_g.get_edge_data(u_e, v_e) or {}).values()
                        )
                        if not already_linked:
                            nx_g.add_edge(u_e, v_e, key="SYNONYM", predicate="SYNONYM", sim=float(sim_val))
                    if not already_linked:
                        syn_rows.append({"ea": u_e, "eb": v_e, "sim": float(sim_val)})
                        edges_added += 1
        if syn_rows and self.conn is not None:
            self.conn.execute(
                "UNWIND $rows AS row "
                "MERGE (a:Entity {name: row.ea}) ON CREATE SET a.entity_type = 'entity' "
                "MERGE (b:Entity {name: row.eb}) ON CREATE SET b.entity_type = 'entity' "
                "MERGE (a)-[r:SYNONYM]->(b) ON CREATE SET r.sim = row.sim ON MATCH SET r.sim = row.sim",
                {"rows": syn_rows},
            )
        return edges_added

    def index_dual_node_passage(
        self,
        source_key: str,
        text: str,
        ingest_at: str | None = None,
        gist: str | None = None,
        explicit_entities: list[str] | None = None,
        explicit_synonyms: list[tuple[str, str, float]] | None = None,
        speech_act: str | None = None,
        session_id: str | None = None,
    ) -> int:
        """Consolidated single choke-point for indexing a Dual-Node Passage (`Passage` + `CONTAINS` + `SYNONYM`) with atomic rollback."""
        skey = str(source_key).strip()
        txt = str(text).strip()
        if not skey or not txt:
            return 0
        _t0 = time.perf_counter()  # V213-R2: latency profile (extract vs ladybug txn)
        passage_id = skey
        capped_ents = self._extract_passage_entities(skey, txt, passage_id, explicit_entities, gist)
        _t_extract = (time.perf_counter() - _t0) * 1000.0
        with self._graph_lock:
            created_entities: list[str] = []
            edges_added = 0
            valid_ents: list[str] = []
            new_contains: list[dict[str, Any]] = []
            ing_ts = str(ingest_at or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
            sess_val = str(session_id or "")
            pid = passage_id

            # V278: Update RAM AtlasMultiDiGraph FIRST (< 0.2 ms), O(1) dedup against _node_to_idx
            nx_g = self.nx_graph
            candidate_ents = list(capped_ents)
            if not candidate_ents and is_valid_graph_entity(skey):
                candidate_ents = [skey]
            for ent in candidate_ents:
                if not is_valid_graph_entity(ent):
                    self.projection_rejected_count += 1
                    log_event(
                        "l2_semantic.ladybug",
                        "DEBUG",
                        "[V164:PROJECTION_REJECTED] OpenIE non-entity=%r for passage=%r",
                        ent,
                        passage_id,
                    )
                    continue
                valid_ents.append(ent)
                if nx_g is None or ent not in nx_g:
                    created_entities.append(ent)
                    if nx_g is not None:
                        nx_g.add_node(ent, type="entity")
                if nx_g is None or not nx_g.has_edge(pid, ent):
                    new_contains.append({"ent": ent, "weight": 1.0, "sess": sess_val})
                    if nx_g is not None:
                        if pid not in nx_g:
                            nx_g.add_node(pid, type="passage", source_key=skey, text=txt, ingest_at=ing_ts, session_id=sess_val)
                        else:
                            nx_g.nodes[pid].update(type="passage", source_key=skey, text=txt, ingest_at=ing_ts, session_id=sess_val)
                        nx_g.add_edge(pid, ent, key="CONTAINS", predicate="CONTAINS", weight=1.0, session_id=sess_val)
                    edges_added += 1
                elif nx_g is not None:
                    if pid not in nx_g:
                        nx_g.add_node(pid, type="passage", source_key=skey, text=txt, ingest_at=ing_ts, session_id=sess_val)
                    else:
                        nx_g.nodes[pid].update(type="passage", source_key=skey, text=txt, ingest_at=ing_ts, session_id=sess_val)

            if not valid_ents:
                return 0

            _ext_txn = int(self._ladybug_txn_depth) > 0
            _txn_open = self.conn is not None and not _ext_txn
            if _txn_open:
                self.conn.execute("BEGIN TRANSACTION")
            _t_ladybug = time.perf_counter()
            try:
                if self.conn is not None:
                    if new_contains:
                        self.conn.execute(
                            "MERGE (p:Passage {passage_id: $pid}) "
                            "ON CREATE SET p.source_key = $skey, p.text = $txt, p.ingest_at = $ing, p.session_id = $sess "
                            "ON MATCH SET p.source_key = $skey, p.text = $txt, p.ingest_at = $ing, p.session_id = $sess "
                            "WITH p UNWIND $rows AS row "
                            "MERGE (e:Entity {name: row.ent}) ON CREATE SET e.entity_type = 'entity' "
                            "MERGE (p)-[r:CONTAINS]->(e) "
                            "ON CREATE SET r.weight = row.weight, r.session_id = row.sess "
                            "ON MATCH SET r.weight = row.weight, r.session_id = row.sess",
                            {"pid": pid, "skey": skey, "txt": txt, "ing": ing_ts, "sess": sess_val, "rows": new_contains},
                        )
                    else:
                        self.conn.execute(
                            "MERGE (p:Passage {passage_id: $pid}) "
                            "ON CREATE SET p.source_key = $skey, p.text = $txt, p.ingest_at = $ing, p.session_id = $sess "
                            "ON MATCH SET p.source_key = $skey, p.text = $txt, p.ingest_at = $ing, p.session_id = $sess",
                            {"pid": pid, "skey": skey, "txt": txt, "ing": ing_ts, "sess": sess_val},
                        )
                edges_added += self._link_passage_synonyms(valid_ents, explicit_synonyms)
                if _txn_open:
                    self.conn.execute("COMMIT")
            except (RuntimeError, OSError, ValueError, KeyError):
                if _txn_open:
                    try:
                        self.conn.execute("ROLLBACK")
                    except (RuntimeError, OSError, ValueError, KeyError) as tx_exc:
                        get_telemetry_sink().record_swallow("l2_semantic.ladybug.schema_driver.index_dual_node_passage.rollback", passage_id, tx_exc)
                self.rollback_dual_node_record(passage_id, created_entities)
                raise
            log_event(
                "l2_semantic.ladybug",
                "DEBUG",
                "[V213-R2:LADYBUG_PROFILE] total=%.2fms extract=%.2fms ladybug_txn=%.2fms ents=%d edges=%d",
                (time.perf_counter() - _t0) * 1000.0,
                _t_extract,
                (time.perf_counter() - _t_ladybug) * 1000.0,
                len(valid_ents) if "valid_ents" in locals() else 0,
                edges_added,
            )
            if edges_added > 0:
                self.invalidate_ladybug_counts_cache()
            return edges_added

    def get_dual_node_coverage(self) -> float:
        """Returns ratio of Passage nodes having >=1 CONTAINS edge (`0.0` before migration, `1.0` after)."""
        with self._graph_lock:
            passage_nodes = [
                n for n, d in self.nx_graph.nodes(data=True) if d and d.get("type") == "passage"
            ]
            if passage_nodes:
                with_c = 0
                for p_node in passage_nodes:
                    has_c = any(
                        ed and ed.get("predicate") == "CONTAINS"
                        for _, _, ed in self.nx_graph.edges(p_node, data=True)
                    )
                    if has_c:
                        with_c += 1
                return round(float(with_c) / float(len(passage_nodes)), 4)
            if self.conn is not None:
                try:
                    rp = self.conn.execute("MATCH (p:Passage) RETURN count(p)")
                    total_p = int(rp.get_next()[0]) if rp.has_next() else 0
                    if total_p <= 0:
                        return 0.0
                    rc = self.conn.execute("MATCH (p:Passage)-[:CONTAINS]->() RETURN count(DISTINCT p.passage_id)")
                    cov_p = int(rc.get_next()[0]) if rc.has_next() else 0
                    return round(float(cov_p) / float(total_p), 4)
                except (RuntimeError, OSError, ValueError, KeyError) as exc:
                    log_event("l2_semantic.ladybug", "DEBUG", "dual_node_coverage Cypher check failed: %s", exc)
                    return 0.0
        return 0.0

    def add_passage(
        self,
        passage_id: str,
        source_key: str,
        text: str,
        ingest_at: str | None = None,
        session_id: str | None = None,
    ) -> None:
        """Synchronously adds a Passage node (with `ingest_at`) to NetworkX and Kùzu."""
        pid = str(passage_id).strip()
        skey = str(source_key).strip()
        txt = str(text).strip()
        if not pid:
            return
        if isinstance(ingest_at, datetime):
            ing_str = ingest_at.isoformat()
        elif ingest_at is not None and str(ingest_at).strip():
            ing_str = str(ingest_at).strip()
        else:
            ing_str = datetime.now(timezone.utc).isoformat()
        with self._graph_lock:
            self.nx_graph.add_node(
                pid,
                type="passage",
                source_key=skey,
                text=txt,
                ingest_at=ing_str,
                session_id=session_id,
            )
            if self.conn is not None:
                try:
                    self.conn.execute(
                        "MERGE (p:Passage {passage_id: $pid}) "
                        "ON CREATE SET p.source_key = $skey, p.text = $txt, p.ingest_at = $ing, p.session_id = $sess "
                        "ON MATCH SET p.source_key = $skey, p.text = $txt, p.ingest_at = $ing, p.session_id = $sess",
                        {"pid": pid, "skey": skey, "txt": txt, "ing": ing_str, "sess": session_id},
                    )
                except (RuntimeError, OSError, ValueError, KeyError) as exc:
                    metrics.counter("ladybug_write_error").inc()
                    get_telemetry_sink().record_swallow("l2_semantic.ladybug.schema_driver.add_passage", pid, exc)
                    raise LadybugWriteError(f"Ladybug add_passage failed: {exc}") from exc

    def add_contains(
        self,
        passage_id: str,
        entity_name: str,
        weight: float = 1.0,
        session_id: str | None = None,
        persist_to_ladybug: bool = True,
        entity_already_exists: bool = False,
    ) -> None:
        """Synchronously adds a CONTAINS edge (FROM Passage TO Entity)."""
        pid = str(passage_id).strip()
        ename = str(entity_name).strip()
        if not pid or not ename:
            return
        if not is_valid_graph_entity(ename):
            self.projection_rejected_count += 1
            log_event(
                "l2_semantic.ladybug",
                "DEBUG",
                "[V164:PROJECTION_REJECTED] CONTAINS endpoint non-entity=%r passage=%r",
                ename,
                pid,
            )
            return
        w = float(weight)
        with self._graph_lock:
            if pid not in self.nx_graph:
                self.nx_graph.add_node(pid, type="passage", source_key=pid, text="")
            if ename not in self.nx_graph:
                self.nx_graph.add_node(ename, type="entity")
            self.nx_graph.add_edge(
                pid,
                ename,
                key="CONTAINS",
                predicate="CONTAINS",
                confidence=w,
                weight=w,
                timestamp=time.time(),
                session_id=session_id,
            )
            if persist_to_ladybug and self.conn is not None:
                try:
                    if not entity_already_exists:
                        self.conn.execute(
                            "MERGE (e:Entity {name: $ename}) ON CREATE SET e.entity_type = 'entity'",
                            {"ename": ename},
                        )
                    self.conn.execute(
                        "MATCH (p:Passage), (e:Entity) "
                        "WHERE p.passage_id = $pid AND e.name = $ename "
                        "MERGE (p)-[c:CONTAINS]->(e) "
                        "ON CREATE SET c.weight = $w, c.session_id = $sess "
                        "ON MATCH SET c.weight = CASE WHEN $w > c.weight THEN $w ELSE c.weight END, c.session_id = CASE WHEN c.session_id IS NULL THEN $sess ELSE c.session_id END",
                        {"pid": pid, "ename": ename, "w": w, "sess": session_id},
                    )
                except (RuntimeError, OSError, ValueError, KeyError) as exc:
                    metrics.counter("ladybug_write_error").inc()
                    get_telemetry_sink().record_swallow("l2_semantic.ladybug.schema_driver.add_contains", f"{pid}->{ename}", exc)
                    raise LadybugWriteError(f"Ladybug add_contains failed: {exc}") from exc

    def add_synonym(self, entity_a: str, entity_b: str, sim: float) -> None:
        """Synchronously adds bidirectional SYNONYM edges between two entities."""
        ea = str(entity_a).strip()
        eb = str(entity_b).strip()
        if not ea or not eb or ea == eb:
            return
        s_val = float(sim)
        with self._graph_lock:
            ea_existed = ea in self.nx_graph
            eb_existed = eb in self.nx_graph
            self.nx_graph.add_node(ea, type="entity")
            self.nx_graph.add_node(eb, type="entity")
            for u, v in ((ea, eb), (eb, ea)):
                self.nx_graph.add_edge(
                    u,
                    v,
                    key="SYNONYM",
                    predicate="SYNONYM",
                    confidence=s_val,
                    sim=s_val,
                    timestamp=time.time(),
                )
            if self.conn is not None:
                try:
                    for name, existed in ((ea, ea_existed), (eb, eb_existed)):
                        if not existed:
                            self.conn.execute(
                                "MERGE (e:Entity {name: $name}) ON CREATE SET e.entity_type = 'entity'",
                                {"name": name},
                            )
                    for u, v in ((ea, eb), (eb, ea)):
                        self.conn.execute(
                            "MATCH (a:Entity), (b:Entity) "
                            "WHERE a.name = $u AND b.name = $v "
                            "MERGE (a)-[s:SYNONYM]->(b) "
                            "ON CREATE SET s.sim = $sim "
                            "ON MATCH SET s.sim = CASE WHEN $sim > s.sim THEN $sim ELSE s.sim END",
                            {"u": u, "v": v, "sim": s_val},
                        )
                except (RuntimeError, OSError, ValueError, KeyError) as exc:
                    metrics.counter("ladybug_write_error").inc()
                    get_telemetry_sink().record_swallow("l2_semantic.ladybug.schema_driver.add_synonym", f"{ea}<->{eb}", exc)
                    raise LadybugWriteError(f"Ladybug add_synonym failed: {exc}") from exc

