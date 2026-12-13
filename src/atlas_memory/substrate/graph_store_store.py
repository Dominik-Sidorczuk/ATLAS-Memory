"""Ring 2 (substrate) graph_storestore: LadybugGraphStore — composed facade over schema/migration/hydrator/queries/gc submodules."""
from __future__ import annotations

import asyncio
import math
import os
import shutil
import sqlite3
import tempfile
import threading
import time
from collections import defaultdict
from typing import Any

import numpy as np
import rustworkx as rx

from atlas_memory.spec.errors import InvariantViolation
from atlas_memory.spec.models import MemoryRecord, resolve_confidence
from atlas_memory.spec.protocols import emit_log_event as log_event
from atlas_memory.spec.protocols import get_telemetry_sink
from atlas_memory.spec.text import (
    is_valid_graph_entity,
)
from atlas_memory.substrate.graph_store_core import (
    GRAPH_ENGINE_BACKEND,
    HAS_GRAPH_DB,
    LADYBUG_BUFFER_POOL_BYTES,
    GraphDatabaseDriver,
    LadybugWriteError,
    _enforce_direct_graph_write_trap,
    safe_close_graph_db,
)
from atlas_memory.substrate.graph_store_hydrator import LadybugRamHydrator
from atlas_memory.substrate.graph_store_migration import LadybugSchemaMigration
from atlas_memory.substrate.graph_store_orphan_gc import LadybugOrphanGC
from atlas_memory.substrate.graph_store_queries import LadybugGraphQueries
from atlas_memory.substrate.graph_store_schema import LadybugSchemaDriver, normalize_graph_predicate
from atlas_memory.substrate.ram_graph import AtlasMultiDiGraph


class LadybugGraphStore:
    """L2: Wbudowana Dyskowa Baza Grafowa LadybugDB (Cypher Arrow Lakehouse) + Rustworkx z kontrolą pamięci RAM."""

    nx_graph: Any = None

    def __init__(self, db_path: str | None = None, buffer_pool_size_bytes: int = LADYBUG_BUFFER_POOL_BYTES):
        self._lock = asyncio.Lock()
        self._graph_lock = threading.RLock()
        self.nx_graph = AtlasMultiDiGraph()
        self.projection_rejected_count: int = 0
        self.skipped_literals_count: int = 0
        self._cached_ladybug_nodes: int | None = None
        self._cached_ladybug_edges: int | None = None
        self._last_cpof_count: int | None = None
        self._cached_cpof_cnt_sig: Any | None = None
        self._cached_cpof_cnt_val: int = 0
        self._last_cpof_max_severity: float | None = None
        self._cached_cpof_sev_sig: Any | None = None
        self._cached_cpof_sev_val: float = 0.0
        self.last_close_report: dict[str, Any] = {}
        self._in_finalizer: bool = False
        self.nx_graph._lock = self._graph_lock
        self.db_path = db_path
        self.buffer_pool_size = max(64 * 1024 * 1024, int(buffer_pool_size_bytes or LADYBUG_BUFFER_POOL_BYTES))
        self._temp_dir = None

        self.schema = LadybugSchemaDriver(self)
        self.migration = LadybugSchemaMigration(self)
        self.gc = LadybugOrphanGC(self)
        self.hydrator = LadybugRamHydrator(self)
        self.queries = LadybugGraphQueries(self)

        if HAS_GRAPH_DB:
            if not db_path or db_path == ":memory:":
                self._temp_dir = tempfile.mkdtemp(prefix="graph_mem_")
                self.db_path = os.path.join(self._temp_dir, "graph_db")
            elif db_path:
                # V229: Auto-migracja z legacy katalogu/pliku grafu do LadybugDB
                p_abs = os.path.abspath(db_path)
                if not os.path.exists(p_abs) and os.path.basename(p_abs) == "ladybug":
                    legacy_dir = os.path.join(os.path.dirname(p_abs), "kuzu")
                    if os.path.exists(legacy_dir):
                        try:
                            log_event("l2_semantic.ladybug_graph", "INFO", "Auto-migrating legacy graph DB from %s to %s", legacy_dir, p_abs)
                            if os.path.isdir(legacy_dir):
                                shutil.copytree(legacy_dir, p_abs)
                            else:
                                shutil.copy2(legacy_dir, p_abs)
                                legacy_wal = legacy_dir + ".wal"
                                if os.path.exists(legacy_wal):
                                    shutil.copy2(legacy_wal, p_abs + ".wal")
                        except (OSError, RuntimeError) as m_exc:
                            log_event("l2_semantic.ladybug_graph", "WARNING", "Auto-migration from legacy graph DB failed: %s", m_exc)

            try:
                # Inicjalizacja silnika grafowego (LadybugDB) z limitem pamięci bufora
                self.db = GraphDatabaseDriver.create_database(self.db_path, buffer_pool_size=self.buffer_pool_size)
                self.conn = GraphDatabaseDriver.create_connection(self.db)
                self._init_schema()
            except (RuntimeError, OSError, ValueError, KeyError) as exc:
                log_event('l2_semantic.ladybug_graph', 'WARNING', 'Graph DB (%s) unavailable (init): %s', GRAPH_ENGINE_BACKEND, exc)
                self.db = None
                self.conn = None
                if self._temp_dir and os.path.exists(self._temp_dir):
                    shutil.rmtree(self._temp_dir, ignore_errors=True)
                    self._temp_dir = None
        else:
            self.db = None
            self.conn = None

    async def get_subgraph_relations(self, entities: list[str], max_depth: int = 2) -> dict[str, Any]:  # Boundary I/O: LadybugDB subgraph query
        return await self.queries.get_subgraph_relations(entities, max_depth=max_depth)


    def count_entities(self, name: str) -> int:
        return self.queries.count_entities(name)

    def entity_exists(self, name: str) -> bool:
        return self.queries.entity_exists(name)

    def resolve_entity_names_on_disk(self, name: str, limit: int = 10) -> list[str]:
        return self.queries.resolve_entity_names_on_disk(name, limit=limit)

    def get_relations_on_disk(self, name: str, limit: int = 50) -> list[dict[str, str | float | None]]:
        return self.queries.get_relations_on_disk(name, limit=limit)

    def personalized_pagerank(self, *args: Any, **kwargs: Any) -> Any:
        return self.queries.personalized_pagerank(*args, **kwargs)


    def hydrate_from_disk_sync(self, reconcile: bool = True) -> dict[str, int]:
        if reconcile and self.gc is not None:
            self.gc.reconcile_graph_drift_sync()
        return self.hydrator.hydrate_from_disk_sync(reconcile=False)

    async def hydrate_from_disk(self) -> dict[str, int]:
        return await self.hydrator.hydrate_from_disk()

    def get_stats_sync(self) -> dict[str, int | bool | str | None]:
        return self.hydrator.get_stats_sync()

    async def get_stats(self) -> dict[str, int | bool | str | None]:
        return await self.hydrator.get_stats()

    @property
    def node_count(self) -> int:
        return self.hydrator.node_count

    @property
    def edge_count(self) -> int:
        return self.hydrator.edge_count

    def bump_revision(self) -> int:
        return self.schema.bump_revision()

    def begin_ladybug_txn(self) -> bool:
        return self.schema.begin_ladybug_txn()

    def commit_ladybug_txn(self) -> bool:
        return self.schema.commit_ladybug_txn()

    def rollback_ladybug_txn(self) -> bool:
        return self.schema.rollback_ladybug_txn()

    def mark_entity_superseded(self, name: str, superseded_at: float | None = None) -> bool:
        return self.schema.mark_entity_superseded(name, superseded_at=superseded_at)

    def commit_relations_batch_sync(self, *args: Any, **kwargs: Any) -> Any:
        return self.schema.commit_relations_batch_sync(*args, **kwargs)

    def remove_edge_sync(self, subject: str, predicate: str, object_: str) -> bool:
        return self.gc.remove_edge_sync(subject, predicate, object_)

    async def remove_edge(self, subject: str, predicate: str, object_: str) -> bool:
        return await self.gc.remove_edge(subject, predicate, object_)

    def remove_subject_edges_sync(self, subject: str) -> int:
        return self.gc.remove_subject_edges_sync(subject)


    async def garbage_collect_orphans(self) -> int:
        return await self.gc.garbage_collect_orphans()

    def reconcile_graph_drift_sync(self) -> dict[str, int]:
        return self.gc.reconcile_graph_drift_sync()

    def migrate_dual_node_schema_and_populate(self, *args: Any, **kwargs: Any) -> Any:
        return self.migration.migrate_dual_node_schema_and_populate(*args, **kwargs)

    def export_graph_to_parquet(self, dir_path: str) -> dict[str, int]:
        return self.migration.export_graph_to_parquet(dir_path)

    def import_graph_from_parquet(self, dir_path: str) -> dict[str, int]:
        return self.migration.import_graph_from_parquet(dir_path)

    def _init_schema(self) -> None:
        return self.migration._init_schema()

    def _has_property(self, table_name: str, property_name: str) -> bool:
        return self.schema._has_property(table_name, property_name)

    def purge_invalid_entities_on_boot(self) -> int:
        return self.gc.purge_invalid_entities_on_boot()

    @property
    def _graph_revision(self) -> int:
        # Kontrakt: self.nx_graph to AtlasMultiDiGraph (zawsze z property `revision`).
        return int(self.nx_graph.revision) if self.nx_graph is not None else 0

    @property
    def revision(self) -> int:
        return self._graph_revision

    @property
    def _ladybug_stats_cache_rev(self) -> Any:
        # Kontrakt: hydrator zawsze inicjalizuje `_ladybug_stats_cache_rev` w __init__.
        return self.hydrator._ladybug_stats_cache_rev

    @_ladybug_stats_cache_rev.setter
    def _ladybug_stats_cache_rev(self, val: Any) -> None:
        self.hydrator._ladybug_stats_cache_rev = val

    @property
    def _ladybug_stats_cache(self) -> Any:
        # Kontrakt: hydrator zawsze inicjalizuje `_ladybug_stats_cache` w __init__.
        return self.hydrator._ladybug_stats_cache

    @_ladybug_stats_cache.setter
    def _ladybug_stats_cache(self, val: Any) -> None:
        self.hydrator._ladybug_stats_cache = val

    def get_node_relations(self, *args: Any, **kwargs: Any) -> Any:
        return self.queries.get_node_relations(*args, **kwargs)

    def create_entity(self, name: str, entity_type: str = "entity") -> None:
        """V104.5 (FIX-1): Ensures an Entity node exists before linking CON"""
        self.add_entity(name=name, entity_type=entity_type)

    def add_passage(self, *args: Any, **kwargs: Any) -> Any:
        return self.schema.add_passage(*args, **kwargs)

    def add_contains(self, *args: Any, **kwargs: Any) -> Any:
        return self.schema.add_contains(*args, **kwargs)

    def add_synonym(self, *args: Any, **kwargs: Any) -> Any:
        return self.schema.add_synonym(*args, **kwargs)

    def rollback_dual_node_record(self, *args: Any, **kwargs: Any) -> Any:
        return self.schema.rollback_dual_node_record(*args, **kwargs)

    def index_dual_node_passage(self, *args: Any, **kwargs: Any) -> Any:
        return self.schema.index_dual_node_passage(*args, **kwargs)

    def has_passage(self, *args: Any, **kwargs: Any) -> Any:
        return self.schema.has_passage(*args, **kwargs)

    def get_dual_node_coverage(self, *args: Any, **kwargs: Any) -> Any:
        return self.schema.get_dual_node_coverage(*args, **kwargs)


    def _add_entity_internal(self, name: str, entity_type: str = "entity") -> None:
        """Internal uncapped entity addition executed by EpistemicWritePath"""
        if not is_valid_graph_entity(name):
            raise InvariantViolation(
                module="l2_semantic.ladybug_graph",
                name="entity_gate_rejected",
                observed=0,
                expected=1,
                hint=f"Non-nominal or invalid entity rejected at choke-point: {name!r}",
            )
        with self._graph_lock:
            self.invalidate_ladybug_counts_cache()
            self.nx_graph.add_node(name, type=entity_type)
            if self.conn is not None:
                try:
                    self.conn.execute(
                        "MERGE (e:Entity {name: $name}) ON CREATE SET e.entity_type = $etype",
                        {"name": name, "etype": entity_type},
                    )
                except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                    log_event('l2_semantic.ladybug_graph', 'WARNING', 'Ladybug add_entity error: %s', exc)

    def add_entity(self, name: str, entity_type: str = "entity") -> None:
        """Synchronously adds a node to NetworkX and LadybugDB graph."""
        _enforce_direct_graph_write_trap()
        return self._add_entity_internal(name=name, entity_type=entity_type)

    def _add_relation_internal(
        self,
        subject: str,
        predicate: str,
        obj_val: str = "",
        confidence: float = 1.0,
        timestamp: float | None = None,
        session_id: str | None = None,
        **kwargs: Any,
    ) -> None:
        """Internal uncapped relation addition executed by EpistemicWritePa"""
        if not obj_val and "object" in kwargs:
            obj_val = kwargs.pop("object")
        ts = time.time() if timestamp is None else timestamp
        # V164/V187: gate na endpointach relacji — literały (np. port 5432, liczby) są pomijane
        # ze statusem skipped_literal_node bez wysadzania transakcji zapisu InvariantViolation.
        subj_s = str(subject or "").strip()
        obj_s = str(obj_val or "").strip()
        predicate = normalize_graph_predicate(predicate)
        if not predicate or predicate.upper() in ("CONTAINS", "SYNONYM"):
            return

        if (
            not subj_s
            or len(subj_s) > 64
            or subj_s.startswith("ver:")
            or "\n" in subj_s
            or not is_valid_graph_entity(subj_s)
        ):
            self.skipped_literals_count += 1
            log_event("l2_semantic.ladybug_graph", "DEBUG", "[GRAPH:LITERAL] skipped_literal_node subject=%r", subj_s[:80], fields={"status": "skipped_literal_node", "endpoint": "subject", "value": subj_s[:80]})
            return

        if (
            not obj_s
            or len(obj_s) > 64
            or obj_s.startswith("ver:")
            or "\n" in obj_s
            or not is_valid_graph_entity(obj_s)
        ):
            self.skipped_literals_count += 1
            log_event("l2_semantic.ladybug_graph", "DEBUG", "[GRAPH:LITERAL] skipped_literal_node object=%r", obj_s[:80], fields={"status": "skipped_literal_node", "endpoint": "object", "value": obj_s[:80]})
            return

        subject = subj_s
        object = obj_s
        with self._graph_lock:
            self.invalidate_ladybug_counts_cache()
            # V187: Pełna spójność RAM -> LadybugDB: zapis na dysk LadybugDB wykonujemy NAJPIERW.
            # Jeśli LadybugDB zgłosi błąd, graf RAM (nx_graph) nie zostaje zanieczyszczony.
            if self.conn is not None:
                try:
                    self.conn.execute(
                        "MERGE (e:Entity {name: $name}) ON CREATE SET e.entity_type = 'entity'",
                        {"name": subject},
                    )
                    self.conn.execute(
                        "MERGE (e:Entity {name: $name}) ON CREATE SET e.entity_type = 'entity_or_val'",
                        {"name": object},
                    )
                    # V72.1 (G1): MERGE na związku z guardem MAX — powtórzenie trojki
                    # aktualizuje tylko w górę (CASE WHEN), więc confidence/timestamp
                    # nigdy nie regresują. Zweryfikowane sondą na silniku LadybugDB.
                    self.conn.execute("""
                        MATCH (u:Entity), (v:Entity)
                        WHERE u.name = $u_name AND v.name = $v_name
                        MERGE (u)-[r:RELATION {predicate: $pred}]->(v)
                        ON CREATE SET r.confidence = $conf, r.timestamp = $ts, r.session_id = $sess
                        ON MATCH SET
                            r.confidence = CASE WHEN $conf > r.confidence THEN $conf ELSE r.confidence END,
                            r.timestamp  = CASE WHEN $ts > r.timestamp THEN $ts ELSE r.timestamp END,
                            r.session_id = CASE WHEN r.session_id IS NULL THEN $sess ELSE r.session_id END
                    """, {
                        "u_name": subject, "v_name": object,
                        "pred": predicate, "conf": confidence,
                        "ts": ts, "sess": session_id,
                    })
                    if str(predicate).upper() == "FALSIFIED":
                        try:
                            self.conn.execute("""
                                MATCH (u:Entity), (v:Entity)
                                WHERE u.name = $u_name AND v.name = $v_name
                                MERGE (u)-[r:FALSIFIED]->(v)
                                ON CREATE SET r.confidence = $conf, r.timestamp = $ts, r.session_id = $sess
                                ON MATCH SET
                                    r.confidence = CASE WHEN $conf > r.confidence THEN $conf ELSE r.confidence END,
                                    r.timestamp  = CASE WHEN $ts > r.timestamp THEN $ts ELSE r.timestamp END,
                                    r.session_id = CASE WHEN r.session_id IS NULL THEN $sess ELSE r.session_id END
                            """, {
                                "u_name": subject, "v_name": object,
                                "conf": confidence, "ts": ts,
                                "sess": session_id,
                            })
                        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as f_exc:
                            log_event('l2_semantic.ladybug_graph', 'DEBUG', 'Ladybug add_relation FALSIFIED table note: %s', f_exc)
                except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                    log_event('l2_semantic.ladybug_graph', 'ERROR', 'Ladybug add_relation error: %s', exc)
                    get_telemetry_sink().record_swallow("l2_semantic.ladybug_graph.add_relation", f"{subject}->{object}", exc)
                    raise LadybugWriteError(f"Ladybug add_relation failed: {exc}") from exc

            self.nx_graph.add_node(subject, type="entity")
            self.nx_graph.add_node(object, type="entity_or_value")
            prev = self.nx_graph.get_edge_data(subject, object, key=predicate) or {}
            prev_conf = prev.get("confidence")
            prev_ts = prev.get("timestamp")
            merged_conf = float(prev_conf) if isinstance(prev_conf, (int, float)) and prev_conf > confidence else confidence
            merged_ts = float(prev_ts) if isinstance(prev_ts, (int, float)) and prev_ts > ts else ts
            self.nx_graph.add_edge(
                subject,
                object,
                key=predicate,
                predicate=predicate,
                confidence=merged_conf,
                timestamp=merged_ts,
                session_id=session_id,
            )

    def add_relation(
        self,
        subject: str,
        predicate: str,
        obj_val: str = "",
        confidence: float = 1.0,
        timestamp: float | None = None,
        session_id: str | None = None,
        **kwargs: Any,
    ) -> None:
        """Synchronously adds a relation edge between subject and obj_val."""
        if not obj_val and "object" in kwargs:
            obj_val = kwargs.pop("object")
        _enforce_direct_graph_write_trap()
        return self._add_relation_internal(
            subject=subject,
            predicate=predicate,
            obj_val=obj_val,
            confidence=confidence,
            timestamp=timestamp,
            session_id=session_id,
        )

    # API:reserved
    def add_record_sync(self, record: MemoryRecord) -> bool:
        """Synchronous record addition."""
        sess_id = record.source_session_id or record.metadata.get("session_id")
        try:
            with self._graph_lock:
                self.add_relation(
                    record.effective_subject,
                    record.predicate,
                    str(record.object)[:80],
                    confidence=float(record.confidence),
                    timestamp=float(record.timestamp),
                    session_id=sess_id,
                )
            self.invalidate_ladybug_counts_cache()
            return True
        except InvariantViolation as iv:
            if getattr(iv, "name", None) == "direct_write_trap":
                raise
            log_event("l2_semantic.ladybug_graph", "DEBUG",
                      "[V164:PROJECTION_REJECTED] entity gate rejected record key=%r: %s",
                      getattr(record, "key", "?") or getattr(record, "subject", "?"),
                      iv)
            self.projection_rejected_count += 1
            return False
        except LadybugWriteError as lwe:
            log_event("l2_semantic.ladybug_graph", "ERROR",
                      "[V178:LADYBUG_WRITE_FAILED] Ladybug write failed for record key=%r: %s",
                      getattr(record, "key", "?") or getattr(record, "subject", "?"),
                      lwe)
            self.projection_rejected_count += 1
            return False


    def invalidate_ladybug_counts_cache(self) -> None:
        """V201: Invalidate cached LadybugDB node and edge counts on mutations."""
        with self._graph_lock:
            self._cached_ladybug_nodes = None
            self._cached_ladybug_edges = None
            self.hydrator._ladybug_stats_cache = None
            self.hydrator._ladybug_stats_cache_rev = None


    def get_ladybug_edge_count(self) -> int:
        """V201: Returns cached or queried total edge count from LadybugDB across all relation types."""
        with self._graph_lock:
            if self._cached_ladybug_edges is not None:
                return self._cached_ladybug_edges
            if self.conn is None:
                return self.nx_graph.number_of_edges() if self.nx_graph is not None else 0
            ladybug_cnt = 0
            try:
                res = self.conn.execute("MATCH ()-[r:RELATION]->() RETURN count(r)")
                if res.has_next():
                    ladybug_cnt += int(res.get_next()[0])
                res_c = self.conn.execute("MATCH ()-[r:CONTAINS]->() RETURN count(r)")
                if res_c.has_next():
                    ladybug_cnt += int(res_c.get_next()[0])
                res_s = self.conn.execute("MATCH ()-[r:SYNONYM]->() RETURN count(r)")
                if res_s.has_next():
                    ladybug_cnt += int(res_s.get_next()[0])
                self._cached_ladybug_edges = ladybug_cnt
                return ladybug_cnt
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                log_event("l2_semantic.ladybug_graph", "DEBUG", "get_ladybug_edge_count query error: %s", exc)
                return self.nx_graph.number_of_edges() if self.nx_graph is not None else 0

    def get_materialization_ratio(self) -> float:
        """V190/V201: Returns ladybug_total_edges / max(1, ram_edges) with cached counts. Must be >= 0.95."""
        with self._graph_lock:
            ram_cnt = self.nx_graph.number_of_edges() if self.nx_graph is not None else 0
            if ram_cnt == 0:
                return 1.0
            ladybug_cnt = self.get_ladybug_edge_count()
            ratio = float(ladybug_cnt) / float(max(1, ram_cnt))
            return round(min(1.0, max(0.0, ratio)), 4)

    def checkpoint(self) -> bool:
        """Executes explicit LadybugDB CHECKPOINT to flush WAL to disk without closing connection."""
        if self.conn is None:
            return False
        try:
            with self._graph_lock:
                self.conn.execute("CHECKPOINT")
            return True
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            log_event('l2_semantic.ladybug_graph', 'WARNING', 'LadybugGraphStore.checkpoint failed: %s', exc)
            return False

    def count_critical_paths(self) -> int:
        """Returns the count of unique CPoF bottleneck source nodes in the graph."""
        rev = self._graph_revision
        last_cnt = self._last_cpof_count
        if self._cached_cpof_cnt_sig == (rev, last_cnt):
            return int(self._cached_cpof_cnt_val)
        bottleneck_nodes: set[str] = set()
        with self._graph_lock:
            for u, _, d in self.nx_graph.edges(data=True):
                pred = str(d.get("predicate", "") or d.get("key", "")).lower()
                if pred == "cpof_bottleneck":
                    bottleneck_nodes.add(str(u))
            count = len(bottleneck_nodes)
            if count == 0 and last_cnt is not None:
                count = int(last_cnt)
            self._cached_cpof_cnt_sig = (rev, last_cnt)
            self._cached_cpof_cnt_val = count
        return count

    def get_cpof_severity(self) -> float:
        """Returns maximum CPoF severity in the graph."""
        rev = self._graph_revision
        last_sev = self._last_cpof_max_severity
        if self._cached_cpof_sev_sig == (rev, last_sev):
            return float(self._cached_cpof_sev_val)
        max_sev = 0.0
        with self._graph_lock:
            for _, _, d in self.nx_graph.edges(data=True):
                pred = str(d.get("predicate", "") or d.get("key", "")).lower()
                if pred == "cpof_bottleneck":
                    max_sev = max(max_sev, float(d.get("confidence", 0.0) or 0.0))
            for _, d in self.nx_graph.nodes(data=True):
                if "cpof_severity" in d:
                    max_sev = max(max_sev, float(d["cpof_severity"] or 0.0))
            if max_sev == 0.0 and last_sev is not None:
                max_sev = float(last_sev)
            if max_sev >= 0.98:
                max_sev = min(0.98, float(1.0 - math.exp(-1.5 * max_sev)))
            self._cached_cpof_sev_sig = (rev, last_sev)
            self._cached_cpof_sev_val = float(max_sev)
        return float(max_sev)

    def detect_cpof(self, node_id: str) -> float | None:
        """Detects CPoF severity for a given node if available."""
        with self._graph_lock:
            if node_id in self.nx_graph:
                nd = self.nx_graph.nodes[node_id]
                if "cpof_severity" in nd:
                    val = float(nd["cpof_severity"])
                    return min(0.98, float(1.0 - math.exp(-1.5 * val))) if val >= 0.98 else val
            for _, _v, d in self.nx_graph.out_edges(node_id, data=True):
                if str(d.get("predicate", "")).lower() == "cpof_bottleneck":
                    val = resolve_confidence(d.get("confidence"), default=0.5)
                    return min(0.98, float(1.0 - math.exp(-1.5 * val))) if val >= 0.98 else val
        return None

    def query(self, query: str, parameters: dict[str, Any] | None = None) -> list[Any]:  # Boundary I/O: Cypher parameter binding
        """Executes a Cypher query on the LadybugDB connection safely within graph lock."""
        with self._graph_lock:
            if self.conn is None:
                return []
            if parameters:
                q_res = self.conn.execute(query, parameters=parameters)
            else:
                q_res = self.conn.execute(query)
            out = []
            while q_res.has_next():
                out.append(q_res.get_next())
            return out

    query_graph = query

    def compute_topology_distance_matrix(self, max_nodes: int = 32) -> np.ndarray:
        """Computes normalized all-pairs shortest-path distance matrix (k <= max_nodes) for POT GW drift."""
        nxg = self.nx_graph
        if nxg is None or max_nodes < 2:
            return np.zeros((0, 0), dtype=np.float64)
        with self._graph_lock:
            deg: dict[str, int] = defaultdict(int)
            edge_pairs: list[tuple[str, str]] = []
            for u, v in nxg.edges():
                su, sv = str(u), str(v)
                deg[su] += 1
                deg[sv] += 1
                if su != sv:
                    edge_pairs.append((su, sv))
            for u in nxg.nodes:
                su = str(u)
                if su not in deg:
                    deg[su] = 0
            if len(deg) < 2:
                return np.zeros((0, 0), dtype=np.float64)
            ranked = sorted(deg.keys(), key=lambda name: (-deg[name], name))[: int(max_nodes)]
            idx_map = {name: i for i, name in enumerate(ranked)}
            undir = rx.PyGraph()
            undir.add_nodes_from(range(len(ranked)))
            seen_e: set[tuple[int, int]] = set()
            for su, sv in edge_pairs:
                iu = idx_map.get(su)
                iv = idx_map.get(sv)
                if iu is not None and iv is not None and iu != iv:
                    pair = (iu, iv) if iu < iv else (iv, iu)
                    if pair not in seen_e:
                        seen_e.add(pair)
                        undir.add_edge(iu, iv, None)
        k = undir.num_nodes()
        if k < 2:
            return np.zeros((0, 0), dtype=np.float64)
        dists = rx.all_pairs_dijkstra_path_lengths(undir, lambda _e: 1.0)
        max_finite = 1.0
        for u_idx, nbrs in dists.items():
            for v_idx, dist in nbrs.items():
                if u_idx != v_idx and float(dist) > max_finite:
                    max_finite = float(dist)
        disconn_dist = max_finite + 1.0
        mat = np.full((k, k), disconn_dist, dtype=np.float64)
        np.fill_diagonal(mat, 0.0)
        for u_idx, nbrs in dists.items():
            for v_idx, dist in nbrs.items():
                if u_idx != v_idx:
                    val = float(dist)
                    mat[u_idx, v_idx] = val
                    mat[v_idx, u_idx] = val
        return mat

    def close(self) -> dict[str, str | bool | int | None]:
        """Zamyka bazę grafową LadybugDB bezpiecznie przez safe_close_graph_db (F-78)."""
        with self._graph_lock:
            pool_bytes = int(self.buffer_pool_size or 0)
            report = safe_close_graph_db(self.db, self.conn)
            report["pool_bytes"] = pool_bytes
            self.conn = None
            self.db = None
            self.last_close_report = report
            if self._temp_dir and os.path.exists(self._temp_dir):
                shutil.rmtree(self._temp_dir, ignore_errors=True)
                self._temp_dir = None
        close_summary = " ".join(
            f"{k}={str(v).lower() if isinstance(v, bool) else v}"
            for k, v in report.items()
            if v is not None
        )
        if not self._in_finalizer:
            if report.get("db_closed") or report.get("reason") not in (None, "no_connection"):
                log_event("l2_semantic.ladybug_graph", "INFO", "LadybugGraphStore.close: %s", close_summary)
            else:
                log_event("l2_semantic.ladybug_graph", "DEBUG", "LadybugGraphStore.close (noop): %s", close_summary)
        return report

    def __del__(self) -> None:
        # Finalizer runs on whatever thread triggers GC; emitting telemetry here can
        # re-enter the Arrow ring lock already held by that same thread (WAL flush ->
        # slice_window -> GC -> __del__ -> log_event -> record_typed_event) and wedge
        # the process forever. Suppress ring emission for the finalizer path only.
        self._in_finalizer = True
        try:
            self.close()
        finally:
            self._in_finalizer = False

LadybugCausalGraph = LadybugGraphStore


