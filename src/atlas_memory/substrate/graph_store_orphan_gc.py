"""Ring 2 (substrate) graph_storeorphan_gc: LadybugOrphanGC — orphan sweep and coverage metrics."""
from __future__ import annotations

import contextlib
import math
import sqlite3
from collections import defaultdict
from typing import Any

from atlas_memory.spec.models import MISSING_CONFIDENCE_DEFAULT, resolve_confidence
from atlas_memory.spec.protocols import emit_log_event as log_event
from atlas_memory.spec.text import (
    is_valid_graph_entity,
)
from atlas_memory.substrate.graph_store_core import _SYNTHETIC_NODE_NAME_RE


class LadybugOrphanGC:
    """Class providing physical edge removal, orphan garbage collection, and boot sanation for LadybugDB & RAM graph."""

    def __init__(self, store: Any = None) -> None:
        self._store = store
        self._ladybug_txn_depth: int = 0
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

    @staticmethod
    def _drain(result: Any) -> list[list[Any]]:
        """Wyczerpuje kursor LadybugDB do końca (uchwycony wiersz potrafi trzymać bufor)."""
        rows: list[list[Any]] = []
        while result.has_next():
            rows.append(list(result.get_next()))
        return rows

    def purge_invalid_entities_on_boot(self) -> int:
        """Purges invalid entities, blind ver:* nodes, and dangling prose >64 chars from LadybugDB disk and RAM (F-70)."""
        if self.conn is None:
            return 0
        purged_cnt = 0
        try:
            res = self.conn.execute("MATCH (e:Entity) RETURN e.name")
            bad_names: list[str] = []
            while res.has_next():
                row = res.get_next()
                if row and row[0]:
                    nm = str(row[0])
                    if nm.startswith(("ver:", "test:", "bench:", "probe:")) or bool(_SYNTHETIC_NODE_NAME_RE.match(nm)) or len(nm) > 64 or not is_valid_graph_entity(nm):
                        bad_names.append(nm)
            for name in bad_names:
                try:
                    self.conn.execute("MATCH (e:Entity {name: $name}) DETACH DELETE e", {"name": name})
                    purged_cnt += 1
                    nx_graph = self.nx_graph
                    if nx_graph is not None and name in nx_graph:
                        with (self._graph_lock if self._graph_lock is not None else contextlib.nullcontext()):
                            nx_graph.remove_node(name)
                except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as e:
                    log_event("l2_semantic.ladybug", "DEBUG", "Failed purging bad entity %s: %s", name, e)
            if purged_cnt > 0:
                try:
                    self.conn.execute("CHECKPOINT")
                except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as _chk_exc:
                    log_event("l2_semantic.ladybug", "DEBUG", "CHECKPOINT note: %s", _chk_exc)
                log_event(
                    "l2_semantic.ladybug",
                    "INFO",
                    "[GRAPH:PURGE] Purged %d invalid/ver:*/prose Entity nodes on boot",
                    purged_cnt,
                )
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            log_event("l2_semantic.ladybug", "DEBUG", "purge_invalid_entities_on_boot note: %s", exc)
        return purged_cnt

    def _delete_relation_on_disk(self, subject: str, predicate: str, object_: str) -> bool:
        """Kasuje relację w LadybugDB parametryzowanym Cypherem. Zwraca True, gdy usunięto cokolwiek na dysku."""
        if self.conn is None:
            log_event(
                "l2_semantic.ladybug",
                "DEBUG",
                "remove_edge: LadybugDB niedostępne — relacja (",
                fields={"subject": subject, "predicate": predicate, "object": object_},
            )
            return False
        try:
            res = self.conn.execute(
                """
                MATCH (a:Entity {name: $subject})-[r:RELATION]->(b:Entity {name: $object})
                WHERE r.predicate = $predicate
                DELETE r
                RETURN count(r) AS c
                """,
                {"subject": subject, "object": object_, "predicate": predicate},
            )
            deleted = int(res.get_next()[0]) if res.has_next() else 0
            return deleted > 0
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            log_event("l2_semantic.ladybug", "WARNING", "LadybugDB remove_edge (disk) error: %s", exc)
            return False


    def remove_edge_sync(self, subject: str, predicate: str, object_: str) -> bool:
        """Synchronously removes relation from nx_graph and LadybugDB on disk (for transactional rollback)."""
        with self._graph_lock:
            removed_nx = False
            if self.nx_graph.has_edge(subject, object_, key=predicate):
                self.nx_graph.remove_edge(subject, object_, key=predicate)
                removed_nx = True
            elif self.nx_graph.has_edge(subject, object_):
                edge_data = self.nx_graph.get_edge_data(subject, object_) or {}
                if edge_data.get("predicate") == predicate:
                    self.nx_graph.remove_edge(subject, object_)
                    removed_nx = True

            removed_disk = self._delete_relation_on_disk(subject, predicate, object_)
            if self._store is not None and hasattr(self._store, "invalidate_ladybug_counts_cache"):
                self._store.invalidate_ladybug_counts_cache()
            return bool(removed_nx or removed_disk)

    async def remove_edge(self, subject: str, predicate: str, object_: str) -> bool:
        """Usuwa relację z nx_graph (po kluczu predykatu) ORAZ z LadybugDB."""
        async with self._lock:
            return self.remove_edge_sync(subject, predicate, object_)

    def _collect_and_remove_nx_edges(self, sub: str, alt_pid: str) -> tuple[int, bool]:
        if self.nx_graph is None:
            return 0, False
        rel_triples: list[tuple[str, str, str]] = []
        other_edges: list[tuple[str, str, Any]] = []
        for target_node in (sub, alt_pid):
            if target_node in self.nx_graph:
                for u, v, k, d in list(self.nx_graph.out_edges(target_node, keys=True, data=True)):
                    pred = str((d or {}).get("predicate") or k or "")
                    if pred not in ("CONTAINS", "SYNONYM") and u == sub:
                        rel_triples.append((str(u), pred, str(v)))
                    else:
                        other_edges.append((str(u), str(v), k))
                for u, v, k, d in list(self.nx_graph.in_edges(target_node, keys=True, data=True)):
                    pred = str((d or {}).get("predicate") or k or "")
                    if pred not in ("CONTAINS", "SYNONYM") and v == sub:
                        rel_triples.append((str(u), pred, str(v)))
                    else:
                        other_edges.append((str(u), str(v), k))
        removed = 0
        seen_triples: set[tuple[str, str, str]] = set()
        for u_s, pred_s, v_s in rel_triples:
            if (u_s, pred_s, v_s) in seen_triples:
                continue
            seen_triples.add((u_s, pred_s, v_s))
            if self.remove_edge_sync(u_s, pred_s, v_s):
                removed += 1
        for u_o, v_o, k_o in other_edges:
            if self.nx_graph.has_edge(u_o, v_o, key=k_o):
                self.nx_graph.remove_edge(u_o, v_o, key=k_o)
                removed += 1
        for p_cand in (sub, alt_pid):
            if p_cand in self.nx_graph and self.nx_graph.nodes[p_cand].get("type") == "passage":
                self.nx_graph.remove_node(p_cand)
        for orphan in [
            n
            for n, deg in dict(self.nx_graph.degree()).items()
            if deg == 0
            or (
                self.nx_graph.nodes[n].get("type") == "passage"
                and not any(ed and ed.get("predicate") == "CONTAINS" for _, _, ed in self.nx_graph.edges(n, data=True))
            )
        ]:
            self.nx_graph.remove_node(orphan)
        return removed, bool(seen_triples)

    def _remove_subject_edges_disk(self, sub: str, alt_pid: str, has_triples: bool) -> int:
        if self.conn is None:
            return 0
        disk_removed = 0
        queries = (
            "MATCH (a:Entity {name: $sub})-[r:RELATION]->() DELETE r RETURN count(r)",
            "MATCH ()-[r:RELATION]->(b:Entity {name: $sub}) DELETE r RETURN count(r)",
            "MATCH (a:Entity {name: $sub})-[r:SYNONYM]->() DELETE r RETURN count(r)",
            "MATCH ()-[r:SYNONYM]->(b:Entity {name: $sub}) DELETE r RETURN count(r)",
            "MATCH ()-[r:CONTAINS]->(e:Entity {name: $sub}) DELETE r RETURN count(r)",
        )
        for cypher_q in queries:
            try:
                res = self.conn.execute(cypher_q, {"sub": sub})
                if res.has_next():
                    c_disk = int(res.get_next()[0] or 0)
                    if c_disk > 0 and not has_triples:
                        disk_removed += c_disk
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                log_event("l2_semantic.ladybug", "DEBUG", "LadybugDB remove_subject_edges_sync query note: %s", exc)
        for cleanup_q, params in (
            ("MATCH (p:Passage) WHERE p.passage_id = $sub OR p.passage_id = $alt OR p.source_key = $sub DETACH DELETE p", {"sub": sub, "alt": alt_pid}),
            ("MATCH (p:Passage) WHERE NOT (p)-[:CONTAINS]->() DETACH DELETE p", {}),
            ("MATCH (e:Entity {name: $sub}) WHERE NOT (e)-[:RELATION]-() AND NOT ()-[:CONTAINS]->(e) AND NOT (e)-[:SYNONYM]-() DETACH DELETE e", {"sub": sub}),
            ("MATCH (e:Entity) WHERE NOT (e)-[:RELATION]-() AND NOT ()-[:CONTAINS]->(e) AND NOT (e)-[:SYNONYM]-() DELETE e", {}),
        ):
            try:
                self.conn.execute(cleanup_q, params)
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                log_event("l2_semantic.ladybug", "DEBUG", "Ladybug remove_subject_edges_sync cleanup note: %s", exc)
        return disk_removed

    def remove_subject_edges_sync(self, subject: str) -> int:
        """Physically removes all incident edges and Dual-Node passages for `subject` in RAM and LadybugDB disk."""
        sub = str(subject or "").strip()
        if not sub:
            return 0
        if self._store is not None:
            if hasattr(self._store, "invalidate_ladybug_counts_cache"):
                self._store.invalidate_ladybug_counts_cache()
            if hasattr(self._store, "bump_revision"):
                self._store.bump_revision()
        alt_pid = sub if sub.startswith("passage:") else f"passage:{sub}"
        with self._graph_lock:
            ram_removed, has_triples = self._collect_and_remove_nx_edges(sub, alt_pid)
            disk_removed = self._remove_subject_edges_disk(sub, alt_pid, has_triples)
        return ram_removed + disk_removed


    def _collect_and_delete_orphans_on_disk(self) -> list[str]:
        """Collects and deletes orphaned Entity nodes using LadybugDB as oracle."""
        if self.conn is None:
            return []
        try:
            result = self.conn.execute(
                "MATCH (e:Entity) WHERE NOT (e)-[:RELATION]-() AND NOT ()-[:CONTAINS]->(e) AND NOT (e)-[:SYNONYM]-() RETURN e.name"
            )
            orphans = [str(row[0]) for row in self._drain(result) if row and row[0] is not None]
            if not orphans:
                return []

            deleted: list[str] = []
            try:
                batch_res = self.conn.execute(
                    "UNWIND $names AS nm "
                    "MATCH (e:Entity {name: nm}) "
                    "WHERE NOT (e)-[:RELATION]-() AND NOT ()-[:CONTAINS]->(e) AND NOT (e)-[:SYNONYM]-() "
                    "DETACH DELETE e RETURN nm",
                    {"names": orphans},
                )
                batch_deleted = [str(row[0]) for row in self._drain(batch_res) if row and row[0] is not None]
                if len(batch_deleted) == len(orphans):
                    return batch_deleted
                log_event(
                    "l2_semantic.ladybug",
                    "WARNING",
                    "LadybugDB: batch GC zwrócił",
                    fields={"batch_deleted": len(batch_deleted), "orphans_input": len(orphans)},
                )
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                exc_str = str(exc)
                if "has connected edges" in exc_str:
                    log_event(
                        "l2_semantic.ladybug",
                        "DEBUG",
                        "LadybugDB: batch GC napotkał wstrzyknięcie współbieżnej krawędzi (%s) — izolacja per-node",
                        exc_str,
                    )
                else:
                    log_event(
                        "l2_semantic.ladybug",
                        "WARNING",
                        "LadybugDB: batch GC nieudany (TOCTOU? krawędź wstrzyknięta): %s — fallback per-node V111",
                        exc,
                    )

            for name in orphans:
                try:
                    chk = self.conn.execute(
                        "MATCH (e:Entity {name: $name})-[r]-() RETURN count(r)",
                        {"name": name},
                    )
                    edge_count = sum(int(row[0]) for row in self._drain(chk) if row and row[0] is not None)
                except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
  # pragma: no cover
                    log_event(
                        "l2_semantic.ladybug",
                        "WARNING",
                        "LadybugDB: re-check krawędzi sieroty '",
                        fields={"kùzu_re_check_krawędzi_sieroty": name, "nieudany": exc},
                    )
                    continue
                if edge_count > 0:
                    log_event(
                        "l2_semantic.ladybug",
                        "DEBUG",
                        "LadybugDB: skipped_non_orphan '",
                        fields={"entity": name, "edge_count": edge_count},
                    )
                    continue
                try:
                    res = self.conn.execute(
                        "MATCH (e:Entity {name: $name}) WHERE NOT (e)-[:RELATION]-() AND NOT ()-[:CONTAINS]->(e) AND NOT (e)-[:SYNONYM]-() DETACH DELETE e",
                        {"name": name},
                    )
                    self._drain(res)
                except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
  # pragma: no cover
                    log_event(
                        "l2_semantic.ladybug",
                        "WARNING",
                        "LadybugDB: kasowanie sieroty '",
                        fields={"kùzu_kasowanie_sieroty": name, "nieudane_toctou_krawędź_wstrzyknięta": exc},
                    )
                    continue
                deleted.append(name)
            return deleted
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
  # pragma: no cover
            log_event("l2_semantic.ladybug", "WARNING", "LadybugDB: kolekcja/kasowanie sierot na dysku nieudane: %s", exc)
            return []

    async def garbage_collect_orphans(self) -> int:
        """Czyści sieroty po orte LadybugDB, nie po stopniu w NetworkX."""
        async with self._lock:
            with self._graph_lock:
                if self.conn is None:
                    orphans = [node for node, degree in dict(self.nx_graph.degree()).items() if degree == 0]
                    for orphan in orphans:
                        self.nx_graph.remove_node(orphan)
                    return len(orphans)

                # Fuse: honour both the GC-local flag and the hydrator's own flag
                # (the hydrator is the component that actually detects a partial load).
                hydration_partial = bool(
                    self._hydration_partial
                    or (self._store is not None and self._store.hydrator._hydration_partial)
                )
                if hydration_partial:
                    log_event(
                        "l2_semantic.ladybug",
                        "WARNING",
                        "GC sierot WSTRZYMANE: hydracja RAM była częściowa (partial=True) — "
                        "pomijam czyszczenie w tym cyklu snu",
                    )
                    return 0

                deleted = self._collect_and_delete_orphans_on_disk()
                for orphan in deleted:
                    if orphan in self.nx_graph:
                        self.nx_graph.remove_node(orphan)
                if deleted:
                    log_event(
                        "l2_semantic.ladybug",
                        "INFO",
                        "GC sierot (LadybugDB oracle): skasowano %d węzłów bez krawędzi",
                        len(deleted),
                    )
                return len(deleted)

    def reconcile_graph_drift_sync(self) -> dict[str, int]:
        """V227 (F-82 Zero Drift): Reconciles LadybugDB disk tables with RA"""
        report = {
            "redundant_contains_deleted": 0, "redundant_synonyms_deleted": 0,
            "duplicate_relations_deleted": 0, "duplicate_synonyms_deleted": 0,
            "checkpoint_ok": False,
        }
        if self.conn is None:
            return report

        with (self._graph_lock if self._graph_lock is not None else contextlib.nullcontext()):
            try:
                # 1. Clean redundant CONTAINS & SYNONYM from generic RELATION table
                res_cont = self.conn.execute(
                    "MATCH ()-[r:RELATION]->() WHERE r.predicate = 'CONTAINS' DELETE r RETURN count(r)"
                )
                if res_cont.has_next():
                    report["redundant_contains_deleted"] = int(res_cont.get_next()[0] or 0)

                res_syn = self.conn.execute(
                    "MATCH ()-[r:RELATION]->() WHERE r.predicate = 'SYNONYM' DELETE r RETURN count(r)"
                )
                if res_syn.has_next():
                    report["redundant_synonyms_deleted"] = int(res_syn.get_next()[0] or 0)

                # 2. Deduplicate multi-instance RELATION edges
                res_rel = self.conn.execute(
                    "MATCH (a)-[r:RELATION]->(b) RETURN a.name, b.name, r.predicate, r.confidence, r.timestamp, r.session_id, r.lag"
                )
                rel_tbl = res_rel.get_as_arrow()
                grouped_rel = defaultdict(list)
                if rel_tbl.num_rows > 0:
                    for a, b, pred, conf, ts, sess, lag in zip(
                        rel_tbl.column("a.name").to_numpy(zero_copy_only=False),
                        rel_tbl.column("b.name").to_numpy(zero_copy_only=False),
                        rel_tbl.column("r.predicate").to_numpy(zero_copy_only=False),
                        rel_tbl.column("r.confidence").to_numpy(zero_copy_only=False),
                        rel_tbl.column("r.timestamp").to_numpy(zero_copy_only=False),
                        rel_tbl.column("r.session_id").to_numpy(zero_copy_only=False),
                        rel_tbl.column("r.lag").to_numpy(zero_copy_only=False),
                        strict=False,
                    ):
                        grouped_rel[(str(a), str(b), str(pred))].append((conf, ts, sess, lag))

                dup_rel_cnt = 0
                for (a, b, pred), items in grouped_rel.items():
                    if len(items) > 1:
                        dup_rel_cnt += len(items) - 1
                        self.conn.execute(
                            "MATCH (a)-[r:RELATION]->(b) WHERE a.name = $a AND b.name = $b AND r.predicate = $pred DELETE r",
                            {"a": a, "b": b, "pred": pred},
                        )
                        best_conf = max(
                            resolve_confidence(None if (x[0] is not None and not math.isfinite(float(x[0]))) else x[0], default=MISSING_CONFIDENCE_DEFAULT)
                            for x in items
                        )
                        best_ts = max(float(x[1]) if x[1] is not None and math.isfinite(float(x[1])) else 0.0 for x in items)
                        best_sess = next((str(x[2]) for x in items if x[2] is not None and str(x[2]) != "None"), None)
                        best_lag = max(int(x[3]) if x[3] is not None and math.isfinite(float(x[3])) else 0 for x in items)
                        self.conn.execute(
                            "MATCH (a), (b) WHERE a.name = $a AND b.name = $b "
                            "CREATE (a)-[r:RELATION {predicate: $pred, confidence: $conf, timestamp: $ts, "
                            "session_id: $sess, lag: $lag}]->(b)",
                            {"a": a, "b": b, "pred": pred, "conf": best_conf, "ts": best_ts, "sess": best_sess, "lag": best_lag},
                        )
                report["duplicate_relations_deleted"] = dup_rel_cnt

                # 3. Deduplicate SYNONYM edges
                res_syn_all = self.conn.execute(
                    "MATCH (a)-[s:SYNONYM]->(b) RETURN a.name, b.name, s.sim"
                )
                syn_tbl = res_syn_all.get_as_arrow()
                grouped_syn = defaultdict(list)
                if syn_tbl.num_rows > 0:
                    for a, b, sim in zip(
                        syn_tbl.column("a.name").to_numpy(zero_copy_only=False),
                        syn_tbl.column("b.name").to_numpy(zero_copy_only=False),
                        syn_tbl.column("s.sim").to_numpy(zero_copy_only=False),
                        strict=False,
                    ):
                        grouped_syn[(str(a), str(b))].append(sim)

                dup_syn_cnt = 0
                for (a, b), items in grouped_syn.items():
                    if len(items) > 1:
                        dup_syn_cnt += len(items) - 1
                        self.conn.execute(
                            "MATCH (a)-[s:SYNONYM]->(b) WHERE a.name = $a AND b.name = $b DELETE s",
                            {"a": a, "b": b},
                        )
                        best_sim = max(float(x) if x is not None and math.isfinite(float(x)) else 0.85 for x in items)
                        self.conn.execute(
                            "MATCH (a), (b) WHERE a.name = $a AND b.name = $b "
                            "CREATE (a)-[s:SYNONYM {sim: $sim}]->(b)",
                            {"a": a, "b": b, "sim": best_sim},
                        )
                report["duplicate_synonyms_deleted"] = dup_syn_cnt

                # 3b. Deduplicate CONTAINS edges (Passage -> Entity), preserving weight/session_id
                res_cont_all = self.conn.execute(
                    "MATCH (p:Passage)-[c:CONTAINS]->(e:Entity) RETURN p.passage_id, e.name, c.weight, c.session_id"
                )
                cont_tbl = res_cont_all.get_as_arrow()
                grouped_cont: dict[tuple[str, str], list[tuple[Any, Any]]] = defaultdict(list)
                if cont_tbl.num_rows > 0 and all(c in cont_tbl.column_names for c in ("p.passage_id", "e.name", "c.weight", "c.session_id")):
                    for p_id, e_name, weight, sess_c in zip(
                        cont_tbl.column("p.passage_id").to_numpy(zero_copy_only=False),
                        cont_tbl.column("e.name").to_numpy(zero_copy_only=False),
                        cont_tbl.column("c.weight").to_numpy(zero_copy_only=False),
                        cont_tbl.column("c.session_id").to_numpy(zero_copy_only=False),
                        strict=False,
                    ):
                        grouped_cont[(str(p_id), str(e_name))].append((weight, sess_c))
                dup_cont_cnt = 0
                for (p_id, e_name), items_c in grouped_cont.items():
                    if len(items_c) > 1:
                        dup_cont_cnt += len(items_c) - 1
                        self.conn.execute(
                            "MATCH (p:Passage)-[c:CONTAINS]->(e:Entity) WHERE p.passage_id = $p AND e.name = $e DELETE c",
                            {"p": p_id, "e": e_name},
                        )
                        weights = [float(w) for w, _s in items_c if w is not None and math.isfinite(float(w))]
                        best_w = max(weights) if weights else None
                        best_sess_c = next((str(s) for _w, s in items_c if s is not None and str(s) != "None"), None)
                        self.conn.execute(
                            "MATCH (p:Passage), (e:Entity) WHERE p.passage_id = $p AND e.name = $e "
                            "CREATE (p)-[c:CONTAINS {weight: $w, session_id: $sess}]->(e)",
                            {"p": p_id, "e": e_name, "w": best_w, "sess": best_sess_c},
                        )
                report["duplicate_contains_deleted"] = dup_cont_cnt

                # 4. Truncate WAL via CHECKPOINT
                try:
                    self.conn.execute("CHECKPOINT")
                    report["checkpoint_ok"] = True
                except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as chk_err:
                    log_event("l2_semantic.ladybug", "DEBUG", "reconcile CHECKPOINT note: %s", chk_err)

                # 5. Invalidate caches
                if self._store is not None and hasattr(self._store, "invalidate_ladybug_counts_cache"):
                    self._store.invalidate_ladybug_counts_cache()
                if self._store is not None:
                    self._store._ladybug_stats_cache = None
                    self._store._ladybug_stats_cache_rev = None

                reconcile_summary = " ".join(
                    [
                        f"redundant_contains={int(report.get('redundant_contains_deleted', 0))}",
                        f"redundant_synonyms={int(report.get('redundant_synonyms_deleted', 0))}",
                        f"duplicate_relations={int(report.get('duplicate_relations_deleted', 0))}",
                        f"duplicate_synonyms={int(report.get('duplicate_synonyms_deleted', 0))}",
                        f"duplicate_contains={int(report.get('duplicate_contains_deleted', 0))}",
                        f"checkpoint_ok={str(bool(report.get('checkpoint_ok', False))).lower()}",
                    ]
                )
                log_event(
                    "l2_semantic.ladybug",
                    "INFO",
                    "[GRAPH:RECONCILE] Zero-Drift reconciliation complete: %s",
                    reconcile_summary,
                )
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                log_event("l2_semantic.ladybug", "WARNING", "reconcile_graph_drift_sync error: %s", exc)
        return report

