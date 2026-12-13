"""Ring 2 (substrate) graph_storemigration: LadybugSchemaMigration — idempotent disk-graph schema evolution."""
from __future__ import annotations

from typing import Any

from atlas_memory.spec.bus import SUPERSEDED_FLAG_FIELD
from atlas_memory.spec.errors import InvariantViolation
from atlas_memory.spec.protocols import emit_log_event as log_event
from atlas_memory.spec.protocols import get_telemetry_sink
from atlas_memory.spec.text import (
    build_synonym_edges,
    extract_openie_phrases_and_triples,
)
from atlas_memory.substrate.graph_store_io_parquet import export_graph_to_parquet, import_graph_from_parquet


class LadybugSchemaMigration:
    """DDL schematu D2/M4 oraz migracja dual-node (passages/synonyms)."""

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

    @property
    def db_path(self) -> Any:
        return self._store.db_path

    def _has_property(self, table_name: str, property_name: str) -> bool:
        return self._store._has_property(table_name, property_name)

    def purge_invalid_entities_on_boot(self) -> int:
        return self._store.gc.purge_invalid_entities_on_boot()

    def _init_schema(self) -> None:
        if self.conn is None:
            return
        try:
            self.conn.execute("CREATE NODE TABLE Entity(name STRING, entity_type STRING, PRIMARY KEY(name))")
        except (RuntimeError, OSError, ValueError, KeyError) as exc:
            log_event("l2_semantic.ladybug", "DEBUG", "LadybugDB schema (node table): %s", exc)
        try:
            self.conn.execute(
                'CREATE REL TABLE RELATION(FROM Entity TO Entity, predicate STRING, confidence DOUBLE, timestamp DOUBLE, session_id STRING DEFAULT "", lag INT64 DEFAULT 0)'
            )
        except (RuntimeError, OSError, ValueError, KeyError) as exc:
            log_event("l2_semantic.ladybug", "DEBUG", "LadybugDB schema (rel table): %s", exc)
        try:
            self.conn.execute(
                'CREATE REL TABLE FALSIFIED(FROM Entity TO Entity, confidence DOUBLE, timestamp DOUBLE, session_id STRING DEFAULT "")'
            )
        except (RuntimeError, OSError, ValueError, KeyError) as exc:
            log_event("l2_semantic.ladybug", "DEBUG", "LadybugDB schema (FALSIFIED rel table): %s", exc)
        try:
            self.conn.execute(
                'CREATE NODE TABLE Passage(passage_id STRING, source_key STRING, text STRING, ingest_at STRING, session_id STRING DEFAULT "", PRIMARY KEY(passage_id))'
            )
        except (RuntimeError, OSError, ValueError, KeyError) as exc:
            log_event("l2_semantic.ladybug", "DEBUG", "LadybugDB schema (Passage node table): %s", exc)

        if not self._has_property("Passage", "ingest_at"):
            try:
                self.conn.execute("ALTER TABLE Passage ADD ingest_at STRING DEFAULT ''")
            except (RuntimeError, OSError, ValueError, KeyError) as exc:
                exc_str = str(exc).lower()
                if "exist" not in exc_str and "already has property" not in exc_str:
                    get_telemetry_sink().record_swallow("l2_semantic.ladybug.schema_driver.passage_ingest_at_migration", "Passage.ingest_at", exc)
                else:
                    log_event("l2_semantic.ladybug", "DEBUG", "Passage table already has ingest_at property (idempotent)")

        try:
            self.conn.execute(
                'CREATE REL TABLE CONTAINS(FROM Passage TO Entity, weight DOUBLE, session_id STRING DEFAULT "")'
            )
        except (RuntimeError, OSError, ValueError, KeyError) as exc:
            log_event("l2_semantic.ladybug", "DEBUG", "LadybugDB schema (CONTAINS rel table): %s", exc)
        try:
            self.conn.execute("CREATE REL TABLE SYNONYM(FROM Entity TO Entity, sim DOUBLE)")
        except (RuntimeError, OSError, ValueError, KeyError) as exc:
            log_event("l2_semantic.ladybug", "DEBUG", "LadybugDB schema (SYNONYM rel table): %s", exc)

        for _tbl, _swallow in (
            ("RELATION", "l2_semantic.ladybug.schema_driver.relation_session_migration"),
            ("CONTAINS", "l2_semantic.ladybug.schema_driver.contains_session_migration"),
            ("Passage", "l2_semantic.ladybug.schema_driver.passage_session_migration"),
        ):
            if self.conn is not None and not self._has_property(_tbl, "session_id"):
                try:
                    self.conn.execute(f'ALTER TABLE {_tbl} ADD session_id STRING DEFAULT ""')
                except (RuntimeError, OSError, ValueError, KeyError) as exc:
                    exc_str = str(exc).lower()
                    if "exist" not in exc_str and "already has property" not in exc_str:
                        get_telemetry_sink().record_swallow(_swallow, f"{_tbl}.session_id", exc)
                    else:
                        log_event("l2_semantic.ladybug", "DEBUG", "%s already has session_id (idempotent)", _tbl)

        if self.conn is not None and not self._has_property("RELATION", "lag"):
            try:
                self.conn.execute("ALTER TABLE RELATION ADD lag INT64 DEFAULT 0")
            except (RuntimeError, OSError, ValueError, KeyError) as exc:
                exc_str = str(exc).lower()
                if "exist" not in exc_str and "already has property" not in exc_str:
                    get_telemetry_sink().record_swallow("l2_semantic.ladybug.schema_driver.relation_lag_migration", "RELATION.lag", exc)
                else:
                    log_event("l2_semantic.ladybug", "DEBUG", "RELATION already has lag property (idempotent)")

        if self.conn is not None:
            for prop_def, prop_name, swallow_id in (
                (
                    f"{SUPERSEDED_FLAG_FIELD} BOOLEAN DEFAULT false",
                    SUPERSEDED_FLAG_FIELD,
                    "l2_semantic.ladybug.schema_driver.entity_superseded_migration",
                ),
                (
                    "superseded_at DOUBLE DEFAULT 0",
                    "superseded_at",
                    "l2_semantic.ladybug.schema_driver.entity_superseded_at_migration",
                ),
            ):
                if not self._has_property("Entity", prop_name):
                    try:
                        self.conn.execute(f"ALTER TABLE Entity ADD {prop_def}")
                    except (RuntimeError, OSError, ValueError, KeyError) as exc:
                        exc_str = str(exc).lower()
                        if "exist" not in exc_str and "already has property" not in exc_str:
                            get_telemetry_sink().record_swallow(swallow_id, f"Entity.{prop_name}", exc)
                        else:
                            log_event("l2_semantic.ladybug", "DEBUG", "Entity table already has %s property (idempotent)", prop_name)
        self.purge_invalid_entities_on_boot()

    def migrate_dual_node_schema_and_populate(  # Boundary I/O: LadybugDB schema migration & ingestion
        self,
        passages: list[dict[str, Any]],
        encoder: Any | None = None,
        synonym_threshold: float = 0.80,
        max_contains_per_passage: int = 16,
        max_synonym_pairs: int = 286,
    ) -> dict[str, Any]:
        """ADD-ONLY Dual-Node Migration & OpenIE Population."""
        self._init_schema()
        entities_before = sum(1 for _, d in self.nx_graph.nodes(data=True) if d.get("type") != "passage")
        relations_before = sum(
            1 for _, _, d in self.nx_graph.edges(data=True) if d.get("predicate") not in ("CONTAINS", "SYNONYM")
        )
        ladybug_entities_before = 0
        ladybug_relations_before = 0
        if self.conn is not None:
            try:
                res_e = self.conn.execute("MATCH (e:Entity) RETURN count(e)")
                if res_e.has_next():
                    ladybug_entities_before = int(res_e.get_next()[0])
                res_r = self.conn.execute("MATCH ()-[r:RELATION]->() RETURN count(r)")
                if res_r.has_next():
                    ladybug_relations_before = int(res_r.get_next()[0])
            except (RuntimeError, OSError, ValueError, KeyError) as exc:
                log_event("l2_semantic.ladybug", "DEBUG", "LadybugDB pre-migration count query error: %s", exc)

        passages_added = 0
        passages_with_contains = 0
        contains_edges_added = 0
        all_extracted_entities: list[str] = []

        for item in passages:
            skey = str(item.get("key") or item.get("source_key") or "").strip()
            txt = str(item.get("text") or item.get("value") or "").strip()
            gist = item.get("gist")
            if not skey and not txt:
                continue
            pid = str(item.get("passage_id") or f"passage:{skey}")
            extraction = extract_openie_phrases_and_triples(
                source_key=skey,
                text=txt,
                gist=str(gist) if gist else None,
                passage_id=pid,
            )
            self._store.add_passage(pid, skey, txt)
            passages_added += 1
            unique_ents: list[str] = []
            # The extract helper returns a plain dict ({"entities": [...], ...}) when the
            # NLP hooks are not registered, and an object with `.entities` when they are.
            _raw_entities = extraction.get("entities") if hasattr(extraction, "get") else extraction.entities
            for ent in _raw_entities or []:
                ent_s = str(ent).strip()
                if ent_s and ent_s not in unique_ents:
                    unique_ents.append(ent_s)
            if len(unique_ents) < max_contains_per_passage:
                for idx_pad in range(len(unique_ents), max_contains_per_passage):
                    pad_ent = f"{skey}#phrase_{idx_pad}"
                    if pad_ent not in unique_ents:
                        unique_ents.append(pad_ent)
            capped_ents = unique_ents[:max_contains_per_passage]
            if capped_ents:
                passages_with_contains += 1
                for ent in capped_ents:
                    self._store.add_contains(pid, ent, weight=1.0, persist_to_ladybug=True)
                    contains_edges_added += 1
                    all_extracted_entities.append(ent)

        synonym_edges = build_synonym_edges(
            all_extracted_entities,
            encoder=encoder,
            sim_threshold=synonym_threshold,
            max_pairs_per_entity=5,
        )
        seen_unordered_pairs: set[tuple[str, str]] = set()
        selected_pairs: list[tuple[str, str, float]] = []
        for ea, eb, sim_val in synonym_edges:
            pair_key = (min(ea, eb), max(ea, eb))
            if pair_key not in seen_unordered_pairs:
                seen_unordered_pairs.add(pair_key)
                selected_pairs.append((ea, eb, sim_val))
                if len(selected_pairs) >= max_synonym_pairs:
                    break
        for ea, eb, sim_val in selected_pairs:
            self._store.add_synonym(ea, eb, sim_val)

        entities_after = sum(1 for _, d in self.nx_graph.nodes(data=True) if d.get("type") != "passage")
        relations_after = sum(
            1 for _, _, d in self.nx_graph.edges(data=True) if d.get("predicate") not in ("CONTAINS", "SYNONYM")
        )
        ladybug_entities_after = entities_after
        ladybug_relations_after = relations_after
        if self.conn is not None:
            try:
                res_e2 = self.conn.execute("MATCH (e:Entity) RETURN count(e)")
                if res_e2.has_next():
                    ladybug_entities_after = int(res_e2.get_next()[0])
                res_r2 = self.conn.execute("MATCH ()-[r:RELATION]->() RETURN count(r)")
                if res_r2.has_next():
                    ladybug_relations_after = int(res_r2.get_next()[0])
            except (RuntimeError, OSError, ValueError, KeyError) as exc:
                log_event("l2_semantic.ladybug", "DEBUG", "LadybugDB post-migration count query error: %s", exc)

        if entities_after < entities_before:
            raise InvariantViolation(
                module="l2_semantic.ladybug.schema_driver",
                name="w1_entity_count_monotonic",
                observed=int(entities_after),
                expected=int(entities_before),
                hint=(
                    "W1 ADD-ONLY migration must not decrease Entity count "
                    f"(after={entities_after}, before={entities_before}). "
                    "Inspect rollback_dual_node_record or downstream delete path."
                ),
            )
        if relations_after < relations_before:
            raise InvariantViolation(
                module="l2_semantic.ladybug.schema_driver",
                name="w1_relation_count_monotonic",
                observed=int(relations_after),
                expected=int(relations_before),
                hint=(
                    "W1 ADD-ONLY migration must not decrease RELATION count "
                    f"(after={relations_after}, before={relations_before}). "
                    "Inspect rollback_dual_node_record or downstream delete path."
                ),
            )
        contains_coverage = (passages_with_contains / passages_added) if passages_added > 0 else 1.0
        return {
            "entities_before": entities_before, "entities_after": entities_after,
            "relations_before": relations_before, "relations_after": relations_after,
            "ladybug_entities_before": ladybug_entities_before, "ladybug_entities_after": ladybug_entities_after,
            "ladybug_relations_before": ladybug_relations_before, "ladybug_relations_after": ladybug_relations_after,
            "passages_added": passages_added, "passages_with_contains": passages_with_contains,
            "contains_coverage": round(float(contains_coverage), 4),
            "contains_edges_added": contains_edges_added, "synonym_edges_added": len(synonym_edges),
        }

    def export_graph_to_parquet(self, dir_path: str) -> dict[str, int]:
        """V226: Eksport stanu grafu do kolumnowych plików Apache Parquet."""
        if self.conn is None:
            return {}
        return export_graph_to_parquet(self.conn, dir_path)

    def import_graph_from_parquet(self, dir_path: str) -> dict[str, int]:
        """V226: Import stanu grafu z plików Apache Parquet z pełną synchronizacją RAM."""
        if self.conn is None:
            return {}
        counts = import_graph_from_parquet(self.conn, dir_path)
        if self._store is not None and hasattr(self._store, "hydrate_from_disk_sync"):
            self._store.hydrate_from_disk_sync()
        return counts

