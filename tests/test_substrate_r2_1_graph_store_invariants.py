"""R2-1 Graph Store invariants (T1-T4) — RED gate, zero mocks, real LadybugGraphStore."""
from __future__ import annotations

import asyncio
import inspect
from pathlib import Path

import pytest

from atlas_memory.spec.errors import InvariantViolation
from atlas_memory.substrate.graph_store import LadybugGraphStore
from atlas_memory.telemetry.pipeline import reset_swallow_state, set_swallow_sink


def _fresh_store(tmp_path: Path, name: str) -> LadybugGraphStore:
    return LadybugGraphStore(db_path=str(tmp_path / name))


def test_r2_1_t1_get_node_relations_channel(tmp_path: Path) -> None:
    store = _fresh_store(tmp_path, "lb_t1")
    try:
        store.add_relation("alpha", "causes", "beta", session_id="sess_t1")
        rels = asyncio.run(store.get_node_relations("alpha"))
        hit = [r for r in rels if r.get("predicate") == "causes" and r.get("object") == "beta"]
        assert hit, f"causes->beta relation missing from get_node_relations('alpha'): {rels!r}"
        assert hit[0].get("subject") == "alpha"
        assert asyncio.run(store.get_node_relations("no_such_node_r2")) == []
    finally:
        store.close()


def test_r2_1_t2_migration_decomposition_day0_clean_boot(tmp_path: Path) -> None:
    swallowed: list[dict] = []
    reset_swallow_state()
    set_swallow_sink(swallowed.append)
    store = None
    try:
        store = _fresh_store(tmp_path, "lb_t2")
        day0 = [s for s in swallowed if "ladybug" in str(s).lower()]
        assert day0 == [], f"Day-0 _init_schema recorded swallows: {day0}"
        store._init_schema()
        again = [s for s in swallowed if "ladybug" in str(s).lower()]
        assert again == [], f"Second _init_schema pass recorded swallows: {again}"
        rep = store.migrate_dual_node_schema_and_populate(
            [{"key": "fact:r2:doc1", "text": "ServiceAlpha requires DatabaseBeta."}]
        )
        assert rep["passages_added"] == 1, f"passages_added mismatch: {rep!r}"
        assert rep["contains_edges_added"] >= 1, f"contains_edges_added mismatch: {rep!r}"
        assert list(swallowed) == [], f"Migration recorded swallows: {swallowed}"
        schema_src = inspect.getsource(type(store.migration)._init_schema)
        assert schema_src.index("CREATE REL TABLE CONTAINS") < schema_src.index("ALTER TABLE {_tbl}"), (
            "CONTAINS rel table must exist before the session_id ALTER loop"
        )
    finally:
        reset_swallow_state()
        set_swallow_sink(None)
        if store is not None:
            store.close()


def test_r2_1_t3_orphan_gc_fuse_and_reconcile_attr_preservation(tmp_path: Path) -> None:
    fresh = _fresh_store(tmp_path, "lb_t3_default")
    try:
        # regression guard: a never-hydrated store must expose the fuse flag as False
        assert fresh.hydrator._hydration_partial is False
        assert asyncio.run(fresh.garbage_collect_orphans()) == 0
    finally:
        fresh.close()

    store = _fresh_store(tmp_path, "lb_t3")
    try:
        store.conn.execute("MERGE (:Entity {name: 'OrphanX_r2'})")
        store.hydrator._hydration_partial = True
        collected = asyncio.run(store.garbage_collect_orphans())
        assert collected == 0, f"partial-hydration fuse did not hold GC back: {collected}"
        res = store.conn.execute("MATCH (e:Entity {name: 'OrphanX_r2'}) RETURN count(e)")
        assert res.has_next() and int(res.get_next()[0]) == 1, "orphan node deleted despite partial hydration"

        store.conn.execute("MERGE (:Entity {name: 'RelA_r2'})")
        store.conn.execute("MERGE (:Entity {name: 'RelB_r2'})")
        store.conn.execute("MERGE (:Entity {name: 'EntB_r2'})")
        store.conn.execute(
            "MERGE (:Passage {passage_id: 'p_r2', source_key: 'k_r2', text: 't_r2', ingest_at: ''})"
        )
        for _ in range(2):
            store.conn.execute(
                "MATCH (a:Entity {name: 'RelA_r2'}), (b:Entity {name: 'RelB_r2'}) "
                "CREATE (a)-[r:RELATION {predicate: 'causes', confidence: 0.9, timestamp: 100.0, "
                "session_id: 's_r2', lag: 3}]->(b)"
            )
            store.conn.execute(
                "MATCH (p:Passage {passage_id: 'p_r2'}), (e:Entity {name: 'EntB_r2'}) "
                "CREATE (p)-[c:CONTAINS {weight: 0.75, session_id: 'sess_r2'}]->(e)"
            )
        rep = store.reconcile_graph_drift_sync()
        res = store.conn.execute(
            "MATCH (a:Entity {name: 'RelA_r2'})-[r:RELATION]->(b:Entity {name: 'RelB_r2'})"
            " RETURN count(r), r.lag, r.confidence"
        )
        cnt, lag, conf = res.get_next()
        assert int(cnt) == 1, f"duplicate RELATION not deduplicated: {rep!r}"
        assert int(lag) == 3, f"surviving RELATION lost lag: lag={lag}"
        assert abs(float(conf) - 0.9) < 1e-6
        res = store.conn.execute(
            "MATCH (p:Passage {passage_id: 'p_r2'})-[c:CONTAINS]->(e:Entity {name: 'EntB_r2'})"
            " RETURN count(c), c.weight, c.session_id"
        )
        cnt, weight, sess = res.get_next()
        assert int(cnt) == 1, f"duplicate CONTAINS not deduplicated: {rep!r}"
        assert abs(float(weight) - 0.75) < 1e-6, f"surviving CONTAINS lost weight: {weight}"
        assert str(sess) == "sess_r2", f"surviving CONTAINS lost session_id: {sess!r}"
    finally:
        store.close()


def test_r2_1_t4_store_hardening_write_trap_and_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = _fresh_store(tmp_path, "lb_t4")
    try:
        store._add_relation_internal("NodeAlpha", "depends_on", "  NodeBeta  ")
        assert "  NodeBeta  " not in store.nx_graph, "raw whitespace object node leaked into nx_graph"
        assert "NodeBeta" in store.nx_graph
        assert store.nx_graph.has_edge("NodeAlpha", "NodeBeta", key="depends_on")
        res = store.conn.execute(
            "MATCH (a:Entity {name: 'NodeAlpha'})-[r:RELATION]->(b:Entity {name: 'NodeBeta'}) RETURN count(r)"
        )
        assert res.has_next() and int(res.get_next()[0]) >= 1

        src_checkpoint = inspect.getsource(LadybugGraphStore.checkpoint)
        src_close = inspect.getsource(LadybugGraphStore.close)
        src_superseded = inspect.getsource(store.schema.mark_entity_superseded)
        assert "with self._graph_lock:" in src_checkpoint, "checkpoint() not under _graph_lock"
        assert "with self._graph_lock:" in src_close, "close() not under _graph_lock"
        assert "with self._graph_lock:" in src_superseded, "mark_entity_superseded conn.execute not under lock"

        store.get_ladybug_edge_count()  # populate count cache
        assert store._cached_ladybug_edges is not None
        store.rollback_dual_node_record("p_missing_r2")
        assert store._cached_ladybug_edges is None, "rollback_dual_node_record left count cache stale"

        store.close()
        assert store.checkpoint() is False, "checkpoint() on closed conn must return False"

        monkeypatch.setenv("ATLAS_STRICT_WRITE_TRAP", "1")
        with pytest.raises(InvariantViolation) as exc_info:
            store.add_relation("TrapAlpha", "rel", "TrapBeta")
        msg = str(exc_info.value)
        assert "test_substrate_r2_1_graph_store_invariants" in msg, f"trap hint names internal module: {msg}"
    finally:
        store.close()
