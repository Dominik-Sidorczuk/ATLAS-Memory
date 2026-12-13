"""R5-3 RED GATE (Lane A, tests only): RPC safety, JTMS revisions, conflict witnesses.

Covers, against REAL disk-backed stores and tmp dirs (0 mocks, 0 monkeypatching
of production methods, 0 PII — no real ~/.hermes state is ever read):

T1 rpc_handlers: read-only Cypher guard on query_graph, what_if must not mutate
   the graph nor register commitments for absent entities, anneal must degrade
   to explicit no-causal-engine/no-write-path results instead of raising
   TypeError / returning None, and the attention consumer must drain the
   CRITICAL overflow ring (zero-drop doctrine).
T2 rpc.py: recall in CONFLICT_ESCALATE must not cool the conflicted entity,
   canonical ':note' key parity for task_feedback/suspend/unseal, the memory_md
   watcher must read the daemon's live _serving/socket_path (not the dead
   controller copies), _check_and_sync_memory_md must count sections_imported /
   ingested, and no '.to_pydict()' column reads may remain in runtime RPC
   (structural, allowed) with a behavioural get_epistemic_frontier read.
T3 write_tx + rpc: revising a premise must mark dependent beliefs
   NEEDS_REVERIFICATION with a non-empty jtms_stale_premise and a confidence
   drop below the dependent's original confidence.
T4 render.py: a ':note'-suffix value conflict ('8080' vs '9090') in one recall
   must escalate (conflict_count>=1, u_contra_nats>0, CONFLICT_ESCALATE,
   mcts_simulations>0, both records), while complementary facts plus an exact
   duplicate must stay ADMIT with conflict_count==0 and u_contra_nats==0.0.
"""
from __future__ import annotations

import asyncio
import inspect
import re
import time
from pathlib import Path

import pytest

import atlas_memory.runtime.rpc as rpc_module
from atlas_memory.cognition.engine import HybridMemoryEngine
from atlas_memory.cognition.read_pipeline import PrefetchEngine
from atlas_memory.cognition.render import EpistemicCoherenceWitness
from atlas_memory.runtime.rpc import MemoryController
from atlas_memory.runtime.rpc_handlers import CausalController, SensingController
from atlas_memory.substrate.vector_index import load_vector_backend


@pytest.fixture
def engine(tmp_path: Path) -> HybridMemoryEngine:
    eng = HybridMemoryEngine.create_default(
        db_path=str(tmp_path / "kv.db"),
        vector_location=str(tmp_path / "vectors"),
        ladybug_path=str(tmp_path / "graph"),
        vector_backend=load_vector_backend(),
        require_disk=False,
    )
    eng._prefetch_engine = PrefetchEngine(engine=eng)
    return eng


def _memory_controller(eng: HybridMemoryEngine) -> MemoryController:
    return MemoryController(
        engine=eng,
        write_path=eng.write_path,
        prefetch_engine=eng._prefetch_engine,
    )


def _rpc_source(name: str) -> str:
    return (Path(rpc_module.__file__).parent / name).read_text(encoding="utf-8")


def _cpof_edge_count(eng: HybridMemoryEngine) -> int:
    nx_graph = eng.graph.nx_graph
    return sum(
        1
        for _u, _v, data in nx_graph.edges(data=True)
        if str((data or {}).get("predicate", "")).lower() == "cpof_bottleneck"
    )


def _fact(meta_subject: str, slot: str, value: str, conf: float) -> dict:
    return {
        "key": f"{meta_subject}:{slot}",
        "value": value,
        "confidence": conf,
        "metadata": {"subject": meta_subject, "predicate": "note"},
    }


# ---------------------------------------------------------------------------
# T1a — query_graph must enforce read-only Cypher
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "query",
    [
        "MATCH (n) DETACH DELETE n",
        "CREATE (e:Entity {name:'x'})",
        "MATCH (e) SET e.name='y'",
        "DROP TABLE Entity",
    ],
)
def test_t1a_query_graph_rejects_mutations_without_changing_graph(
    engine: HybridMemoryEngine, query: str
) -> None:
    controller = CausalController(engine=engine, causal_engine=engine.causal_engine, graph_client=engine.graph)
    before = (engine.graph.node_count, engine.graph.edge_count)

    result = asyncio.run(controller._handle_query_graph({"query": query}))

    assert result.get("status") in {"rejected", "error"}
    assert result.get("reason") == "read_only_cypher_violation"
    assert (engine.graph.node_count, engine.graph.edge_count) == before


def test_t1a_query_graph_allows_read_only_aggregate(engine: HybridMemoryEngine) -> None:
    controller = CausalController(engine=engine, causal_engine=engine.causal_engine, graph_client=engine.graph)
    result = asyncio.run(controller._handle_query_graph({"query": "MATCH (e:Entity) RETURN count(e)"}))
    assert result.get("status") == "ok"
    assert result.get("count") >= 0


# ---------------------------------------------------------------------------
# T1b — what_if is side-effect free on the causal graph and on active_sensing
# ---------------------------------------------------------------------------

def _seed_causal_chain(eng: HybridMemoryEngine) -> None:
    from atlas_memory.spec.bus import CausalEdge

    written = eng.write_path.commit_relations_batch(
        [
            CausalEdge(source="r53_alpha", predicate="leads_to", target="r53_beta", weight=0.9),
            CausalEdge(source="r53_beta", predicate="leads_to", target="r53_gamma", weight=0.9),
        ]
    )
    assert written
    assert eng.graph.edge_count >= 2


def test_t1b_what_if_on_existing_entity_does_not_add_cpof_bottleneck_edges(
    engine: HybridMemoryEngine,
) -> None:
    _seed_causal_chain(engine)
    controller = CausalController(
        engine=engine, causal_engine=engine.causal_engine, graph_client=engine.graph
    )
    edges_before = engine.graph.edge_count

    existing = asyncio.run(
        controller._handle_what_if({"entity": "r53_alpha", "action": "deploy", "sims": 24, "depth": 2})
    )

    assert existing.get("status") not in {"error", "entity_not_found"}
    assert engine.graph.edge_count == edges_before
    assert _cpof_edge_count(engine) == 0


def test_t1b_absent_entity_what_if_returns_not_found_and_registers_no_commitment(
    engine: HybridMemoryEngine,
) -> None:
    _seed_causal_chain(engine)
    controller = CausalController(
        engine=engine, causal_engine=engine.causal_engine, graph_client=engine.graph
    )
    commitments = engine.active_sensing._prediction_commitments
    commitments_before = set(commitments)

    missing = asyncio.run(
        controller._handle_what_if(
            {"entity": "unanchored_probe_entity_zz9", "action": "inspect", "sims": 24, "depth": 1}
        )
    )

    assert missing.get("status") == "entity_not_found"
    assert set(commitments) == commitments_before


# ---------------------------------------------------------------------------
# T1c — anneal degrades explicitly instead of raising / returning None
# ---------------------------------------------------------------------------

def test_t1c_anneal_handles_absent_write_path_and_missing_causal_engine(
    engine: HybridMemoryEngine,
) -> None:
    controller = CausalController(engine=engine, causal_engine=engine.causal_engine, graph_client=engine.graph)
    controller.write_path = None
    # The causal engine must not carry an implicit write path for this contract.
    engine.causal_engine.write_path = None
    no_path = asyncio.run(controller._handle_anneal({"target_entity": "r53_alpha"}))
    assert isinstance(no_path, dict)
    assert no_path.get("status") != "no_causal_engine"

    no_engine = CausalController()
    result = asyncio.run(no_engine._handle_anneal({"target_entity": "r53_alpha"}))
    assert result == {"status": "no_causal_engine", "updated_edges": 0}


# ---------------------------------------------------------------------------
# T1d — the attention consumer drains the CRITICAL overflow ring (zero-drop)
# ---------------------------------------------------------------------------

def test_t1d_attention_consumer_drains_critical_overflow_ring(engine: HybridMemoryEngine) -> None:
    eng = engine

    async def scenario() -> None:
        controller = SensingController(engine=eng, active_sensing=eng.active_sensing)
        controller._attention_queue = asyncio.Queue(maxsize=8)
        ring_event = {
            "type": "prediction_error_writeback",
            "writeback_key": "probe:r53_entity:critical",
            "entity": "r53_entity",
            "severity": "CRITICAL",
            "discrepancy_score": 0.99,
        }
        controller.attention_overflow_ring.append(ring_event)
        task = asyncio.create_task(controller._attention_consumer())
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and controller.attention_overflow_ring:
            await asyncio.sleep(0.02)
        drained = not controller.attention_overflow_ring
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        assert drained, "CRITICAL overflow-ring event was not drained by _attention_consumer"
        stored = None
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and stored is None:
            for key, state in (eng.kv.get_all_sync() or {}).items():
                if "attention" in str(key) and "r53_entity" in str(key):
                    stored = state
                    break
            await asyncio.sleep(0.02)
        assert stored is not None, "drained CRITICAL ring event must be applied, not silently dropped"

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# T2a — recall in CONFLICT_ESCALATE must not cool the conflicted entity
# ---------------------------------------------------------------------------

def test_t2a_conflict_escalation_does_not_cool_conflicted_entity(engine: HybridMemoryEngine) -> None:
    controller = _memory_controller(engine)
    first = _fact("fact:r53:svc", "port", "8080", 0.9)
    second = _fact("fact:r53:svc", "port:note", "9090", 0.9)
    assert EpistemicCoherenceWitness._detect_pair_conflict(first, second, None)[0]
    engine.write_path.write(first["key"], first["value"], confidence=0.9, metadata=first["metadata"])
    engine.write_path.write(second["key"], second["value"], confidence=0.9, metadata=second["metadata"])
    active = engine.active_sensing
    coolings_before = dict(active._entity_coolings)
    successes_before = dict(active._entity_successes)

    result = asyncio.run(controller._handle_atlas_recall({"query": "svc port", "limit": 10, "force": True}))

    assert result.get("decision_state") == "CONFLICT_ESCALATE"
    assert active._entity_coolings == coolings_before
    assert active._entity_successes == successes_before


# ---------------------------------------------------------------------------
# T2b — canonical ':note' key parity for task_feedback / suspend / unseal
# ---------------------------------------------------------------------------

def test_t2b_task_feedback_resolves_canonical_note_key(engine: HybridMemoryEngine) -> None:
    controller = _memory_controller(engine)
    remembered = asyncio.run(
        controller._handle_set({"key": "fact:r53:k1", "predicate": "note", "value": "v1", "confidence": 0.80})
    )
    canonical = "fact:r53:k1:note"
    assert remembered.get("key") == canonical
    feedback = asyncio.run(controller._handle_task_feedback({"key": "fact:r53:k1", "task_success": True}))
    assert feedback.get("status") == "ok"
    assert feedback.get("key") == canonical


def test_t2b_suspend_and_unseal_resolve_canonical_note_key(engine: HybridMemoryEngine) -> None:
    controller = _memory_controller(engine)
    remembered = asyncio.run(
        controller._handle_set({"key": "fact:r53:k2", "predicate": "note", "value": "v2", "confidence": 0.80})
    )
    canonical = "fact:r53:k2:note"
    assert remembered.get("key") == canonical
    suspended = asyncio.run(controller._handle_suspend({"key": "fact:r53:k2"}))
    assert suspended.get("status") == "ok"
    assert suspended.get("key") == canonical
    unsealed = asyncio.run(controller._handle_unseal({"key": "fact:r53:k2", "reason": "r53_test"}))
    assert unsealed.get("status") == "ok"
    assert unsealed.get("key") == canonical


# ---------------------------------------------------------------------------
# T2c — memory_md watcher reads live daemon flags; sync counts sections
# ---------------------------------------------------------------------------

def test_t2c_memory_md_watcher_reads_live_daemon_state_and_sync_counts_sections(
    engine: HybridMemoryEngine, tmp_path: Path
) -> None:
    memories_dir = tmp_path / "memories"
    memories_dir.mkdir(parents=True, exist_ok=True)
    md_path = memories_dir / "MEMORY.md"
    md_path.write_text(
        "# r53 probe\n\n## deployment host\ndeployment host is r53-node-alpha\n\n"
        "## build tool\nbuild tool is r53-pixi\n",
        encoding="utf-8",
    )
    original_path = rpc_module.DEFAULT_HERMES_MEMORY_MD_PATH
    controller = _memory_controller(engine)
    try:
        # Redirect the module-level memories path to the tmp dir (no PII access).
        rpc_module.DEFAULT_HERMES_MEMORY_MD_PATH = md_path
        controller._check_and_sync_memory_md(0.0)  # first run seeds the mtime baseline
        md_path.write_text(
            "# r53 probe\n\n## deployment host\ndeployment host is r53-node-beta\n", encoding="utf-8"
        )
        controller._check_and_sync_memory_md(0.0)
        values = " ".join(
            str(state.get("value", ""))
            for state in (engine.kv.get_all_sync(limit=5000, offset=0, paged=True) or {}).values()
        )
        assert "r53-node-beta" in values, "memory_md watcher sync must ingest md sections into the engine"
    finally:
        rpc_module.DEFAULT_HERMES_MEMORY_MD_PATH = original_path

    # The watcher must sample the daemon's live flags while it runs instead of its
    # dead controller-local _serving/socket_path copies. The behaviour is only
    # observable against the production default socket (isolated daemons
    # deliberately never sync the global memory dir and the real user dir must not
    # be read), so this half is pinned structurally.
    watcher_src = inspect.getsource(MemoryController._start_memory_md_watcher)
    assert "self._daemon" in watcher_src, "watcher must read daemon-provided socket_path/_serving"
    assert not re.search(r"while\s+self\._serving\b", watcher_src), (
        "watcher liveness must not be gated by the dead controller-local self._serving flag"
    )
    sync_src = inspect.getsource(MemoryController._check_and_sync_memory_md)
    assert "sections_imported" in sync_src or "sections_ingested" in sync_src, (
        "memory_md sync must count the ingest engine's sections_imported/sections_ingested result"
    )


# ---------------------------------------------------------------------------
# T2d — no '.to_pydict()' column reads in runtime RPC + behavioural frontier
# ---------------------------------------------------------------------------

def test_t2d_no_pydict_in_runtime_rpc_and_frontier_reads_columns(engine: HybridMemoryEngine) -> None:
    assert ".to_pydict()" not in _rpc_source("rpc.py")
    assert ".to_pydict()" not in _rpc_source("rpc_handlers.py")

    controller = _memory_controller(engine)
    result = asyncio.run(controller._handle_get_epistemic_frontier({"limit": 10}))
    assert result.get("status") == "ok"
    assert isinstance(result.get("frontier"), list)


# ---------------------------------------------------------------------------
# T3 — belief revision of a premise must stale-mark dependents (JTMS)
# ---------------------------------------------------------------------------

def test_t3_jtms_revision_marks_dependent_stale_and_reduces_confidence(
    engine: HybridMemoryEngine,
) -> None:
    controller = _memory_controller(engine)
    asyncio.run(
        controller._handle_set(
            {"key": "fact:r53:db_engine", "predicate": "note", "value": "postgres-v1", "confidence": 0.90}
        )
    )
    asyncio.run(
        controller._handle_set(
            {
                "key": "fact:r53:app_cfg",
                "predicate": "note",
                "value": "uses db engine",
                "confidence": 0.90,
                "premises": ["fact:r53:db_engine"],
            }
        )
    )
    revised = asyncio.run(
        controller._handle_set(
            {
                "key": "fact:r53:db_engine",
                "predicate": "note",
                "value": "postgres-v2",
                "confidence": 0.98,
                "is_belief_revision": True,
            }
        )
    )
    assert revised.get("status") == "ok"

    dependent = asyncio.run(controller._handle_get({"key": "fact:r53:app_cfg"}))
    state = dependent.get("state") or {}
    metadata = state.get("metadata") or {}
    assert metadata.get("epistemic_status") == "NEEDS_REVERIFICATION"
    assert metadata.get("jtms_stale_premise")
    assert float(state.get("confidence", 1.0)) < 0.90


# ---------------------------------------------------------------------------
# T4 — ':note'-suffix conflict escalation vs complementary duplicate control
# ---------------------------------------------------------------------------

def test_t4_conflicting_note_suffix_facts_escalate_in_one_recall(engine: HybridMemoryEngine) -> None:
    controller = _memory_controller(engine)
    engine.write_path.write("fact:r53:svc:port", "8080", confidence=0.9, metadata=_fact("fact:r53:svc", "port", "8080", 0.9)["metadata"])
    engine.write_path.write("fact:r53:svc:port:note", "9090", confidence=0.9, metadata=_fact("fact:r53:svc", "port:note", "9090", 0.9)["metadata"])

    conflict = asyncio.run(controller._handle_atlas_recall({"query": "svc port", "limit": 10, "force": True}))

    assert int(conflict.get("conflict_count", 0)) >= 1
    assert float(conflict.get("u_contra_nats", 0.0)) > 0.0
    assert conflict.get("decision_state") == "CONFLICT_ESCALATE"
    assert int(conflict.get("mcts_simulations", 0)) > 0
    values = {str(r.get("value")) for r in conflict.get("records", [])}
    assert {"8080", "9090"} <= values


def test_t4_complementary_facts_with_exact_duplicate_stay_admit(engine: HybridMemoryEngine) -> None:
    controller = _memory_controller(engine)
    for key, value in (
        ("fact:r53:host:port", "8080"),
        ("fact:r53:host:host", "10.0.0.1"),
        ("fact:r53:host:tls", "enabled"),
        ("fact:r53:host:port", "8080"),  # exact duplicate, must not flag conflict
    ):
        engine.write_path.write(key, value, confidence=0.9, metadata={"subject": "fact:r53:host", "predicate": "note"})

    control = asyncio.run(controller._handle_atlas_recall({"query": "host", "limit": 10, "force": True}))

    assert control.get("decision_state") == "ADMIT"
    assert int(control.get("conflict_count", 0)) == 0
    assert float(control.get("u_contra_nats", 0.0)) == 0.0
    values = {str(r.get("value")) for r in control.get("records", [])}
    assert {"8080", "10.0.0.1", "enabled"} <= values
