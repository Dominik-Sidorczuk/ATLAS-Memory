"""Regression tests closing all 6 live daemon.log triage defects (SOTA 2028)."""

from __future__ import annotations

import asyncio
import concurrent.futures
import inspect
import json
import logging
import time
from pathlib import Path
from typing import Any

import pytest

from atlas_memory.cognition.active_sensing import OmniRouteShadowWorker
from atlas_memory.cognition.candidates import gather_candidates
from atlas_memory.cognition.engine import HybridMemoryEngine
from atlas_memory.cognition.read_pipeline import PrefetchEngine
from atlas_memory.cognition.write_pipeline import MemoryOrchestrator
from atlas_memory.math.optimization import score_bm25_soa
from atlas_memory.runtime.boot import reap_dangling_pending_intents
from atlas_memory.runtime.daemon import AtlasDaemon
from atlas_memory.runtime.hermes_tools import ATLAS_QUERY_GRAPH_SCHEMA
from atlas_memory.runtime.rpc import JsonRpcDispatcher
from atlas_memory.runtime.rpc_handlers import CausalController
from atlas_memory.spec.models import BIT_GRAPH, CandidateSoABatch
from atlas_memory.substrate.graph_store import LadybugGraphStore
from atlas_memory.substrate.kv_wal import VerifiedKVStore
from atlas_memory.telemetry.pipeline import get_cognitive_homeostasis_metrics, reset_homeostasis


def _build_temp_engine(base: Path) -> tuple[VerifiedKVStore, LadybugGraphStore, HybridMemoryEngine, MemoryOrchestrator]:
    kv = VerifiedKVStore(db_path=str(base / "atlas.db"))
    gs = LadybugGraphStore(db_path=str(base / "kuzu"))
    eng = HybridMemoryEngine(kv_store=kv, graph_client=gs, vector_store=None)
    orch = MemoryOrchestrator(engine=eng)
    return kv, gs, eng, orch


@pytest.mark.asyncio
async def test_d2_engine_exposes_conflict_arbiter_and_shadow_worker_processes_spo(tmp_path: Path) -> None:
    """D2: HybridMemoryEngine wires conflict_arbiter cleanly; ShadowWorker reconciles SPO with 0 AttributeError."""
    kv, gs, eng, orch = _build_temp_engine(tmp_path)
    try:
        assert hasattr(eng, "conflict_arbiter") and eng.conflict_arbiter is not None
        assert eng.conflict_arbiter is eng.write_path.conflict_arbiter

        async def _fake_llm_http(_url: str, _payload: dict[str, Any]) -> dict[str, Any]:
            content = json.dumps(
                [
                    {
                        "subject": "akwarium_morskie:parametr_wody",
                        "predicate": "poziom_azotu",
                        "object": "NO2 wynosi 0.0 mg/L",
                        "confidence": 0.92,
                        "is_state_variable": True,
                    }
                ]
            )
            return {"choices": [{"message": {"content": content}, "finish_reason": "stop"}]}

        worker = OmniRouteShadowWorker(orchestrator=orch, http_client_fn=_fake_llm_http)
        worker._onnx_relex = None
        committed = await orch.shadow_reconcile(
            "Parametry akwarium NO2 wynoszą 0.0 mg/L",
            "Zapisałem poziom NO2 w akwarium jako 0.0 mg/L.",
            session_id="sess_d2",
        )
        assert len(committed) == 1
        assert worker.shadow_extractions_ok == 1
        assert worker.shadow_extractions_failed == 0
    finally:
        gs.close()
        await kv.close()


@pytest.mark.asyncio
async def test_d3_shadow_worker_http_delay_never_blocks_concurrent_recall(tmp_path: Path) -> None:
    """D3: Daemon binds async _extract_spo and concurrent recall completes < 150ms during a 2s Shadow HTTP wait."""
    kv, gs, eng, orch = _build_temp_engine(tmp_path)
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix="test_atlas_pool_")
    loop = asyncio.get_running_loop()
    loop.set_default_executor(pool)
    try:
        eng.write_path.write(
            key="hermes:memory_md:akwarium",
            value="Akwarium morskie ma parametry NO2=0.0 i NO3=5.0 mg/L",
            confidence=0.95,
            metadata={"subject": "akwarium", "predicate": "has_param", "object": "NO2=0.0 NO3=5.0"},
        )

        async def _slow_llm_http(_url: str, _payload: dict[str, Any]) -> dict[str, Any]:
            await asyncio.sleep(2.0)
            return {"choices": [{"message": {"content": "[]"}, "finish_reason": "stop"}]}

        worker = OmniRouteShadowWorker(orchestrator=orch, http_client_fn=_slow_llm_http)
        worker._onnx_relex = None
        daemon = AtlasDaemon(
            socket_path=tmp_path / "atlas.sock",
            pid_path=tmp_path / "atlas.pid",
            engine=eng,
            graph_client=gs,
            orchestrator=orch,
            shadow_worker=worker,
        )
        assert inspect.iscoroutinefunction(daemon.orchestrator.shadow_extractor), (
            f"daemon bound sync shadow_extractor: {daemon.orchestrator.shadow_extractor!r}"
        )

        # Also saturate a sync shadow_extractor with 2 concurrent calls to prove isolated executor prevents recall starvation
        shadow_task = asyncio.create_task(orch.shadow_reconcile("Pytanie testowe", "Odpowiedź testowa"))
        await asyncio.sleep(0.05)

        pe = PrefetchEngine(engine=eng)
        t0 = time.perf_counter()
        res = await pe.execute({"query": "akwarium NO2", "force": True}, engine=eng, orchestrator=orch, graph_store=gs)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert elapsed_ms < 150.0, f"Concurrent recall stalled during slow Shadow HTTP: {elapsed_ms:.2f}ms"
        assert res.status != "error"

        # Cancel the 2s sleep background task cleanly once recall proved non-blocking
        shadow_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await shadow_task

        # Even if a caller wires a slow synchronous extractor, MemoryOrchestrator isolates it off the recall pool
        def _slow_sync_extractor(_u: str, _a: str) -> list[dict[str, Any]]:
            time.sleep(0.6)
            return []

        orch.shadow_extractor = _slow_sync_extractor
        sync_shadow_tasks = [
            asyncio.create_task(orch.shadow_reconcile("A", "B")),
            asyncio.create_task(orch.shadow_reconcile("C", "D")),
        ]
        await asyncio.sleep(0.05)
        t1 = time.perf_counter()
        res2 = await pe.execute({"query": "akwarium NO3", "force": True}, engine=eng, orchestrator=orch, graph_store=gs)
        elapsed2_ms = (time.perf_counter() - t1) * 1000.0
        assert elapsed2_ms < 150.0, f"Concurrent recall blocked by sync shadow executor: {elapsed2_ms:.2f}ms"
        assert res2.status != "error"
        await asyncio.gather(*sync_shadow_tasks)
    finally:
        pool.shutdown(wait=False)
        orch._shadow_executor.shutdown(wait=False)
        gs.close()
        await kv.close()


@pytest.mark.asyncio
async def test_d4_graph_channel_returns_hits_on_polish_recall_with_hipporag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D4: Polish recall with ATLAS_HIPPORAG=1 populates graph channel (> 0) after writing facts + relations."""
    monkeypatch.setenv("ATLAS_HIPPORAG", "1")
    kv, gs, eng, orch = _build_temp_engine(tmp_path)
    try:
        eng.write_path.write(
            key="hermes:memory_md:akwarium",
            value="Akwarium morskie ma parametry NO2=0.0 i NO3=5.0 mg/L",
            confidence=0.95,
            metadata={"subject": "akwarium", "predicate": "has_param", "object": "NO2=0.0 NO3=5.0"},
        )
        from atlas_memory.spec.bus import CausalEdge

        eng.write_path.commit_relations_batch(
            [
                CausalEdge(source="akwarium", predicate="HAS_PARAM", target="NO2", weight=0.95),
                CausalEdge(source="akwarium", predicate="HAS_PARAM", target="NO3", weight=0.95),
            ]
        )

        batch = await gather_candidates("akwarium NO2 NO3", engine=eng, orchestrator=orch, limit=15)
        assert isinstance(batch, CandidateSoABatch)
        graph_hits = int((batch.channel_mask & BIT_GRAPH).astype(bool).sum())
        assert graph_hits > 0, f"Expected graph_hits > 0, got 0 (keys={batch.keys}, raw_ppr={batch.raw_ppr.tolist()})"

        pe = PrefetchEngine(engine=eng)
        res = await pe.execute({"query": "akwarium NO2 NO3", "force": True}, engine=eng, orchestrator=orch, graph_store=gs)
        pool_diag = res.pool_diagnostics or {}
        assert pool_diag.get("ppr_degraded") is False
        recs = list(res.records or ())
        assert any(float(r.get("graph_score", 0.0)) > 0.0 for r in recs), (
            f"Expected at least one record with graph_score > 0, got {recs}"
        )
    finally:
        gs.close()
        await kv.close()


@pytest.mark.asyncio
async def test_d5_query_graph_schema_and_homeostasis_isolation(tmp_path: Path) -> None:
    """D5: ATLAS_QUERY_GRAPH_SCHEMA documents LadybugDB schema and Cypher syntax errors do not inflate adverse."""
    desc = ATLAS_QUERY_GRAPH_SCHEMA["function"]["description"]
    for token in ("Entity", "Passage", "RELATION", "r.predicate", "TYPE(r)"):
        assert token in desc, f"Missing {token!r} in ATLAS_QUERY_GRAPH_SCHEMA description: {desc}"

    kv, gs, eng, orch = _build_temp_engine(tmp_path)
    reset_homeostasis()
    try:
        before_rate = float(get_cognitive_homeostasis_metrics().get("adverse_half_life_rate", 0.0))
        ctrl = CausalController(engine=eng, graph_client=gs)
        dispatcher = JsonRpcDispatcher({"query_graph": ctrl._handle_query_graph})

        # Invalid Neo4j TYPE(r) syntax -> Catalog exception (client query syntax, NOT daemon health failure)
        resp = await dispatcher.dispatch(
            {"jsonrpc": "2.0", "id": 1, "method": "query_graph", "params": {"query": "MATCH (a)-[r:RELATION]->(b) RETURN TYPE(r) LIMIT 5"}}
        )
        assert resp is not None and resp.result is not None
        assert resp.result["status"] == "error"
        assert resp.result.get("error_kind") == "client_query_syntax"

        after_syntax_rate = float(get_cognitive_homeostasis_metrics().get("adverse_half_life_rate", 0.0))
        assert after_syntax_rate == before_rate, (
            f"Cypher syntax error inflated adverse_half_life_rate: {before_rate} -> {after_syntax_rate}"
        )

        # Non-syntax query_graph error STILL signals homeostasis via rpc_error
        err_res = await dispatcher.dispatch(
            {"jsonrpc": "2.0", "id": 2, "method": "query_graph", "params": {}}
        )
        assert err_res is not None and err_res.result is not None and err_res.result["status"] == "error"
        assert err_res.result.get("error_kind") is None
        after_non_syntax_rate = float(get_cognitive_homeostasis_metrics().get("adverse_half_life_rate", 0.0))
        assert after_non_syntax_rate > after_syntax_rate
    finally:
        reset_homeostasis()
        gs.close()
        await kv.close()


@pytest.mark.asyncio
async def test_d6_bm25_polish_speed_and_saga_reap_sync_no_event_loop_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """D6: score_bm25_soa on 35 Polish candidates < 2ms (warm) and SAGA reap runs cleanly inside active loop."""
    now = time.time()
    cands = [
        {
            "key": f"hermes:memory_md:sekcja_{i}",
            "subject": f"akwarium_parametr_{i}",
            "object": (
                f"Akwarium morskie wymaga kontroli NO2, NO3, PO4 oraz zasolenia wody "
                f"w temperaturze 25 stopni Celsjusza dla korali miękkich nr {i}."
            ),
            "confidence": 0.9,
            "timestamp": now,
        }
        for i in range(35)
    ]
    batch = CandidateSoABatch.from_candidates(cands)
    # Cold pass primes Morfeusz/stopwords caches, subsequent pass must stay < 2 ms
    score_bm25_soa("akwarium NO2 NO3 parametry wody", batch)
    t0 = time.perf_counter()
    scores = score_bm25_soa("akwarium NO2 NO3 parametry wody", batch)
    warm_ms = (time.perf_counter() - t0) * 1000.0
    assert float(scores.max()) > 0.0
    assert warm_ms < 2.0, f"score_bm25_soa warm latency too high on 35 Polish items: {warm_ms:.2f}ms"

    kv = VerifiedKVStore(db_path=str(tmp_path / "saga.db"))
    try:
        kv.create_pending_intent_sync("tx_orphan_test_1", "fact:test:orphan", "state_is", "orphaned_val")
        assert len(kv.get_dangling_intents_sync()) == 1
        with caplog.at_level(logging.WARNING):
            reaped = reap_dangling_pending_intents(kv, reason="test_boot_sync_reap")
        assert reaped == 1
        assert kv.get_dangling_intents_sync() == []
        assert not any("Running event loop detected" in rec.getMessage() for rec in caplog.records), (
            f"Unexpected event-loop deferral warning: {[r.getMessage() for r in caplog.records]}"
        )
    finally:
        await kv.close()


@pytest.mark.asyncio
async def test_d3_real_http_server_2s_delay_never_blocks_concurrent_recall(tmp_path: Path) -> None:
    """D3 E2E: real TCP HTTP server sleeping 2.0s inside OmniRouteShadowWorker never blocks concurrent recall."""
    kv, gs, eng, orch = _build_temp_engine(tmp_path)
    server: asyncio.AbstractServer | None = None
    try:
        async def _handle_http(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            try:
                raw_hdr = await reader.readuntil(b"\r\n\r\n")
                content_len = 0
                for line in raw_hdr.decode("latin1").split("\r\n"):
                    if line.lower().startswith("content-length:"):
                        content_len = int(line.split(":", 1)[1].strip())
                if content_len > 0:
                    await reader.readexactly(content_len)
                await asyncio.sleep(2.0)
                inner_json = json.dumps(
                    [
                        {
                            "subject": "akwarium_morskie:parametr_wody",
                            "predicate": "zasolenie_wody",
                            "object": "zasolenie wynosi 1.025 PSU",
                            "confidence": 0.9,
                        }
                    ]
                )
                body = json.dumps(
                    {"choices": [{"message": {"content": inner_json}, "finish_reason": "stop"}]}
                ).encode("utf-8")
                resp = (
                    b"HTTP/1.1 200 OK\r\n"
                    b"Content-Type: application/json\r\n"
                    + f"Content-Length: {len(body)}\r\n".encode("ascii")
                    + b"Connection: close\r\n\r\n"
                    + body
                )
                writer.write(resp)
                await writer.drain()
            finally:
                writer.close()

        server = await asyncio.start_server(_handle_http, "127.0.0.1", 0)
        port = int(server.sockets[0].getsockname()[1])

        worker = OmniRouteShadowWorker(
            orchestrator=orch,
            api_base=f"http://127.0.0.1:{port}/v1",
            api_key="test-local-key",
            timeout=5.0,
            max_retries=1,
        )
        worker._onnx_relex = None  # Force real HTTP transport path
        eng.write_path.write(
            key="hermes:memory_md:koral_zasolenie",
            value="Koral miękki preferuje zasolenie 1.025 oraz stabilne pH.",
            confidence=0.95,
            metadata={"subject": "koral", "predicate": "preferuje", "object": "zasolenie 1.025"},
        )

        t0 = time.perf_counter()
        shadow_task = asyncio.create_task(
            worker._extract_spo(
                "Koral preferuje zasolenie 1.025 w akwarium.",
                "Zapisałem wymagane zasolenie 1.025.",
            )
        )
        # Let the HTTP request enter its 2.0s server sleep, then run recall on main executor
        await asyncio.sleep(0.05)
        pe = PrefetchEngine(engine=eng)
        t_rec0 = time.perf_counter()
        rec_res = await pe.execute({"query": "zasolenie 1.025", "force": True}, engine=eng, orchestrator=orch, graph_store=gs)
        recall_elapsed = time.perf_counter() - t_rec0
        assert rec_res.status != "error"
        assert recall_elapsed < 0.5, f"Concurrent recall blocked by shadow HTTP delay: {recall_elapsed:.3f}s"

        spo_res = await shadow_task
        total_elapsed = time.perf_counter() - t0
        assert total_elapsed >= 1.9, f"Expected real 2s HTTP delay, elapsed={total_elapsed:.3f}s"
        assert isinstance(spo_res, list) and len(spo_res) == 1
        assert spo_res[0].get("subject") == "akwarium_morskie:parametr_wody"
        assert spo_res[0].get("predicate") == "zasolenie_wody"
    finally:
        if server is not None:
            server.close()
            await server.wait_closed()
        gs.close()
        await kv.close()
