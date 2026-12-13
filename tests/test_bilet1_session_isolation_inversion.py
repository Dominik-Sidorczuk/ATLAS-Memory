"""BILET #1 (CRITICAL): Cross-session durable recall & hot_buffer isolation regression gate."""
from __future__ import annotations

import asyncio
from pathlib import Path

from atlas_memory.cognition.candidates import gather_candidates
from atlas_memory.cognition.engine import HybridMemoryEngine
from atlas_memory.spec.models import BIT_GRAPH, BIT_HOT, BIT_KV, BIT_VEC
from atlas_memory.substrate.graph_store import LadybugGraphStore
from atlas_memory.substrate.hot_buffer import HotBufferPolicy
from atlas_memory.substrate.kv_wal import VerifiedKVStore
from atlas_memory.substrate.vector_index import DeterministicFallbackEncoder, USearchVectorStore


def test_bilet1_cross_session_durable_recall_and_hot_buffer_isolation(tmp_path: Path, monkeypatch) -> None:
    """V353-C1: explicit-session durable facts stay isolated cross-session on kv/vec/graph/hot; own-session recall survives restart."""
    monkeypatch.setenv("ATLAS_HIPPORAG", "1")
    kv = VerifiedKVStore(
        db_path=str(tmp_path / "bilet1.db"),
        audit_db_path=str(tmp_path / "bilet1_audit.db"),
    )
    vec = USearchVectorStore(
        location=str(tmp_path / "bilet1_vec"),
        dimension=64,
        encoder=DeterministicFallbackEncoder(dimension=64),
    )
    gs = LadybugGraphStore(db_path=str(tmp_path / "bilet1_lb"))
    hb1 = HotBufferPolicy()
    eng = HybridMemoryEngine(vector_store=vec, graph_client=gs, kv_store=kv)
    eng.hot_buffer = hb1

    try:
        durable_facts = [
            (
                "service:payments",
                "Payments service runs on port 9090 and handles billing traffic via PostgreSQL cluster.",
                0.95,
            ),
            (
                "service:postgres",
                "PostgreSQL cluster stores billing ledgers for payments service.",
                0.94,
            ),
            (
                "service:gateway",
                "API gateway routes HTTPS requests to payments service on port 9090.",
                0.92,
            ),
        ]
        for k, v, c in durable_facts:
            meta = {"session_id": "triage-1", "source_type": "user_fact", "confidence": c}
            eng.write_path.write(
                k,
                v,
                confidence=c,
                source_type="user_fact",
                session_id="triage-1",
                metadata=meta,
            )
            hb1.update(k, v, confidence=c, metadata=meta, source_type="user_fact")

        eng.write_path.commit_relation(
            "service:payments",
            "DEPENDS_ON",
            "service:postgres",
            confidence=0.95,
            session_id="triage-1",
        )

        scratch_meta = {"session_id": "triage-1", "source_type": "working_memory", "confidence": 0.80}
        eng.write_path.write(
            "scratch:triage1_note",
            "Temporary working memory note for triage-1 payments debugging.",
            confidence=0.80,
            source_type="working_memory",
            session_id="triage-1",
            metadata=scratch_meta,
        )
        hb1.update(
            "scratch:triage1_note",
            "Temporary working memory note for triage-1 payments debugging.",
            confidence=0.80,
            metadata=scratch_meta,
            source_type="working_memory",
        )

        # Simulate daemon restart: fresh HotBufferPolicy seeded from KVStore
        hb2 = HotBufferPolicy()
        hb2.seed_from_kv(kv)
        eng.hot_buffer = hb2

        batch = asyncio.run(
            gather_candidates(
                "On which port does payments service run?",
                session_id="triage-2",
                limit=6,
                engine=eng,
                hot_buffer=hb2,
                graph_store=gs,
            )
        )
        cm = batch.channel_mask
        kv_count = int(((cm & BIT_KV) != 0).sum())
        vec_count = int(((cm & BIT_VEC) != 0).sum())
        graph_count = int(((cm & BIT_GRAPH) != 0).sum())
        hot_count = int(((cm & BIT_HOT) != 0).sum())
        active_hb_t2 = {e.key for e in hb2.get_active(session_id="triage-2")}
        t1_keys = {"service:payments", "service:postgres", "service:gateway", "scratch:triage1_note"}

        # V353-C1 contract: an explicit non-global session_id is a hard boundary on ALL channels
        # (KV, USearch, graph, HotBuffer) - also for source_type="user_fact"/"user_explicit".
        # Only explicitly global/durable-session records are shared across sessions.
        assert kv_count == 0, f"KV leaked triage-1 records into triage-2: kv={kv_count}, keys={batch.keys}"
        assert vec_count == 0, f"VEC leaked triage-1 records into triage-2: vec={vec_count}, keys={batch.keys}"
        assert graph_count == 0, f"GRAPH leaked triage-1 records into triage-2: graph={graph_count}, keys={batch.keys}"
        assert not (set(batch.keys) & t1_keys), f"Cross-session keys leaked into triage-2: {batch.keys}"
        assert hot_count == 0, f"HotBuffer leaked triage-1 entries into triage-2: hot={hot_count}, keys={batch.keys}"
        assert not (active_hb_t2 & t1_keys), f"hb2.get_active('triage-2') leaked triage-1 keys: {active_hb_t2 & t1_keys}"

        # Positive control: the SAME durable facts are fully recallable inside their OWN session.
        own_batch = asyncio.run(
            gather_candidates(
                "On which port does payments service run?",
                session_id="triage-1",
                limit=6,
                engine=eng,
                hot_buffer=hb1,
                graph_store=gs,
            )
        )
        own_cm = own_batch.channel_mask
        assert int(((own_cm & BIT_KV) != 0).sum()) > 0, "own-session (triage-1) KV recall must stay positive"
        assert int(((own_cm & BIT_VEC) != 0).sum()) > 0, "own-session (triage-1) VEC recall must stay positive"
        assert int(((own_cm & BIT_GRAPH) != 0).sum()) > 0, "own-session (triage-1) GRAPH recall must stay positive"
        assert "service:payments" in own_batch.keys, f"Expected service:payments in own-session recall {own_batch.keys}"
    finally:
        ex = vars(eng).get("_l0_executor")
        if ex is not None:
            ex.shutdown(wait=False)
