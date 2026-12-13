"""CYKL 1 (P0) — pamięć bez destrukcji w śnie + twarda izolacja sesji (RED -> GREEN).

Kontrakt misji 2026-12-04, Ring 3 (`cognition/sleep_pipeline.py`, `cognition/candidates.py`):
  C1-T1  świeże, jednolite pewnościowo fakty NIE mogą ginąć przez względną gilotynę
         kwantylową `np.quantile(confs, 0.15) + 1e-6` w śnie;
  C1-T2  kompresja MDL dotyczy wyłącznie powtarzalnych klastrów epizodycznych
         (>= 4 elementy, realne podobieństwo) — dwa różne fakty domenowe nie mogą
         zostać skasowane ani zlane do `schema:mdl:*`;
  C1-T3  jawny, nieglobalny `session_id` jest twardą granicą na KAŻDYM kanale recall
         (KV / USearch / graf / HotBuffer / federacja) — `source_type="user_explicit"`
         nie może jej przebić;
  C1-T4  higiena gorącej ścieżki: brak `ast.literal_eval`, brak szytej ścieżki produkcyjnej.

Zero mocków: wyłącznie ręcznie pisane stuby i realne instancje produkcyjnych klas.
"""
from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from atlas_memory.cognition import candidates as cand_mod
from atlas_memory.cognition.sleep_pipeline import MemoryAuditor
from atlas_memory.math.optimization import SalienceDecayEngine
from atlas_memory.spec.models import HotBufferEntry, VectorHit

CONF_HEALTHY = 0.72
SESSION_A = "sess_a"
SESSION_B = "sess_b"
PRIVATE_KEY = "fact:alpha:node_a:note"
PRIVATE_VALUE = "alfa value token one seven"
GLOBAL_KEY = "fact:alpha:node_b:note"
GLOBAL_VALUE = "beta value token two eight"


def _healthy_candidates(n: int = 20) -> list[dict[str, Any]]:
    now = time.time()
    return [
        {
            "key": f"fact:tool:observation_{i}",
            "value": "payload %d " % i + " ".join(f"tok{i}_{j}" for j in range(6)),
            "predicate": "state_value",
            "confidence": CONF_HEALTHY,
            "source_type": "tool_output" if i % 2 == 0 else "external_doc",
            "importance_score": 0.8,
            "access_count": 3,
            "last_accessed": now,
            "timestamp": now,
        }
        for i in range(n)
    ]


@dataclass
class StubKV:
    """Ręczny stub VerifiedKVStore: tylko to, czego dotyka ścieżka śnienia."""

    candidates: list[dict[str, Any]] = field(default_factory=list)

    def get_salience_candidates(self, keys: Any = None, **_kw: Any) -> list[dict[str, Any]]:
        return list(self.candidates)

    async def get_dangling_intents(self) -> list[dict[str, Any]]:
        return []

    async def purge_ephemeral_namespaces(self, **_kw: Any) -> int:
        return 0

    async def get_states(self, keys: Any = None, **_kw: Any) -> dict[str, Any]:
        return {}

    def get_sync(self, key: str) -> Any:
        return None

    def get_all_sync(self, **_kw: Any) -> dict[str, Any]:
        return {}

    def __getattr__(self, name: str) -> Any:
        return lambda *a, **k: None


@dataclass
class StubGraph:
    removed: list[tuple[str, str, str]] = field(default_factory=list)

    async def garbage_collect_orphans(self) -> int:
        return 0

    async def remove_edge(self, subject: str, predicate: str, obj: str) -> bool:
        self.removed.append((subject, predicate, obj))
        return True

    def mark_entity_superseded(self, *_a: Any, **_k: Any) -> None:
        return None


@dataclass
class StubWritePath:
    """Rejestruje KAŻDĄ destrukcję — to jedyny kanał, przez który sen kasuje fakty."""

    deleted: list[tuple[str, str]] = field(default_factory=list)
    written: list[str] = field(default_factory=list)

    async def delete_async(self, key: str, reason: str = "", **_kw: Any) -> dict[str, Any]:
        self.deleted.append((str(key), str(reason)))
        return {"deleted": True}

    def delete(self, key: str, reason: str = "", force: bool = False, **_kw: Any) -> dict[str, Any]:
        self.deleted.append((str(key), str(reason)))
        return {"deleted": True}

    async def write_async(self, record: Any = None, *, key: str | None = None, **_kw: Any) -> dict[str, Any]:
        self.written.append(str(key if key is not None else getattr(record, "subject", record)))
        return {"ok": True}

    def write(self, record: Any = None, *, key: str | None = None, **_kw: Any) -> dict[str, Any]:
        self.written.append(str(key if key is not None else getattr(record, "subject", record)))
        return {"ok": True}

    def commit_relation(self, *a: Any, **k: Any) -> bool:
        return True

    def commit_relations_batch(self, links: Any) -> int:
        return len(list(links or ()))

    def persist_internal_metadata(self, *a: Any, **k: Any) -> None:
        return None


@dataclass
class StubHotBuffer:
    items: list[HotBufferEntry]

    def get_active(self, session_id: str | None = None) -> list[HotBufferEntry]:
        return list(self.items)

    def update(self, *a: Any, **k: Any) -> None:
        return None

    def take_wave(self, limit: int) -> tuple[list[str], int | None]:
        return [], None


@dataclass
class StubVecStore:
    hits: list[VectorHit]
    seen_session_ids: list[Any] = field(default_factory=list)

    async def search_hybrid_async(
        self,
        query: str = "",
        limit: int = 50,
        session_id: Any = None,
        query_vector: Any = None,
        with_vectors: bool = False,
    ) -> list[VectorHit]:
        self.seen_session_ids.append(session_id)
        return list(self.hits)

    def search(self, query: str = "", top_k: int = 50, **_kw: Any) -> list[VectorHit]:
        return list(self.hits)[:top_k]


def _make_auditor() -> tuple[MemoryAuditor, StubKV, StubGraph, StubWritePath]:
    kv = StubKV()
    graph = StubGraph()
    wp = StubWritePath()
    aud = MemoryAuditor(
        graph_store=graph,  # type: ignore[arg-type]
        kv_store=kv,  # type: ignore[arg-type]
        vector_store=None,
        decay_engine=SalienceDecayEngine(),
        write_path=wp,
    )
    return aud, kv, graph, wp


# ---------------------------------------------------------------------------
# C1-T1 — koniec gilotyny kwantylowej w śnie
# ---------------------------------------------------------------------------
def test_c1_sleep_preserves_twenty_uniformly_healthy_facts() -> None:
    aud, kv, _graph, wp = _make_auditor()
    cands = _healthy_candidates(20)
    kv.candidates = cands
    keys = {str(c["key"]) for c in cands}

    stats = asyncio.run(aud.run_sleep_cycle_consolidation(touched_keys=keys))

    assert int(stats.records_analyzed) == 20
    assert wp.deleted == [], f"sleep destroyed healthy facts: {wp.deleted}"


# ---------------------------------------------------------------------------
# C1-T2 — bezpieczna kompresja MDL
# ---------------------------------------------------------------------------
def test_c1_mdl_compression_never_merges_two_distinct_domain_facts() -> None:
    now = time.time()
    a = {
        "key": PRIVATE_KEY,
        "value": PRIVATE_VALUE,
        "confidence": CONF_HEALTHY,
        "source_type": "tool_output",
        "timestamp": now,
    }
    b = {
        "key": GLOBAL_KEY,
        "value": GLOBAL_VALUE,
        "confidence": CONF_HEALTHY,
        "source_type": "external_doc",
        "timestamp": now,
    }
    aud, _kv, _graph, wp = _make_auditor()
    from atlas_memory.substrate.arrow_causal import kv_rows_to_arrow

    res = aud.compress_episodic_clusters_mdl(kv_rows_to_arrow([a, b]))

    assert int(res.get("mdl_episodes_compressed", 0)) == 0, res
    assert list(res.get("schemas") or []) == [], res
    assert wp.deleted == [], f"MDL deleted distinct domain facts: {wp.deleted}"


# ---------------------------------------------------------------------------
# C1-T3 — twarda izolacja session_id na wszystkich kanałach
# ---------------------------------------------------------------------------
def _private_meta() -> dict[str, Any]:
    return {"session_id": SESSION_A, "source_type": "user_explicit"}


def _gather(session_id: str, vec_store: StubVecStore) -> list[dict[str, Any]]:
    hot_item = HotBufferEntry(
        key=PRIVATE_KEY,
        value=PRIVATE_VALUE,
        metadata=_private_meta(),
        confidence=CONF_HEALTHY,
        timestamp=time.time(),
    )
    kv_row = {"value": PRIVATE_VALUE, "metadata": _private_meta()}
    return asyncio.run(
        cand_mod.gather_candidates(
            query="alpha note",
            session_id=session_id,
            limit=25,
            hot_buffer=StubHotBuffer([hot_item]),
            vector_store=vec_store,
            graph_store=None,
            kv_store=None,
            precomputed_kv={PRIVATE_KEY: kv_row},
            include_internal=True,
        )
    )


def test_c1_durable_source_type_must_not_punch_a_hole_in_session_isolation() -> None:
    assert cand_mod._is_durable_cross_session_record(PRIVATE_KEY, _private_meta()) is False, (
        "user_explicit with an explicit session_id bypasses is_session_accessible()"
    )
    assert cand_mod._is_durable_cross_session_record(
        GLOBAL_KEY, {"session_id": "hermes_persistent", "source_type": "user_explicit"}
    ) is True
    assert cand_mod._is_durable_cross_session_record(GLOBAL_KEY, {"source_type": "user_explicit"}) is True


def test_c1_private_fact_is_invisible_to_other_and_default_sessions() -> None:
    vec = StubVecStore([VectorHit(key=PRIVATE_KEY, kv_key=PRIVATE_KEY, text=PRIVATE_VALUE, metadata=_private_meta(), session_id=SESSION_A, score=0.91)])
    for intruder in (SESSION_B, "hermes_default", ""):
        out = _gather(intruder, vec)
        keys = {str(c["key"]) for c in out}
        assert PRIVATE_KEY not in keys, f"private fact leaked through a channel for session {intruder!r}"
    assert None not in vec.seen_session_ids, "vector channel queried without the session boundary"


def test_c1_private_fact_is_visible_to_its_own_session() -> None:
    vec = StubVecStore([VectorHit(key=PRIVATE_KEY, kv_key=PRIVATE_KEY, text=PRIVATE_VALUE, metadata=_private_meta(), session_id=SESSION_A, score=0.91)])
    out = _gather(SESSION_A, vec)
    keys = {str(c["key"]) for c in out}
    assert PRIVATE_KEY in keys, "positive control failed: own session cannot see its fact"


def test_c1_global_fact_is_visible_to_both_sessions() -> None:
    meta = {"session_id": "hermes_persistent", "source_type": "user_explicit"}
    hot = [HotBufferEntry(key=GLOBAL_KEY, value=GLOBAL_VALUE, metadata=meta, confidence=CONF_HEALTHY, timestamp=time.time())]
    hit = [VectorHit(key=GLOBAL_KEY, kv_key=GLOBAL_KEY, text=GLOBAL_VALUE, metadata=meta, session_id="hermes_persistent", score=0.9)]
    for sess in (SESSION_A, SESSION_B):
        out = asyncio.run(
            cand_mod.gather_candidates(
                query="alpha note",
                session_id=sess,
                limit=25,
                hot_buffer=StubHotBuffer(hot),
                vector_store=StubVecStore(hit),
                graph_store=None,
                kv_store=None,
                precomputed_kv={GLOBAL_KEY: {"value": GLOBAL_VALUE, "metadata": meta}},
                include_internal=True,
            )
        )
        keys = {str(c["key"]) for c in out}
        assert GLOBAL_KEY in keys, f"global record hidden from session {sess!r}"


# ---------------------------------------------------------------------------
# C1-T4 — higiena candidates.py
# ---------------------------------------------------------------------------
def test_c1_candidates_hot_path_has_no_ast_and_no_hardcoded_prod_path() -> None:
    src = Path(cand_mod.__file__).read_text(encoding="utf-8")
    assert "literal_eval" not in src, "ast.literal_eval still used on the hot path"
    assert 'Path.home() / ".hermes" / "atlas"' not in src, "production data dir hardcoded instead of resolve_atlas_data_root()"
    assert "resolve_atlas_data_root" in src


def test_c1_parse_fact_dict_is_deterministic_json() -> None:
    payload = {"subject": "fact:alpha:x", "predicate": "state_value", "value": 12}
    assert cand_mod._parse_fact_dict(json.dumps(payload)) == payload
    assert cand_mod._parse_fact_dict("not a dict") == "not a dict"
    assert cand_mod._parse_fact_dict("") is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", "--no-header", "-p", "no:cacheprovider"]))
