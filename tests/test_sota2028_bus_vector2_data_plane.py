"""Vector 2/3 zero-copy Data Plane & AST Rules 13-14 tests (real stores in tmp_path).

Verifies:
1. AST Purity Gate Rules 13 (``hot_path_pingpong``) and 14 (``raw_vector_truncation``)
   catch intentional regressions and accept declared boundary / non-vector tags.
2. ``LatentState.vector`` stores 1D C-contiguous ``np.ndarray[np.float32]`` and drives
   ``JEPALatentBuffer`` + ``project_vector_orthonormal`` cleanly without ``.tolist()``.
3. Columnar recall flow: ``CandidateSoABatch`` -> ``candidate_soa_to_arrow`` (matching
   ``CANDIDATE_SOA_ARROW_SCHEMA``) -> ``pack_knapsack_01_soa`` -> frozen ``RecallReceipt``
   -> ``recall_receipt_to_wire`` (without leaking Arrow tables onto wire).
4. ``OedProbeRecommendation`` without dict shims (``select_next_oed_probe_for_sensing``,
   ``maybe_inject_oed_probe``).
5. NOTEARS ``discover_causal_dag`` / ``discover_and_inject_from_buffer`` returning a
   ``pa.Table`` conforming strictly to ``CAUSAL_EDGE_ARROW_SCHEMA``.
6. Sleep ``compress_episodic_clusters_mdl(pa.Table)`` rejecting loose dicts and
   ``MemoryAuditor.run_sleep_cycle_consolidation`` returning frozen ``SleepCycleReceipt``.
7. Micro-latency sanity test for columnar ``candidate_soa_to_arrow`` + ``pack_knapsack_01_soa``.
"""
from __future__ import annotations

import asyncio
import pathlib
import sys
import time
import types

import numpy as np
import pyarrow as pa
import pytest

from atlas_memory.cognition.active_sensing import ActiveSensingEngine
from atlas_memory.cognition.oed_loop import maybe_inject_oed_probe, select_next_oed_probe_for_sensing
from atlas_memory.cognition.read_pipeline import PrefetchEngine
from atlas_memory.cognition.render import pack_knapsack_01_soa
from atlas_memory.cognition.sleep_pipeline import MemoryAuditor
from atlas_memory.math.causal_discovery import InterventionalCausalDiscoveryEngine
from atlas_memory.math.dynamics import JEPALatentBuffer
from atlas_memory.math.manifolds import project_vector_orthonormal
from atlas_memory.spec.bus import (
    BUS_TOPOLOGY,
    CausalEdge,
    OedProbeRecommendation,
    RecallReceipt,
    SleepCycleReceipt,
    recall_receipt_to_wire,
    sleep_receipt_to_wire,
)
from atlas_memory.spec.contracts import EpistemicInquiryEnvelope
from atlas_memory.spec.models import ActionPlan, CandidateSoABatch, LatentState
from atlas_memory.substrate.arrow_causal import (
    CANDIDATE_SOA_ARROW_SCHEMA,
    CAUSAL_EDGE_ARROW_SCHEMA,
    candidate_soa_to_arrow,
    kv_rows_to_arrow,
)
from atlas_memory.substrate.graph_store import LadybugGraphStore
from atlas_memory.substrate.kv_wal import VerifiedKVStore
from atlas_memory.substrate.vector_index import USearchVectorStore
from atlas_memory.substrate.write_path import EpistemicWritePath

_SCRIPTS_DIR = pathlib.Path(__file__).resolve().parents[1] / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import ast_purity  # noqa: E402


def test_ast_rule13_hot_path_pingpong_rejects_and_allows_declared_boundary() -> None:
    bad = (
        "def encode_step(vec, obj):\n"
        "    a = vec.tolist()\n"
        "    b = obj.model_dump()\n"
        "    c = obj.to_dict()\n"
        "    d = asdict(obj)\n"
        "    return a, b, c, d\n"
    )
    hits = ast_purity.scan_hot_path_pingpong_source(bad, "math/sample.py")
    assert len(hits) == 4, hits

    allowed = (
        "def serialize_out(vec, obj):\n"
        "    a = vec.tolist()  # Boundary serialize: C++ ctypes\n"
        "    b = obj.to_dict()  # Boundary serialize: JSON dump\n"
        "    return a, b\n"
    )
    assert ast_purity.scan_hot_path_pingpong_source(allowed, "substrate/sample.py") == []
    assert ast_purity.scan_hot_path_pingpong_source(bad, "runtime/rpc.py") == []


def test_ast_rule14_raw_vector_truncation_rejects_and_allows_digest_and_tag() -> None:
    bad = "def project(v):\n    return v[:32], v[:64]\n"
    hits = ast_purity.scan_raw_vector_truncation_source(bad, "cognition/sample.py")
    assert len(hits) == 2, hits

    allowed = (
        "def preview(digest_obj, query):\n"
        "    h = digest_obj.hexdigest()[:32]\n"
        "    p = query[:64]  # Non-vector slice: log preview\n"
        "    return h, p\n"
    )
    assert ast_purity.scan_raw_vector_truncation_source(allowed, "cognition/sample.py") == []


@pytest.mark.requires_encoder
def test_latent_state_float32_c_contiguous_and_jepa_roundtrip(tmp_path: pathlib.Path) -> None:
    raw = np.arange(BUS_TOPOLOGY.LATENT_DIM, dtype=np.float64) + 1.0
    raw = raw / np.linalg.norm(raw)
    st = LatentState(dimension=BUS_TOPOLOGY.LATENT_DIM, vector=raw, enforce_unit_sphere=True)
    assert isinstance(st.vector, np.ndarray)
    assert st.vector.dtype == np.float32
    assert st.vector.flags["C_CONTIGUOUS"]
    assert st.vector.shape == (BUS_TOPOLOGY.LATENT_DIM,)
    assert abs(float(np.linalg.norm(st.vector)) - 1.0) < 1e-5

    proj = project_vector_orthonormal(np.ones(512, dtype=np.float64), target_dim=BUS_TOPOLOGY.LATENT_DIM)
    assert isinstance(proj, np.ndarray) and proj.dtype == np.float32 and proj.flags["C_CONTIGUOUS"]

    buf = JEPALatentBuffer(state_dim=BUS_TOPOLOGY.LATENT_DIM, action_dim=16, seed=7)
    tr = buf.predict_transition(st, ActionPlan(name="inspect", parameters={"target": "sensor"}))
    assert isinstance(tr.predicted_state.vector, np.ndarray) and tr.predicted_state.vector.dtype == np.float32
    assert tr.predicted_state.vector.flags["C_CONTIGUOUS"]
    assert buf.persist_state(tmp_path) is True
    buf2 = JEPALatentBuffer(state_dim=BUS_TOPOLOGY.LATENT_DIM, action_dim=16, seed=7)
    assert buf2.hydrate_state(tmp_path) is True
    assert isinstance(buf2.current_state.vector, np.ndarray) and buf2.current_state.vector.dtype == np.float32


def test_columnar_recall_knapsack_soa_and_recall_receipt(tmp_path: pathlib.Path) -> None:
    kv = VerifiedKVStore(db_path=str(tmp_path / "rec_kv.db"), audit_db_path=str(tmp_path / "rec_audit.db"))
    gs = LadybugGraphStore(db_path=str(tmp_path / "rec_graph"))
    vec = USearchVectorStore(location=str(tmp_path / "rec_vec"), dimension=BUS_TOPOLOGY.STIEFEL_DIM)
    try:
        wp = EpistemicWritePath(kv_store=kv, graph_store=gs, vector_store=vec)
        wp.write(
            key="fact:tank:salinity",
            value="Salinity target is 1.025 PSU for reef tank",
            confidence=0.95,
            metadata={"subject": "tank", "predicate": "salinity", "object": "1.025 PSU"},
        )
        pe = PrefetchEngine(engine=types.SimpleNamespace(kv=kv, graph=gs, vector_store=vec, write_path=wp))
        receipt = asyncio.run(pe.execute({"query": "tank salinity 1.025", "force": True, "limit": 5}))
        assert isinstance(receipt, RecallReceipt)
        assert isinstance(receipt.candidate_table, pa.Table)
        assert receipt.candidate_table.schema.equals(CANDIDATE_SOA_ARROW_SCHEMA)
        assert receipt.count >= 1
        wire = recall_receipt_to_wire(receipt)
        assert "candidate_table" not in wire
        assert wire["status"] == "ok" and wire["count"] == receipt.count
    finally:
        gs.close()
        kv.close_sync()


def test_oed_probe_recommendation_zero_dict_shim(tmp_path: pathlib.Path) -> None:
    gs = LadybugGraphStore(db_path=str(tmp_path / "oed_g"))
    try:
        gs.commit_relations_batch_sync([
            CausalEdge(source="PumpWear", target="FlowDrop", weight=0.9, predicate="CAUSES"),
            CausalEdge(source="FlowDrop", target="TempRise", weight=0.85, predicate="CAUSES"),
        ])
        sensing = ActiveSensingEngine()
        sensing.open_inquiry(EpistemicInquiryEnvelope(
            inquiry_id="inq:pump", uncertainty_type="EPISTEMIC_GAP",
            missing_or_conflicting_entities=("PumpWear", "FlowDrop"),
            expected_info_gain_nats=0.9, disambiguating_probe="Check PumpWear", query="TempRise",
        ))
        eng = types.SimpleNamespace(graph=gs)
        rec = select_next_oed_probe_for_sensing(sensing, engine=eng, u_epist_nats=1.2, regime="EXPLORING")
        assert isinstance(rec, OedProbeRecommendation)
        updated = maybe_inject_oed_probe(
            RecallReceipt(status="ok", query="TempRise", context_block="ctx"),
            sensing=sensing, engine=eng, u_epist_nats=1.2, regime="EXPLORING",
        )
        assert isinstance(updated, RecallReceipt)
        assert isinstance(updated.oed_next_probe, OedProbeRecommendation)
        assert "[OED:NEXT_PROBE]" in updated.context_block
        wire = recall_receipt_to_wire(updated)
        assert isinstance(wire["oed_next_probe"], dict) and wire["oed_next_probe"]["target"] == rec.target and len(rec.target) > 0
    finally:
        gs.close()


def test_notears_and_sleep_arrow_data_plane(tmp_path: pathlib.Path) -> None:
    rng = np.random.default_rng(12)
    t_steps = 48
    x = rng.normal(size=t_steps)
    y = np.zeros(t_steps)
    y[1:] = 0.85 * x[:-1] + 0.1 * rng.normal(size=t_steps - 1)
    mat = np.column_stack([x, y, rng.normal(size=t_steps), rng.normal(size=t_steps)]).astype(np.float64)
    disc = InterventionalCausalDiscoveryEngine()
    edge_tbl, _h = disc.discover_causal_dag(mat, ["entity:Alpha", "entity:Beta", "entity:Noise1", "entity:Noise2"], require_grounded_entities=True)
    assert isinstance(edge_tbl, pa.Table)
    assert edge_tbl.schema.equals(CAUSAL_EDGE_ARROW_SCHEMA)
    inj_tbl, _h2, _wf = disc.discover_and_inject_from_buffer(mat.astype(np.float32))
    assert isinstance(inj_tbl, pa.Table) and inj_tbl.schema.equals(CAUSAL_EDGE_ARROW_SCHEMA)

    kv = VerifiedKVStore(db_path=str(tmp_path / "sl_kv.db"), audit_db_path=str(tmp_path / "sl_audit.db"))
    gs = LadybugGraphStore(db_path=str(tmp_path / "sl_g"))
    vec = USearchVectorStore(location=str(tmp_path / "sl_vec"), dimension=BUS_TOPOLOGY.STIEFEL_DIM)
    try:
        wp = EpistemicWritePath(kv_store=kv, graph_store=gs, vector_store=vec)
        aud = MemoryAuditor(gs, kv, vec, write_path=wp)
        with pytest.raises(TypeError, match="pa.Table"):
            aud.compress_episodic_clusters_mdl([{"key": "a", "value": "b"}])  # type: ignore[arg-type]
        snap = kv_rows_to_arrow([{"key": "fact:sl:one", "value": "alpha", "confidence": 0.9, "source_type": "user_explicit"}])
        mdl_res = aud.compress_episodic_clusters_mdl(snap)
        assert mdl_res["mdl_episodes_compressed"] == 0

        kv.set_state_sync("fact:sleep:check", "stable value", confidence=0.9, metadata={"source_type": "user_explicit"})
        receipt = asyncio.run(aud.run_sleep_cycle_consolidation())
        assert isinstance(receipt, SleepCycleReceipt)
        assert receipt.records_analyzed >= 1
        wire = sleep_receipt_to_wire(receipt)
        assert wire["status"] == receipt.status and "records_analyzed" in wire
    finally:
        gs.close()
        kv.close_sync()


@pytest.mark.slow  # Latency bound (<15ms) is hardware-specific; measured on reference workstations via `pixi run test:slow`.
def test_columnar_recall_micro_latency_sanity() -> None:
    cands = [
        {
            "key": f"fact:bench:k{i}",
            "subject": f"bench_subj_{i}",
            "predicate": "measured",
            "object": f"Benchmark measurement payload value {i} with reef telemetry",
            "score": 0.9 - (i * 0.004),
            "confidence": 0.85,
            "timestamp": 1_700_000_000.0 + i,
            "source_type": "user_explicit",
        }
        for i in range(100)
    ]
    batch = CandidateSoABatch.from_candidates(cands)
    t0 = time.perf_counter()
    tbl = candidate_soa_to_arrow(batch)
    sel_idx, tot_tok = pack_knapsack_01_soa(batch, list(range(len(batch))), budget=800, query="reef telemetry")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert tbl.num_rows == 100 and tbl.schema.equals(CANDIDATE_SOA_ARROW_SCHEMA)
    assert len(sel_idx) >= 5 and 0 < tot_tok <= 800
    assert elapsed_ms < 15.0, f"Columnar recall Arrow + SoA knapsack took {elapsed_ms:.2f}ms"
