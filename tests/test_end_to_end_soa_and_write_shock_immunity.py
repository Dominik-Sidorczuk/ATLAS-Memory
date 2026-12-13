"""V279 Audit: End-to-End Columnar SoA Pipeline & Live UDS Write-Shock Immunity."""
from __future__ import annotations

import statistics
import time

import numpy as np
import pytest

from atlas_memory.cognition.read_pipeline import evaluate_gate
from atlas_memory.math.optimization import TensorRetrievalFuser, score_bm25_soa
from atlas_memory.spec.models import BIT_GRAPH, BIT_KV, BIT_VEC, CandidateSoABatch

# CANONICAL_SLOW (konsolidacja 2026-12-03): ciężki kontrakt e2e — poza domyślnym `pixi run test`.
pytestmark = pytest.mark.slow


def test_soa_pipeline_zero_intermediate_materialization() -> None:
    """gather -> score_bm25_soa -> TensorRetrievalFuser.fuse_soa -> evaluate_gate stays in CandidateSoABatch."""
    n = 64
    rng = np.random.default_rng(42)
    batch = CandidateSoABatch(
        keys=[f"fact:soa:{i}" for i in range(n)],
        vectors=rng.standard_normal((n, 64)).astype(np.float32),
        raw_dense=rng.uniform(0.05, 0.90, n).astype(np.float32),
        raw_bm25=np.zeros(n, dtype=np.float32),
        raw_ppr=rng.uniform(0.0, 0.4, n).astype(np.float32),
        confidences=np.ones(n, dtype=np.float32),
        timestamps=np.full(n, time.time(), dtype=np.float64),
        cpof_severities=np.zeros(n, dtype=np.float32),
        token_counts=rng.integers(12, 60, n, dtype=np.int32),
        channel_mask=np.full(n, BIT_KV | BIT_VEC | BIT_GRAPH, dtype=np.uint8),
        subjects=[f"entity_{i}" for i in range(n)],
        predicates=["has_property"] * n,
        objects=["quantum topological verification" if i == 0 else f"payload value {i}" for i in range(n)],
        sources=["kv"] * n,
        epistemic_statuses=["active"] * n,
        metadata_list=[{} for _ in range(n)],
        fused_scores=np.zeros(n, dtype=np.float32),
        platt_dense=np.zeros(n, dtype=np.float32),
        b_jepa=np.zeros(n, dtype=np.float32),
        b_ttt=np.zeros(n, dtype=np.float32),
        cpof_pen=np.zeros(n, dtype=np.float32),
        delta_syn=np.zeros(n, dtype=np.float32),
        winner_indices=np.zeros(0, dtype=np.int32),
        records=[],
    )
    batch.raw_dense[0] = 0.92
    score_bm25_soa("quantum topological verification", batch)
    assert float(batch.raw_bm25[0]) > 0.0

    t0 = time.perf_counter()
    winners = TensorRetrievalFuser.fuse_soa(batch, token_budget=1500)
    fuse_ms = (time.perf_counter() - t0) * 1000.0
    assert fuse_ms < 0.8, f"fuse_soa took {fuse_ms:.3f} ms (>= 0.8 ms)"
    assert len(winners) > 0
    assert batch.records == [], "SoA pipeline must not allocate intermediate records list"

    gate = evaluate_gate("quantum topological verification", batch)
    assert gate.should_retrieve is True


def test_live_uds_write_shock_immunity_10_pairs(isolated_uds_daemon) -> None:
    """10 alternating remember -> immediate recall pairs (no dedup cache hit) on isolated UDS daemon."""
    h = isolated_uds_daemon.rpc("ping", {})
    assert h.get("result") == {"status": "ok"}

    # Warmup (recall + remember so ONNX/Ladybug/Numba caches are hot)
    isolated_uds_daemon.rpc("recall", {"query": "warmup v279 probe", "session_id": "v279-shock", "limit": 5})
    isolated_uds_daemon.rpc("remember", {"key": "fact:v279:warmup", "value": "V279 warmup token", "session_id": "v279-shock"})
    isolated_uds_daemon.rpc("delete", {"key": "fact:v279:warmup", "force": True})

    rem_lat: list[float] = []
    write_span_lat: list[float] = []
    rec_lat: list[float] = []
    created_keys: list[str] = []
    try:
        for i in range(10):
            key = f"fact:v279:shock:{i}:{int(time.time() * 1000)}"
            val = f"V279 write shock verification token alpha_{i} beta_{i * 3}"
            created_keys.append(key)

            t0 = time.perf_counter()
            r_rem = isolated_uds_daemon.rpc("remember", {"key": key, "value": val, "session_id": "v279-shock"})
            rem_lat.append((time.perf_counter() - t0) * 1000.0)
            assert "result" in r_rem, r_rem
            spans = (r_rem["result"] or {}).get("spans_ms") or {}
            if spans:
                write_span_lat.append(float(sum(spans.values())))

            t1 = time.perf_counter()
            r_rec = isolated_uds_daemon.rpc("recall", {
                "query": f"alpha_{i} beta_{i * 3} shock verification",
                "session_id": "v279-shock",
                "limit": 5,
            })
            rec_lat.append((time.perf_counter() - t1) * 1000.0)
            assert "result" in r_rec, r_rec
    finally:
        for key in created_keys:
            isolated_uds_daemon.rpc("delete", {"key": key, "force": True})

    med_rem = statistics.median(rem_lat)
    med_rec = statistics.median(rec_lat)
    assert med_rec < 18.0, f"Post-write recall median {med_rec:.2f} ms >= 18.0 ms ({rec_lat})"
    if write_span_lat:
        med_write = statistics.median(write_span_lat)
        assert med_write < 30.0, f"Write-pipeline spans median {med_write:.2f} ms >= 30.0 ms"
    assert med_rem < 45.0, f"Remember E2E UDS median {med_rem:.2f} ms >= 45.0 ms ({rem_lat})"
