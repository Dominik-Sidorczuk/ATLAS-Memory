"""Cycle M3 RED/GREEN suite: live PPR, MCTS planner, PAVA bounds, and salience/streaming coherence."""
from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from atlas_memory.math.inference import (
    BayesianPrecisionTensor,
    CalibrationEngine,
    IsotonicCalibrator,
    refit_calibration_engine,
    select_epistemic_decision,
)
from atlas_memory.math.mcts import LatentMCTSPlanner
from atlas_memory.math.optimization import (
    Bm25LexicalStrategy,
    SalienceDecayEngine,
    TensorRetrievalFuser,
    verify_schema_query_mi,
)
from atlas_memory.math.ppr import (
    HippoRAG2PPR,
    _PPRSnapshotStore,
    fetch_graph_ppr_candidates,
    try_incremental_graph_update,
)
from atlas_memory.math.streaming import OnlineDriftMonitor
from atlas_memory.math.ttt import TTTLayer
from atlas_memory.spec.contracts import CalibrationPairEnvelope
from atlas_memory.spec.models import EpistemicSource, MemoryRecord
from atlas_memory.spec.paths import get_config
from atlas_memory.spec.protocols import bind_calibration_source, get_calibration_source
from atlas_memory.substrate.kv_wal import VerifiedKVStore
from atlas_memory.substrate.ram_graph import AtlasMultiDiGraph
from atlas_memory.substrate.vector_index import USearchVectorStore, build_encoder, load_vector_backend
from atlas_memory.substrate.write_path import EpistemicWritePath


class _InlineCalibrationSource:
    """Real CalibrationSource implementation backed by in-memory envelopes (no mocks)."""

    def __init__(self, pairs: list[CalibrationPairEnvelope]) -> None:
        self._pairs = pairs

    def read_calibration_pairs(
        self,
        metrics_path: str | None = None,
        *,
        window_s: float = 0.0,
        tail_bytes: int = 0,
        max_records: int = 50_000,
    ) -> tuple[list[CalibrationPairEnvelope], dict[str, int]]:
        del metrics_path, window_s, tail_bytes
        rows = self._pairs[:max_records]
        return rows, {"records": len(rows), "used": len(rows), "dropped": 0, "bad_lines": 0, "missing": 0}


@pytest.mark.requires_encoder
def test_m3_t1_ppr_live_mutation_parity_lock_and_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    """M3-T1: 1-mutation live PPR visibility, no duplicate rx edges, numpy parity, axiom refresh, delta cache invalidation & beta config."""
    monkeypatch.setenv("ATLAS_HIPPORAG", "1")
    g = AtlasMultiDiGraph()
    g.add_edge("AlphaRouter", "BetaQueue", predicate="causes", confidence=0.90)
    g.add_edge("BetaQueue", "GammaCache", predicate="triggers", confidence=0.85)
    g.add_node("passage:p1", type="passage", source_key="fact:alpha", text="AlphaRouter feeds BetaQueue", session_id="global")
    g.add_edge("passage:p1", "AlphaRouter", predicate="CONTAINS", weight=1.0)
    g.clear_pending_ppr_deltas()

    ppr = HippoRAG2PPR(damping=0.85, max_iter=150, tol=1e-9)
    res0 = ppr.run("AlphaRouter BetaQueue", g, top_k=10, backend="igraph")
    assert res0.latency_ms > 0.0
    assert "AlphaRouter" in res0.node_scores and "DeltaShard" not in res0.node_scores

    # 1. Single edge mutation (delta rev == 1 << 64) MUST become immediately visible
    g.add_edge("GammaCache", "DeltaShard", predicate="causes", confidence=0.92)
    res1 = ppr.run("AlphaRouter BetaQueue", g, top_k=10, backend="igraph")
    assert "DeltaShard" in res1.node_scores and res1.node_scores["DeltaShard"] > 0.0

    # 2. Updating same edge with higher weight MUST NOT add duplicate parallel edges in rx_graph; numpy parity <= 1e-5
    edges_before = ppr._cached_ig_graph.num_edges()
    g.add_edge("GammaCache", "DeltaShard", predicate="causes", confidence=0.99)
    sig_upd = (
        int(g.number_of_nodes()),
        int(g.number_of_edges()),
        int(g.revision),
        ppr.synonym_weight,
        ppr.contains_weight,
    )
    updated = try_incremental_graph_update(ppr, g, sig_upd, int(g.revision))
    assert updated is True
    assert ppr._cached_ig_graph.num_edges() == edges_before

    res_rx = ppr.run("AlphaRouter", g, top_k=10, backend="igraph")
    res_np = ppr.run("AlphaRouter", g, top_k=10, backend="numpy")
    all_keys = set(res_rx.node_scores) | set(res_np.node_scores)
    l1_diff = sum(abs(res_rx.node_scores.get(k, 0.0) - res_np.node_scores.get(k, 0.0)) for k in all_keys)
    assert l1_diff <= 1e-5, f"rustworkx vs numpy L1={l1_diff:.2e} > 1e-5"

    # 3. Incremental rule:* node MUST refresh _cached_axiom_indices
    g.add_edge("AlphaRouter", "rule:alpha_safety", predicate="follows", confidence=0.95)
    ppr.run("AlphaRouter safety", g, top_k=10, backend="igraph")
    rule_idx = ppr._cached_node_to_idx["rule:alpha_safety"]
    assert rule_idx in ppr._cached_axiom_indices

    # 4. fetch_graph_ppr_candidates invalidates cache when _pending_ppr_added_edges is non-empty
    store = _PPRSnapshotStore(g, g, int(g.revision))
    cands_a = fetch_graph_ppr_candidates(store, "AlphaRouter", limit=10)
    assert isinstance(cands_a, list) and hasattr(store, "_ppr_engine")
    cache_dict = store._ppr_engine._ppr_result_cache
    c_key = next(iter(cache_dict))
    cache_dict[c_key] = [{"key": "__STALE_SENTINEL__"}]
    g.add_edge("DeltaShard", "EpsilonSink", predicate="triggers", confidence=0.90)
    assert len(g._pending_ppr_added_edges) > 0
    cands_b = fetch_graph_ppr_candidates(store, "AlphaRouter", limit=10)
    assert all(c.get("key") != "__STALE_SENTINEL__" for c in cands_b)

    # 5. ppr_beta_tunnel reads from get_config() instead of ignoring config
    base_cfg = get_config()
    cfg_low = SimpleNamespace(**{**base_cfg.model_dump(), "ppr_beta_tunnel": 0.01})
    cfg_high = SimpleNamespace(**{**base_cfg.model_dump(), "ppr_beta_tunnel": 0.45})
    monkeypatch.setattr("atlas_memory.math.ppr.get_config", lambda: cfg_low)
    ppr_low = HippoRAG2PPR(damping=0.85, max_iter=150, tol=1e-9)
    r_low = ppr_low.run("AlphaRouter alpha_safety rule", g, top_k=10, backend="igraph")
    monkeypatch.setattr("atlas_memory.math.ppr.get_config", lambda: cfg_high)
    ppr_high = HippoRAG2PPR(damping=0.85, max_iter=150, tol=1e-9)
    r_high = ppr_high.run("AlphaRouter alpha_safety rule", g, top_k=10, backend="igraph")
    assert r_high.node_scores["rule:alpha_safety"] > r_low.node_scores["rule:alpha_safety"]


@pytest.mark.requires_encoder
def test_m3_t2_mcts_case_safe_hazards_vector_keys_safety_cap_and_threads(tmp_path: Path) -> None:
    """M3-T2: Mixed-case hazard hydration parity, pre-search HAZARD_SAFETY_CAP, USearch kv_key collection & thread-safety."""
    kv = VerifiedKVStore(db_path=str(tmp_path / "kv.db"), audit_db_path=str(tmp_path / "audit.db"))
    planner1 = LatentMCTSPlanner(kv_store=kv)
    h1 = planner1.update_action_credit("RestartGateway", success=False, actual_cost=0.95)
    h2 = planner1.update_action_credit("RestartGateway", success=False, actual_cost=0.95)
    assert h2 >= h1 and h2 >= LatentMCTSPlanner.HAZARD_SAFETY_CAP

    # Fresh planner hydrated from same KV store must keep >= CAP under mixed case
    planner2 = LatentMCTSPlanner(kv_store=kv)
    est = planner2.action_hazard_estimate("RestartGateway")
    assert est >= LatentMCTSPlanner.HAZARD_SAFETY_CAP, f"Expected hydrated hazard >= 0.60, got {est}"

    res = planner2.plan(
        entity="Gateway",
        action="RestartGateway",
        depth=2,
        n_sims=24,
        preselected_candidates=["inspect Gateway"],
        emit_pulse=False,
    )
    assert "RestartGateway" not in res.optimal_policy_actions
    assert "RestartGateway" not in res.action_hazard_map

    # Real USearchVectorStore + ONNX encoder + EpistemicWritePath -> _collect_vector_candidates returns kv_key
    enc = build_encoder(load_vector_backend())
    vs = USearchVectorStore(location=str(tmp_path / "vec"), dimension=512, encoder=enc)
    wp = EpistemicWritePath(kv_store=kv, vector_store=vs)
    wp.write("GatewayPrimary", "Gateway primary routing hub", confidence=0.95, session_id="global")
    wp.write("GatewayFailover", "Gateway primary routing failover handler", confidence=0.95, session_id="global")

    planner_vec = LatentMCTSPlanner(vector_store=vs, kv_store=kv)
    vec_cands: list[str] = []
    planner_vec._collect_vector_candidates("GatewayPrimary", vec_cands)
    assert "GatewayFailover" in vec_cands, f"Expected real kv_key 'GatewayFailover', got {vec_cands}"

    # 6-thread concurrent plan() + update_action_credit() race check
    errors: list[BaseException] = []

    def _worker(tid: int) -> None:
        try:
            for step in range(8):
                act = f"WorkerAction_{tid % 2}_{step % 2}"
                planner2.update_action_credit(act, success=(step % 2 == 0), actual_cost=0.4)
                p_res = planner2.plan(
                    entity="Gateway",
                    action=act,
                    depth=2,
                    n_sims=16,
                    preselected_candidates=["inspect Gateway"],
                )
                assert p_res.optimal_policy_actions
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(idx,)) for idx in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, f"Concurrent MCTS planner errors: {errors}"


def test_m3_t3_inference_pava_strict_knots_global_bounds_and_precision_trap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M3-T3: Strictly increasing rounded PAVA knots, global threshold bounds clamp, trap-safe PrecisionTensor, flat OOD."""
    # 1. Clustered scores around 0.5000 where round(x, 4) would collapse consecutive knots
    dense_scores = np.linspace(0.500001, 0.500049, 60)
    dense_labels = np.array([1.0 if i >= 30 else 0.0 for i in range(60)], dtype=np.float64)
    cal = IsotonicCalibrator()
    cal.fit(dense_scores, dense_labels, n_bins=12)
    cal.n_samples = 60
    assert len(cal.knots_x) >= 1
    if len(cal.knots_x) > 1:
        assert np.all(np.diff(np.asarray(cal.knots_x, dtype=np.float64)) > 0.0)
    payload = cal.to_dict()
    payload["version"] = "pava-test"
    violations = CalibrationEngine.bounds_guard(payload)
    assert "knots_not_strictly_increasing" not in violations

    # 2. refit_calibration_engine() where unconstrained optimal threshold = 0.95 (> _global upper bound 0.90)
    pairs = [
        CalibrationPairEnvelope(
            score=0.955 + 0.001 * (i % 10),
            label=1.0,
            query_type="prose",
            provenance="exact",
        )
        for i in range(30)
    ] + [
        CalibrationPairEnvelope(
            score=0.80 + 0.004 * (i % 25),
            label=0.0,
            query_type="prose",
            provenance="exact",
        )
        for i in range(30)
    ]
    prev_src = get_calibration_source()
    bind_calibration_source(_InlineCalibrationSource(pairs))
    art_path = tmp_path / "calibration_artifact.json"
    try:
        eng = CalibrationEngine(enabled=True)
        res = refit_calibration_engine(eng, art_path, min_samples=20, min_typed_samples=10)
        assert res["status"] == "committed", f"Refit rejected: {res}"
        assert float(res["optimal_threshold"]) <= CalibrationEngine.HARD_THRESHOLD_BOUNDS["_global"][1]
        ok_art, art_v = CalibrationEngine.validate_artifact(art_path)
        assert ok_art and not art_v
    finally:
        bind_calibration_source(prev_src)

    # 3. Trap-guarded BayesianPrecisionTensor.persist_state() & 6-thread record_prediction_error()
    monkeypatch.setenv("ATLAS_STRICT_WRITE_TRAP", "1")
    kv = VerifiedKVStore(db_path=str(tmp_path / "prec_kv.db"), audit_db_path=str(tmp_path / "prec_audit.db"))
    wp = EpistemicWritePath(kv_store=kv)
    pt = BayesianPrecisionTensor(kv_store=kv, write_path=wp)
    assert pt.persist_state() is True

    errors: list[BaseException] = []

    def _pt_worker(tid: int) -> None:
        try:
            for step in range(25):
                pi = pt.record_prediction_error(EpistemicSource.TOOL_OUTPUT, 0.05 * ((tid + step) % 5))
                if not (0.1 <= pi <= 10.0):
                    raise AssertionError(f"Out of range pi={pi}")
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_pt_worker, args=(idx,)) for idx in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, f"Concurrent BayesianPrecisionTensor errors: {errors}"

    # 4. Flat noise-floor OOD branch must be reachable
    dec, reason = select_epistemic_decision(
        max_score=0.25,
        gate_threshold=0.40,
        u_epist_nats=0.10,
        u_contra_nats=0.0,
        conflict_count=0,
        has_discriminative_signal=False,
        pool_size=6,
    )
    assert (dec, reason) == ("ABSTAIN_UNKNOWN", "flat_noise_floor_ood")


def test_m3_t4_optimization_ttt_resonance_salience_parity_mi_bm25_and_drift() -> None:
    """M3-T4: TTT None->0.0 resonance, scalar/batch salience parity, strict MI AND gate, BM25 term dedup, NaN-safe OnlineDriftMonitor."""
    # 1. TensorRetrievalFuser.compute_ttt_resonance for vector=None MUST be 0.0 (not 1.0)
    ttt = TTTLayer(input_dim=64, hidden_dim=64)
    q = np.ones(64, dtype=np.float32) / 8.0
    res_ttt = TensorRetrievalFuser.compute_ttt_resonance(ttt, q, [{"vector": None}, {"vector": q}])
    assert float(res_ttt[0]) == pytest.approx(0.0, abs=1e-7)
    assert float(res_ttt[1]) > 0.5

    # 2. SalienceDecayEngine batch vs scalar parity (similarities=None -> 0.0)
    dec_eng = SalienceDecayEngine(prune_threshold=0.15)
    now = 2_000_000_000.0
    old_ts = now - 30.0 * 86400.0
    rec = MemoryRecord(
        subject="fact:old_note",
        predicate="state",
        object="stale",
        confidence=0.4,
        importance_score=0.0,
        access_count=0,
        timestamp=old_ts,
        last_accessed=old_ts,
    )
    scalar_sal = dec_eng.calculate_salience(rec, similarity_score=0.0, current_time=now)
    batch_sal = dec_eng.compute_salience_batch(
        timestamps=[old_ts], confidences=[0.4], access_counts=[0], importances=[0.0], current_time=now
    )
    assert abs(float(batch_sal[0]) - scalar_sal) < 1e-6
    assert bool(batch_sal[0] < dec_eng.prune_threshold) is dec_eng.should_prune(rec, current_time=now)

    # 3. verify_schema_query_mi rejects mutually orthogonal vectors with mean_cos=0.25 (< 0.70)
    orth = np.eye(16, dtype=np.float64)
    centroid = np.mean(orth, axis=0)
    mi = verify_schema_query_mi(orth, centroid, min_retention=0.70)
    assert float(mi["mean_cos"]) == pytest.approx(0.25, abs=1e-6)
    assert mi["passed"] is False

    # 4. Bm25LexicalStrategy deduplicates repeated query terms
    sc_dup = Bm25LexicalStrategy.calculate_scores(["port", "port"], [["port", "socket"]])
    sc_uniq = Bm25LexicalStrategy.calculate_scores(["port"], [["port", "socket"]])
    assert sc_dup[0] == pytest.approx(sc_uniq[0], abs=1e-12)

    # 5. OnlineDriftMonitor skips non-finite sample & handles 6 concurrent writer threads safely
    mon = OnlineDriftMonitor()
    mon.update(free_energy_f=0.25, jepa_divergence=0.05)
    nan_res = mon.update(free_energy_f=float("nan"), jepa_divergence=0.10)
    assert nan_res["drift_detected"] is False
    assert mon.snapshot()["samples_seen"] == 1

    errors: list[BaseException] = []

    def _drift_worker(tid: int) -> None:
        try:
            for step in range(40):
                mon.update(free_energy_f=0.2 + 0.001 * ((tid + step) % 5), jepa_divergence=0.02)
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_drift_worker, args=(idx,)) for idx in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, f"Concurrent OnlineDriftMonitor errors: {errors}"
    assert mon.snapshot()["samples_seen"] == 1 + 6 * 40
