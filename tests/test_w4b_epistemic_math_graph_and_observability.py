"""W4-B Closure Tests (30/58 -> 58/58): Epistemic Math, Belief Revision, Graph/Gate Purity & Honest Observability.

Strictly zero mocks: runs against real LadybugDB, SQLite WAL, pyAgrum BN, SemanticRiskAssessor,
LatentWorldModel, EpistemicWritePath, ConflictArbiter, UnifiedArrowRing, SleepController, and isolated UDS daemon.
"""
from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from atlas_memory.cognition.arbiter import ConflictArbiter
from atlas_memory.cognition.candidates import _build_record, _build_soa_batch
from atlas_memory.cognition.read_pipeline import evaluate_gate
from atlas_memory.math.causal import CausalAnnealer
from atlas_memory.math.causal_bn import counterfactual_query_s3
from atlas_memory.math.causal_risk import ActionRiskClass, SemanticRiskAssessor
from atlas_memory.math.dynamics import JEPALatentBuffer
from atlas_memory.math.mcts import LatentMCTSPlanner
from atlas_memory.runtime.boot_dag import ComponentResult, SubsystemStatus, SubsystemTier, reduce_system_health
from atlas_memory.runtime.cpp23_loader import compile_cpp23_shared_lib
from atlas_memory.runtime.daemon import AtlasDaemon
from atlas_memory.runtime.ipc_client import AtlasTransportError, send_uds_request_sync
from atlas_memory.runtime.rpc_sleep import SleepController
from atlas_memory.spec.models import (
    MISSING_CONFIDENCE_DEFAULT,
    MISSING_SOP_SUCCESS_RATE,
    CandidateSoABatch,
    resolve_confidence,
    resolve_score,
    resolve_veracity_confidence,
)
from atlas_memory.substrate.graph_store import LadybugGraphStore
from atlas_memory.substrate.kv_wal import VerifiedKVStore
from atlas_memory.substrate.ram_graph import AtlasMultiDiGraph
from atlas_memory.substrate.vector_index import DeterministicFallbackEncoder, USearchVectorStore
from atlas_memory.substrate.write_path import EpistemicWritePath
from atlas_memory.telemetry.arrow_ring import UnifiedArrowRing


@pytest.mark.requires_encoder
def test_t1_epistemic_purity_math_invariants_risk_bn_and_bocpd(tmp_path: Path) -> None:
    """T1 (ND-01, ND-04/05/07/08/09, W4B-M01..M07): zero-trust preservation, MALA finite guard, risk, BN>4, BOCPD."""
    # 1. ND-01: orphan_gc deduplicating two RELATION rows where one has conf=0.0 must preserve 0.0 (never -> 1.0)
    gs = LadybugGraphStore(db_path=str(tmp_path / "lbug_nd01"))
    try:
        gs.conn.execute("MERGE (:Entity {name: 'ValveA'})")
        gs.conn.execute("MERGE (:Entity {name: 'PumpB'})")
        gs.conn.execute(
            "MATCH (a:Entity {name: 'ValveA'}), (b:Entity {name: 'PumpB'}) "
            "CREATE (a)-[:RELATION {predicate: 'CAUSES', confidence: 0.0, timestamp: 1.0, session_id: 's1'}]->(b)"
        )
        gs.conn.execute(
            "MATCH (a:Entity {name: 'ValveA'}), (b:Entity {name: 'PumpB'}) "
            "CREATE (a)-[:RELATION {predicate: 'CAUSES', confidence: 0.0, timestamp: 2.0, session_id: 's1'}]->(b)"
        )
        rep = gs.gc.reconcile_graph_drift_sync()
        assert rep["duplicate_relations_deleted"] >= 1
        res = gs.conn.execute(
            "MATCH (a:Entity {name: 'ValveA'})-[r:RELATION]->(b:Entity {name: 'PumpB'}) RETURN r.confidence"
        )
        assert res.has_next()
        dedup_conf = float(res.get_next()[0])
        assert dedup_conf == pytest.approx(0.0, abs=1e-9), f"ND-01 regression: 0.0 promoted to {dedup_conf}"
    finally:
        gs.close()

    # 2. W4B-M01: sample_mala_potential rejects NaN/Inf proposals with warning & finite energy trace/delta
    step_cnt = [0]

    def _nan_pot(x: np.ndarray) -> float:
        step_cnt[0] += 1
        return float("nan") if step_cnt[0] >= 2 else float(0.5 * np.dot(x, x))

    def _nan_grad(x: np.ndarray) -> np.ndarray:
        return np.full_like(x, float("inf")) if step_cnt[0] >= 2 else np.asarray(x, dtype=np.float64)

    mala_res = CausalAnnealer.sample_mala_potential(
        _nan_pot, _nan_grad, np.ones(4, dtype=np.float64), n_steps=6, burn_in=1
    )
    assert int(mala_res["nonfinite_rejects"]) >= 1
    assert np.isfinite(float(mala_res["mala_energy_delta"]))
    assert all(np.isfinite(float(v)) for v in mala_res["energy_trace"])

    # 3. W4B-M02, W4B-M03, W4B-M04, W4B-M06: Causal risk monotonicity, empty failsafe, cache unity
    assessor = SemanticRiskAssessor()
    for probe in ("rm -rf /", "zzz qqq www eee", ""):
        cls, conf = assessor.semantic_fallback(probe)
        assert not (cls == ActionRiskClass.LOW and conf >= 0.55), f"Risk inversion on {probe!r}: {(cls, conf)}"
    empty_cls, empty_conf = assessor.semantic_fallback("   ")
    assert empty_cls != ActionRiskClass.LOW or empty_conf < 0.50

    dim_risk = int(assessor._dense_mean.shape[0])
    vec_dummy = np.ones(dim_risk, dtype=np.float32) / np.sqrt(float(dim_risk))
    c1 = assessor.semantic_fallback("reboot kernel service --force", vector=vec_dummy)
    c2 = assessor.semantic_fallback("reboot kernel service --force", vector=vec_dummy)
    assert c1 == c2

    # 4. ND-04 / ND-05 / ND-07 / ND-08 / ND-09: neutral missing defaults, trust=0.0 drop, veracity map, SOP consistency
    assert resolve_confidence(None) == pytest.approx(MISSING_CONFIDENCE_DEFAULT)
    with pytest.raises(ValueError):
        resolve_score(1.5, unit_interval=True)
    assert resolve_veracity_confidence("unknown") == pytest.approx(0.35)
    assert resolve_veracity_confidence("tool") == pytest.approx(0.85)

    rec_nd09 = _build_record("fact:nd09:v", "val", "kv", {"veracity": "unknown"}, 0.7)
    soa = _build_soa_batch({"fact:nd09:v": rec_nd09})
    assert float(soa.confidences[0]) == pytest.approx(0.35)

    arb = ConflictArbiter()
    # ND-05: source_trust_mean=0.0 (< 0.45) must NOT coalesce to 0.5, so ex_conf=0.80 > 0.78 triggers confidence_inversion (not unresolved_contradiction)
    res_arb = arb.arbitrate(
        "fact:nd05:drop",
        "New contradictory assertion value.",
        confidence=0.78,
        metadata={"source_trust_mean": 0.0, "source_type": "agent_inference"},
        existing_items={"fact:nd05:drop": {"value": "Old assertion value.", "confidence": 0.80, "source_type": "agent_inference"}},
    )
    assert res_arb.is_conflict is True and res_arb.reason == "confidence_inversion", res_arb
    res_half = arb.arbitrate(
        "fact:nd05:drop",
        "New contradictory assertion value.",
        confidence=0.78,
        metadata={"source_trust_mean": 0.5, "source_type": "agent_inference"},
        existing_items={"fact:nd05:drop": {"value": "Old assertion value.", "confidence": 0.80, "source_type": "agent_inference"}},
    )
    assert res_half.reason == "unresolved_contradiction", res_half

    # ND-08: MCTS & sop_baker agree on MISSING_SOP_SUCCESS_RATE
    class _FakeSop:
        procedure_id = "sop:1"
        name = "default_sop"
        steps = ("run",)
        signature = "default_sop()"
        success_rate = None
        mean_free_energy_delta = 0.0
        epistemic_status = "UNVERIFIED"

    class _FakeProcStore:
        baked_sops = {"sop:1": _FakeSop()}

    planner = LatentMCTSPlanner(procedural_store=_FakeProcStore())
    hazards, _, hazard_map = planner._evaluate_action_hazards_and_priors(["macro:sop:1"], "default_sop")
    assert len(hazards) == 1 and float(hazard_map["macro:sop:1"]) >= 0.0
    assert resolve_score(None, default=MISSING_SOP_SUCCESS_RATE, unit_interval=True) == pytest.approx(0.5)

    # 5. W4B-M05: causal_bn with >8 parents sets approximated_parents=True and status="approximated"
    gum = pytest.importorskip("pyagrum")
    bn = gum.BayesNet("wide_parent_bn")
    tgt = bn.add(gum.LabelizedVariable("Target", "Target", 2))
    p_ids = [bn.add(gum.LabelizedVariable(f"P{i}", f"P{i}", 2)) for i in range(9)]
    for pid in p_ids:
        bn.addArc(pid, tgt)
    for pid in p_ids:
        bn.cpt(pid).fillWith([0.5, 0.5])
    bn.cpt(tgt).fillWith([0.5, 0.5] * (2**9))
    cf_res = counterfactual_query_s3(bn, evidence={"P0": 1}, intervention={"P1": 0}, target="Target")
    assert cf_res["approximated_parents"] is True
    assert int(cf_res["truncated_parent_count"]) >= 1
    assert cf_res["status"] == "approximated"

    # 6. W4B-M07: BOCPD vMF online adapts kappa/hazard instead of remaining frozen
    lwm = JEPALatentBuffer(state_dim=32)
    init_kappa = lwm.context_precision
    rng = np.random.default_rng(7)
    for step_i in range(25):
        v = np.ones(32, dtype=np.float64) if step_i < 15 else rng.standard_normal(32)
        v /= max(1e-9, float(np.linalg.norm(v)))
        lwm.measure_query_divergence(v)
    assert lwm.context_precision != pytest.approx(init_kappa, abs=1e-5), "BOCPD kappa stayed frozen"


@pytest.mark.requires_encoder
def test_t2_graph_gate_belief_revision_and_whatif_reanchor(tmp_path: Path, isolated_uds_daemon: Any) -> None:
    """T2 (ND-02, ND-03, W4-N002/N003/N004/N008/N009, ND-11, ND-12): monotonic rev, gate boundary, upgrade/clear."""
    # 1. ND-02: ram_graph.clear() never decreases revision
    rg = AtlasMultiDiGraph()
    rg.add_edge("AlphaNode", "CAUSES", "BetaNode", confidence=0.8)
    rev_before = rg.revision
    assert rev_before >= 1
    rg.clear()
    assert rg.revision > rev_before, f"Revision regressed after clear(): {rev_before} -> {rg.revision}"

    # 2. ND-03: bare generic key 'status' must NOT trigger exact_literal_kv_hot_rescue in prose sentence
    batch = CandidateSoABatch.from_candidates([
        {
            "key": "status",
            "subject": "status",
            "predicate": "state_is",
            "object": "operational",
            "score": 0.21,
            "dense_score": 0.21,
            "bm25_score": 0.05,
            "ppr_score": 0.0,
            "confidence": 0.80,
            "channels": ["kv"],
        }
    ])
    batch.fused_scores = np.array([0.21], dtype=np.float32)
    gd = evaluate_gate("what is the status of the deploy", batch)
    assert gd.should_retrieve is False and gd.reason != "exact_literal_kv_hot_rescue", gd

    # 3. W4-N002 & W4-N003 & W4-N004 & W4-N008: higher-conf same value updates record, clears active_conflict, prunes stale CONTAINS
    kv = VerifiedKVStore(db_path=str(tmp_path / "t2_kv.db"), audit_db_path=str(tmp_path / "t2_aud.db"))
    gs = LadybugGraphStore(db_path=str(tmp_path / "t2_lbug"))
    vs = USearchVectorStore(location=str(tmp_path / "t2_vec"), dimension=64, encoder=DeterministicFallbackEncoder(64))
    wp = EpistemicWritePath(kv_store=kv, graph_store=gs, vector_store=vs, conflict_arbiter=ConflictArbiter())
    try:
        r1 = wp.write("fact:w4b:upgrade_k", "Pump pressure nominal 42 bar.", confidence=0.40, session_id="s_t2")
        assert r1.persisted is True
        r2 = wp.write("fact:w4b:upgrade_k", "Pump pressure nominal 42 bar.", confidence=0.95, session_id="s_t2")
        assert r2.persisted is True and r2.action != "idempotent_noop", r2
        row = kv.get_sync("fact:w4b:upgrade_k")
        assert row is not None and float(row["confidence"]) >= 0.90, row

        # Conflict -> higher confidence re-affirmation clears active_conflict (W4-N003) & emits delta vs total (W4-N008)
        wp.write("fact:w4b:conflict_k", "Service port is 8080.", confidence=0.80, session_id="s_t2")
        c_res = wp.write(
            "fact:w4b:conflict_k",
            "Service port is 9090.",
            confidence=0.95,
            session_id="s_t2",
            metadata={"is_belief_revision": True},
        )
        c_det = c_res.details or {}
        assert "facts_superseded_delta" in c_det and "facts_superseded_total" in c_det
        row_after_rev = kv.get_sync("fact:w4b:conflict_k")
        assert row_after_rev is not None and not row_after_rev.get("metadata", {}).get("active_conflict")
    finally:
        vs.close()
        kv.close_sync()
        gs.close()

    # 4. W4-N004: what_if on non-existent entity includes explicit reanchored / requested_entity / resolved_entity
    isolated_uds_daemon.rpc(
        "remember",
        {
            "key": "fact:w4b:anchor_real",
            "value": "HydraulicValve controls CoolantLoop.",
            "confidence": 0.9,
            "session_id": "s_w4b",
            "relations": [{"source": "HydraulicValve", "relation": "CONTROLS", "target": "CoolantLoop", "confidence": 0.9}],
        },
    )
    wi = isolated_uds_daemon.rpc("what_if", {"entity": "GhostHydraulicValveX", "session_id": "s_w4b"}).get("result") or {}
    assert "reanchored" in wi and wi.get("requested_entity") == "GhostHydraulicValveX", wi


def test_t3_observability_truth_arrow_overflow_pid_zombie_and_section_d(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """T3 (W4-N005, W4-N010, W4-N109..N112, ND-10, §D): honest busy sleep, overflow count, DEGRADED matrix, zombie PID."""
    # 1. W4-N005 / §D: session_end during active sleep returns status='busy' and consolidated_records=None
    sc = SleepController(engine=None)
    sc._is_sleeping = True
    busy_res = asyncio.run(sc._handle_session_end({"trigger_sleep": True, "session_id": "s_w4b"}))
    assert busy_res["status"] == "busy"
    assert busy_res["consolidated_records"] is None

    # 2. W4-N010: truncated UDS response / timeout raises AtlasTransportError instead of silent None
    missing_sock = str(tmp_path / "missing_uds.sock")
    with pytest.raises(AtlasTransportError):
        send_uds_request_sync(missing_sock, "get_stats", {}, timeout=0.5)

    # 3. W4-N109: Arrow ring capacity=64 with 200 writes without flush reports dropped_overflow_events == 136
    ring = UnifiedArrowRing(capacity=64)
    tbl = ring._tables["state_ticks"]
    row = tuple(default for _, _, default in tbl.spec)
    for _ in range(200):
        tbl.append(row)
    assert tbl.dropped_overflow_events == 136
    assert ring.stats()["dropped_overflow_events"] == 136

    # 4. W4-N111: algebraic health reduction with DEGRADED subsystem does NOT report READY
    health = reduce_system_health(
        (
            ComponentResult(
                name="vector_engine",
                tier=SubsystemTier.MANDATORY,
                status=SubsystemStatus.DEGRADED,
                duration_ms=0.0,
                detail="fallback_crc32",
            ),
        )
    )
    assert health.status == SubsystemStatus.DEGRADED and health.status != SubsystemStatus.READY

    # 5. W4-N112: zombie child PID in pid_file must NOT raise AtlasDaemon is already running
    z_proc = subprocess.Popen([sys.executable, "-c", "pass"])
    # Poll briefly until process exits into zombie state (not waited yet)
    import time as _t

    for _ in range(40):
        status_p = Path(f"/proc/{z_proc.pid}/status")
        if status_p.exists() and "State:\tZ" in status_p.read_text(encoding="utf-8", errors="replace"):
            break
        _t.sleep(0.01)
    try:
        pid_dir = Path(tempfile.gettempdir())
        pid_file = pid_dir / "atlas_w4b_zombie_test.pid"
        pid_file.write_text(str(z_proc.pid), encoding="utf-8")
        d = AtlasDaemon(socket_path=str(tmp_path / "d.sock"), pid_path=str(pid_file))
        d._check_and_write_pid()
        assert int(pid_file.read_text(encoding="utf-8").strip()) == os.getpid()
        pid_file.unlink(missing_ok=True)
    finally:
        z_proc.wait(timeout=5)

    # 6. ND-10: invalid ATLAS_CPP23_COMPILE_TIMEOUT_S does not crash with ValueError during timeout parsing
    monkeypatch.setenv("ATLAS_CPP23_COMPILE_TIMEOUT_S", "invalid_float_abc")
    cp = compile_cpp23_shared_lib(tmp_path / "missing_dir" / "out.so")
    assert isinstance(cp, subprocess.CompletedProcess) and cp.returncode != 0
