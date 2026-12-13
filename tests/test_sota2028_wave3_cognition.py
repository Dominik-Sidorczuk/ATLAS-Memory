"""AGI SOTA 2028 Remediation 3/4 (Wave 3 — Cognition) TDD Regression Suite.

Covers all 6 Wave-3 empirical failure vectors from the 25.5h production run:
  1. Lie-JEPA online transfer of REM-2 so(d) generator (without coh_l0_l1 drop)
     & symmetric regime hysteresis (no sticky CRITICAL_PLASTICITY).
  2. Calibration activation (PAVA refit -> active gate, 0 [CALIB:disabled]) &
     Conformal PID back-calculation anti-windup with per-type prose/symbolic state.
  3. L2 Metacognitive VoC continuous monotonic scaling (spearman >= 0.30, theil > 0)
     & L4 Hallucination Guard (0% ADMIT when u_contra > 0.05 or u_epist > 1.25).
  4. Sleep noop_unchanged_window early-exit (< 50 ms) & cooperative NOTEARS budget
     (0 "wall broken" FutureTimeoutError warnings on 300x24 trajectory).
  5. LadybugDB RELATION predicate hygiene (strips control chars, normalizes case,
     rejects empty predicates).
  6. OED closure on namespaced observation keys & MDL episodic cluster compression
     (non-zero bits_saved / schemas_baked / episodes_compressed).

All tests run strictly isolated in tmp_path (zero ~/.hermes/ writes).
"""
from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.stats import spearmanr, theilslopes


def _make_isolated_engine(tmp_path: Path, *, sensing: Any = None, enable_cal: bool = True) -> Any:
    """Builds an on-disk HybridMemoryEngine rooted strictly inside tmp_path."""
    from atlas_memory.cognition.engine import HybridMemoryEngine
    from atlas_memory.math.inference import CalibrationEngine
    from atlas_memory.substrate.graph_store import LadybugGraphStore
    from atlas_memory.substrate.kv_wal import VerifiedKVStore
    from atlas_memory.substrate.vector_index import DeterministicFallbackEncoder, USearchVectorStore

    kv = VerifiedKVStore(db_path=str(tmp_path / "atlas.db"), audit_db_path=str(tmp_path / "atlas_audit.db"))
    vec = USearchVectorStore(
        location=str(tmp_path / "vec_idx"),
        dimension=64,
        encoder=DeterministicFallbackEncoder(dimension=64),
    )
    graph = LadybugGraphStore(db_path=str(tmp_path / "ladybug"))
    cal = CalibrationEngine(enabled=bool(enable_cal))
    eng = HybridMemoryEngine(
        vector_store=vec,
        graph_client=graph,
        kv_store=kv,
        active_sensing_engine=sensing,
    )
    eng.calibration_engine = cal
    return eng


def _cayley_matrix(omega: np.ndarray) -> np.ndarray:
    d = omega.shape[0]
    eye = np.eye(d, dtype=np.float64)
    return np.linalg.solve(eye + 0.5 * omega, eye - 0.5 * omega)


def test_wave3_lie_jepa_online_transfer_improves_mean_cos_without_coh_drop() -> None:
    """REM-2 Lie so(d) generator must carry into online step() prediction and preserve coh_l0_l1."""
    from atlas_memory.math.dynamics import JEPALatentBuffer
    from atlas_memory.spec.models import ActionPlan, LatentState

    rng = np.random.default_rng(2028)
    dim = 32
    act_dim = 8
    buf = JEPALatentBuffer(state_dim=dim, action_dim=act_dim)

    # Construct true SO(32) structured dynamics: Omega(a) = Omega_0 + a_0 * B_0
    a0_raw = rng.normal(0.0, 0.28, size=(dim, dim))
    omega_true_0 = 0.5 * (a0_raw - a0_raw.T)
    b0_raw = rng.normal(0.0, 0.35, size=(dim, dim))
    basis_true_0 = 0.5 * (b0_raw - b0_raw.T)

    z = rng.normal(0.0, 1.0, size=dim)
    z /= np.linalg.norm(z)

    z_t_list: list[np.ndarray] = []
    act_list: list[np.ndarray] = []
    z_next_list: list[np.ndarray] = []
    for i in range(200):
        a = np.zeros(act_dim, dtype=np.float64)
        a[0] = 1.0 if (i % 2 == 0) else -1.0
        a[1] = 0.3 * np.sin(0.1 * i)
        omega = omega_true_0 + a[0] * basis_true_0
        z_next = _cayley_matrix(omega) @ z
        z_next /= np.linalg.norm(z_next)
        z_t_list.append(z.copy())
        act_list.append(a)
        z_next_list.append(z_next.copy())
        z = z_next

    # Pre-sleep online phase (first 100 transitions) -> online predictor without Lie fit yet
    pre_cos: list[float] = []
    for idx in range(100):
        prev_st = LatentState(
            vector=z_t_list[idx].tolist(),
            dimension=dim,
            step_index=idx,
            timestamp=float(idx),
            enforce_unit_sphere=True,
        )
        act = ActionPlan(name="step_probe")
        buf.adapt_transition(
            previous_state=prev_st,
            action=act,
            observed_vector=z_next_list[idx].tolist(),
            action_latent=act_list[idx],
            lr=0.05,
        )
        pre_cos.append(1.0 - float(buf.last_divergence))

    pre_hm = buf.get_hierarchy_metrics()
    pre_coh_01 = float(pre_hm.get("hierarchy_coherence_l0_l1", 0.0))

    # REM-2 Sleep Lie generator fit
    fit_res = buf.fit_lie_generator_from_transitions(
        np.stack(z_t_list[:150], axis=0),
        np.stack(act_list[:150], axis=0),
        np.stack(z_next_list[:150], axis=0),
        epochs=14,
        lr=0.18,
    )
    assert float(fit_res["mean_cos_action"]) > 0.70

    # Post-sleep online phase (remaining 100 transitions): online divergence/cos must use fitted generator!
    post_cos: list[float] = []
    for idx in range(100, 200):
        prev_st = LatentState(
            vector=z_t_list[idx].tolist(),
            dimension=dim,
            step_index=idx,
            timestamp=float(idx),
            enforce_unit_sphere=True,
        )
        act = ActionPlan(name="step_probe")
        buf.adapt_transition(
            previous_state=prev_st,
            action=act,
            observed_vector=z_next_list[idx].tolist(),
            action_latent=act_list[idx],
            lr=0.05,
        )
        post_cos.append(1.0 - float(buf.last_divergence))

    post_hm = buf.get_hierarchy_metrics()
    post_coh_01 = float(post_hm.get("hierarchy_coherence_l0_l1", 0.0))

    mean_pre = float(np.mean(pre_cos[-30:]))
    mean_post = float(np.mean(post_cos[:50]))
    assert mean_post >= mean_pre + 0.08, f"Lie-JEPA online transfer stalled: pre={mean_pre:.4f}, post={mean_post:.4f}"
    assert mean_post >= 0.45, f"Expected substantial online post-sleep cosine accuracy, got {mean_post:.4f}"
    assert post_coh_01 >= pre_coh_01 - 0.15, f"Post-sleep coh_l0_l1 collapsed: pre={pre_coh_01:.4f}, post={post_coh_01:.4f}"


def test_wave3_regime_hysteresis_prevents_critical_plasticity_lockin() -> None:
    """Symmetric threshold hysteresis prevents CRITICAL_PLASTICITY thrashing around regime_high."""
    from atlas_memory.cognition.write_pipeline import select_regime_with_hysteresis

    class _Holder:
        def __init__(self) -> None:
            self._epistemic_regime = "EXPLORING"
            self._epistemic_regime_dwell = 5
            self._epistemic_regime_switch_ts = 1.0
            self._regime_thresholds = (0.20, 0.65)
            self._epistemic_high_streak = 0

    holder = _Holder()
    # Slight jitter just above 0.65 (e.g. 0.66) must NOT immediately flip into CRITICAL_PLASTICITY
    # because entering requires passing high + hyst (> 0.68).
    reg_edge = select_regime_with_hysteresis(
        0.66, state_holder=holder, evidence_support=2, strict_time_dwell=False, min_dwell_steps=1,
    )
    assert reg_edge == "EXPLORING", f"Flapping into {reg_edge} on 0.66 jitter near high=0.65"

    # Strong high free energy (> high + hyst) transitions into CRITICAL_PLASTICITY
    holder._epistemic_regime_dwell = 5
    reg_crit = select_regime_with_hysteresis(
        0.78, state_holder=holder, evidence_support=2, strict_time_dwell=False, min_dwell_steps=1,
    )
    assert reg_crit == "CRITICAL_PLASTICITY"

    # Cooling clearly below high - hyst exits CRITICAL_PLASTICITY cleanly back to EXPLORING
    holder._epistemic_regime_dwell = 5
    reg_cool = select_regime_with_hysteresis(
        0.55, state_holder=holder, evidence_support=2, strict_time_dwell=False, min_dwell_steps=1,
    )
    assert reg_cool == "EXPLORING", f"Failed to exit CRITICAL_PLASTICITY at F=0.55: got {reg_cool}"


def test_wave3_calibration_active_gate_eliminates_calib_disabled(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    """After refit_calibration_engine commits, CalibrationEngine enables learned gate with zero [CALIB:disabled]."""
    from atlas_memory.cognition.read_pipeline import CandidateSoABatch, evaluate_gate
    from atlas_memory.math.inference import (
        CalibrationEngine,
        CalibrationPairEnvelope,
        refit_calibration_engine,
    )
    from atlas_memory.spec.protocols import bind_calibration_source, get_calibration_source
    from atlas_memory.telemetry.pipeline import calibration_truth_scope

    class _SynthSource:
        def read_calibration_pairs(
            self, metrics_path: str | None = None, *, window_s: float = 0.0, tail_bytes: int = 0, max_records: int = 1000,
        ) -> tuple[list[CalibrationPairEnvelope], dict[str, int]]:
            _ = (metrics_path, window_s, tail_bytes, max_records)
            pairs: list[CalibrationPairEnvelope] = []
            for i in range(60):
                qt = "prose" if i % 2 == 0 else "symbolic"
                score = 0.25 if i < 30 else 0.78
                label = 0.0 if i < 30 else 1.0
                pairs.append(
                    CalibrationPairEnvelope(
                        score=score,
                        label=label,
                        query_type=qt,
                        provenance="exact",
                    )
                )
            return pairs, {"records": 60, "used": 60, "dropped": 0, "bad_lines": 0, "missing": 0, "echo_rejected": 0}

    # Preserve existing global CalibrationSource after test
    prev_source = get_calibration_source()
    cal_eng = CalibrationEngine(enabled=True)
    art_path = tmp_path / "calibration_artifact.json"
    try:
        bind_calibration_source(_SynthSource())
        with calibration_truth_scope({(1, i): (0.0 if i < 30 else 1.0) for i in range(60)}):
            res = refit_calibration_engine(cal_eng, art_path, min_samples=20, min_typed_samples=10)
        assert res["status"] == "committed", res
        assert cal_eng.enabled is True
        assert cal_eng.calibrator is not None

        batch = CandidateSoABatch.from_candidates(
            [
                {
                    "key": "aquarium:test:nitrite",
                    "subject": "aquarium:test:nitrite",
                    "value": "NO2 is 0.25 mg/L in tank",
                    "object": "0.25 mg/L",
                    "fused_score": 0.85,
                    "raw_dense": 0.85,
                    "raw_bm25": 0.70,
                    "raw_ppr": 0.80,
                    "channel_mask": 0b11,
                }
            ]
        )
        with caplog.at_level(logging.INFO):
            decision = evaluate_gate("aquarium nitrite NO2 level", batch, calibration_engine=cal_eng)
        assert decision.threshold_selection_reason in ("learned", "homeostasis_band"), decision
        calib_disabled_hits = [r for r in caplog.records if "CALIB:disabled" in r.getMessage()]
        assert not calib_disabled_hits, f"Unexpected [CALIB:disabled] logs: {[r.getMessage() for r in calib_disabled_hits]}"
    finally:
        if prev_source is not None:
            bind_calibration_source(prev_source)


def test_wave3_conformal_pid_anti_windup_and_typed_quantiles() -> None:
    """Conformal PID must resist integral windup at boundaries, separate prose/symbolic, and converge near 0.90."""
    from atlas_memory.math.inference import ConformalPIDController

    # 1. Anti-windup stress test: 60 consecutive misses pushing against q_max must NOT saturate integral to +-5.0
    ctrl_wind = ConformalPIDController(alpha=0.10, kp=0.15, ki=0.05, kd=0.01, init_q=0.92, q_min=0.05, q_max=0.98)
    for _ in range(60):
        ctrl_wind.update(covered=False, query_type="prose")
    assert abs(ctrl_wind._integral_err) <= 1.5, f"Conformal PID integral wound up to {ctrl_wind._integral_err}"
    # Recovery speed: a few hits immediately start lowering q instead of fighting huge accumulated windup
    q_before = ctrl_wind.get_quantile("prose")
    for _ in range(8):
        ctrl_wind.update(covered=True, query_type="prose")
    assert ctrl_wind.get_quantile("prose") < q_before - 0.02

    # 2. Separate prose vs symbolic quantile dynamics & closed-loop convergence to ~0.90 coverage
    ctrl = ConformalPIDController(alpha=0.10, kp=0.18, ki=0.06, kd=0.02, init_q=0.50)
    rng = np.random.default_rng(7)
    prose_cov: list[float] = []
    sym_cov: list[float] = []
    prose_qs: list[float] = []
    sym_qs: list[float] = []
    for _ in range(260):
        # Prose queries: lower score threshold suffices; calibration miss occurs if threshold < difficulty
        d_prose = float(np.clip(0.35 + rng.normal(0.0, 0.12), 0.05, 0.98))
        covered_p = ctrl.get_quantile("prose") >= d_prose
        prose_cov.append(1.0 if covered_p else 0.0)
        prose_qs.append(float(ctrl.update(covered=covered_p, query_type="prose")))

        # Symbolic queries: systematically harder difficulty distribution -> higher quantile
        d_sym = float(np.clip(0.68 + rng.normal(0.0, 0.12), 0.05, 0.98))
        covered_s = ctrl.get_quantile("symbolic") >= d_sym
        sym_cov.append(1.0 if covered_s else 0.0)
        sym_qs.append(float(ctrl.update(covered=covered_s, query_type="symbolic")))

    tail_prose = float(np.mean(prose_cov[-120:]))
    tail_sym = float(np.mean(sym_cov[-120:]))
    med_prose = float(np.median(prose_qs[-100:]))
    med_sym = float(np.median(sym_qs[-100:]))
    assert 0.85 <= tail_prose <= 0.95, f"Prose coverage failed to converge near 0.90: {tail_prose:.3f}"
    assert 0.85 <= tail_sym <= 0.95, f"Symbolic coverage failed to converge near 0.90: {tail_sym:.3f}"
    assert med_sym > med_prose + 0.10, (
        f"prose/symbolic quantiles leaked/coupled: med_sym={med_sym:.3f}, med_prose={med_prose:.3f}"
    )


def test_wave3_l2_voc_continuous_monotonic_scaling() -> None:
    """Law L2: allocate_compute_voc must monotonically scale mcts_simulations over operational uncertainty."""
    from atlas_memory.math.inference import allocate_compute_voc

    u_grid = np.linspace(0.25, 1.40, 40)
    sims = np.array(
        [
            allocate_compute_voc(
                max_cpof_severity=0.02,
                is_causal_or_mod=False,
                decision_state="ADMIT",
                u_epist_nats=float(u),
                u_contra_nats=0.0,
                u_alea_nats=0.15,
                base_token_budget=1500,
            ).mcts_simulations
            for u in u_grid
        ],
        dtype=np.float64,
    )
    rho = float(spearmanr(u_grid, sims).statistic)
    slope = float(theilslopes(sims, u_grid).slope)
    assert rho >= 0.30, f"L2 VoC spearman too low: {rho:.4f} (sims={sims.tolist()})"
    assert slope > 0.0, f"L2 VoC theil_slope not strictly positive: {slope:.4f}"

    # Verify PrefetchEngine does NOT flatly skip System-2 across operational uncertainty [0.55, 1.20)
    from atlas_memory.cognition.read_pipeline import PrefetchEngine

    assert (
        PrefetchEngine._should_skip_compact_sys2(
            selected=[{"subject": "x", "object": "y"}],
            has_direct_conflict=False,
            is_causal_voc=False,
            cpof_cnt=0,
            max_sev_voc=0.01,
            u_contra_nats=0.0,
            u_epist_nats=1.08,
            top1_score=0.65,
            regime_label="MODERATE_SEARCH",
        )
        is False
    ), "PrefetchEngine flatly skipped System-2 at u_epist=1.08"


def test_wave3_l4_hallucination_guard_zero_admit_rate() -> None:
    """Law L4: ADMIT is strictly forbidden when u_contra_nats > 0.05 or u_epist_nats > 1.25."""
    from atlas_memory.cognition.read_pipeline import CandidateSoABatch, PrefetchEngine
    from atlas_memory.math.inference import select_epistemic_decision

    # 1. Pure decision function check
    for uc in (0.06, 0.25, 1.0):
        dec, _ = select_epistemic_decision(
            max_score=0.95,
            gate_threshold=0.35,
            u_epist_nats=0.20,
            u_contra_nats=uc,
            conflict_count=0,
            has_discriminative_signal=True,
            pool_size=5,
        )
        assert dec != "ADMIT", f"Hallucination guard admitted contradiction u_contra={uc}"

    for ue in (1.26, 1.80, 3.0):
        dec, _ = select_epistemic_decision(
            max_score=0.95,
            gate_threshold=0.35,
            u_epist_nats=ue,
            u_contra_nats=0.0,
            conflict_count=0,
            has_discriminative_signal=True,
            pool_size=5,
        )
        assert dec == "ABSTAIN_UNKNOWN", f"Hallucination guard admitted OOD u_epist={ue}: {dec}"

    # 2. Live PrefetchEngine end-to-end check on low-coverage / OOD query even with weak matches
    class _StubKV:
        def search_fts_and_exact_sync(self, *_a: Any, **_kw: Any) -> dict[str, Any]:
            return {}

        def get_sync(self, _k: str) -> Any:
            return None

    class _StubVec:
        dimension = 64

        def search_sync(self, *_a: Any, **_kw: Any) -> list[dict[str, Any]]:
            return [
                {
                    "key": "unrelated:memory:entry",
                    "subject": "unrelated:memory:entry",
                    "value": "something completely unrelated",
                    "object": "something completely unrelated",
                    "score": 0.42,
                    "metadata": {"source_type": "agent_inference"},
                }
            ]

    class _StubEngine:
        kv = _StubKV()
        vector_store = _StubVec()
        graph = None
        calibration_engine = None
        current_epistemic_regime = "EXPLORING"
        # Deliberately OOD/contradictory uncertainty liveness: the L4 guard must be
        # exercised, not skipped by a zeroed stub.
        _last_uncertainty = {"u_alea_nats": 2.0, "u_epist_nats": 1.80, "u_contra_nats": 0.09}

    pe = PrefetchEngine(engine=_StubEngine())
    _ = CandidateSoABatch
    res_high_unc = asyncio.run(
        pe.execute({"query": "photoperiod PAR spectrum intensity fixture lamp", "force": True, "limit": 5})
    )
    diag = res_high_unc.pool_diagnostics or {}
    u_epist = float(diag.get("u_epist_nats", 0.0))
    u_contra = float(diag.get("u_contra_nats", 0.0))
    n_high_u = int(u_epist > 1.25 or u_contra > 0.05)
    high_u_admitted = int(str(res_high_unc.decision_state or "") == "ADMIT")
    # Prawo L4: warunek wstępny MUSI być udowodniony, inaczej asercja była tautologią.
    assert n_high_u >= 1, f"high-uncertainty path was never exercised (u_epist={u_epist}, u_contra={u_contra}): {diag}"
    assert high_u_admitted == 0, f"Prefetch force=True logged ADMIT on OOD uncertainty: {diag}"


def test_wave3_sleep_noop_early_exit_sub50ms_and_notears_budget(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """Second sleep cycle on unchanged state exits < 50ms; tight NOTEARS budget avoids wall-broken timeouts."""
    import pyarrow as pa

    from atlas_memory.math.causal_discovery import InterventionalCausalDiscoveryEngine
    from atlas_memory.runtime.rpc_sleep import SleepController

    eng = _make_isolated_engine(tmp_path)
    ctrl = SleepController(engine=eng, write_path=eng.write_path, latent_buffer=eng.latent, causal_engine=eng.causal_engine)
    eng.kv.set_state_sync("fact:aquarium:gh", "17 dGH", confidence=0.9, metadata={"source_type": "user_explicit"})
    ctrl.record_dirty_write(1)

    res1 = asyncio.run(ctrl._handle_trigger_sleep_consolidation({"trigger_source": "test_cycle_1"}))
    assert res1["status"] == "ok"

    t0 = time.perf_counter()
    res2 = asyncio.run(ctrl._handle_trigger_sleep_consolidation({"trigger_source": "test_cycle_2"}))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert res2["status"] == "ok"
    assert res2.get("notears_status") == "noop_unchanged_window", res2
    assert res2.get("sleep_mode") == "noop_early_exit", res2
    assert elapsed_ms < 50.0, f"Unchanged sleep noop took {elapsed_ms:.1f}ms (expected < 50ms)"

    # Cooperative NOTEARS budget on heavy matrix (300 x 24)
    rng = np.random.default_rng(11)
    mat = rng.normal(0.0, 1.0, size=(300, 24)).astype(np.float32)
    disc = InterventionalCausalDiscoveryEngine(causal_engine=eng.causal_engine, graph_store=eng.graph, write_path=eng.write_path)
    t_n0 = time.perf_counter()
    with caplog.at_level(logging.WARNING):
        edges, _h, _wf = disc.discover_and_inject_from_buffer(mat, graph_obj=eng.graph, budget_ms=120.0)
    notears_ms = (time.perf_counter() - t_n0) * 1000.0
    assert isinstance(edges, pa.Table)
    assert notears_ms < 450.0, f"Cooperative NOTEARS ignored budget_ms=120: took {notears_ms:.1f}ms"
    wall_warns = [r for r in caplog.records if "wall broken" in r.getMessage().lower()]
    assert not wall_warns


def test_wave3_ladybug_predicate_hygiene_normalizes_and_strips_control_chars(tmp_path: Path) -> None:
    """LadybugDB RELATION writes strip control characters, normalize canonical case, and reject empties."""
    from atlas_memory.spec.bus import CausalEdge
    from atlas_memory.substrate.graph_store import LadybugGraphStore

    gs = LadybugGraphStore(db_path=str(tmp_path / "ladybug_hygiene"))
    committed = gs.commit_relations_batch_sync(
        [
            CausalEdge(source="entity_alpha", predicate="daemon\n", target="entity_beta", weight=0.85),
            CausalEdge(source="entity_beta", predicate="CAUSES\r\n", target="entity_gamma", weight=0.90),
            CausalEdge(source="entity_gamma", predicate="INHIBITS", target="entity_delta", weight=0.80),
            CausalEdge(source="entity_delta", predicate="Leads_To\t", target="entity_epsilon", weight=0.75),
            CausalEdge(source="entity_epsilon", predicate="foo\\nbar", target="entity_zeta", weight=0.70),
        ]
    )
    assert committed == 5

    res = gs.conn.execute("MATCH ()-[r:RELATION]->() RETURN r.predicate")
    preds: list[str] = []
    while res.has_next():
        preds.append(str(res.get_next()[0]))
    assert preds, "No predicates written"
    for p in preds:
        assert "\n" not in p and "\r" not in p and "\t" not in p and "\\n" not in p, f"Dirty predicate leaked: {p!r}"
        assert p.strip() != ""
    assert "causes" in preds and "CAUSES" not in preds
    assert "inhibits" in preds and "INHIBITS" not in preds
    assert "leads_to" in preds
    assert "daemon" in preds


def test_wave3_oed_closure_namespaced_subject_nonzero_gain(tmp_path: Path) -> None:
    """Namespaced observation key must resolve causal BN probe and close frontier with >0 entropy reduction."""
    from atlas_memory.cognition.active_sensing import ActiveSensingEngine
    from atlas_memory.cognition.oed_loop import close_oed_observation_for_sensing
    from atlas_memory.spec.bus import CausalEdge
    from atlas_memory.spec.contracts import EpistemicInquiryEnvelope

    sensing = ActiveSensingEngine()
    eng = _make_isolated_engine(tmp_path, sensing=sensing)
    eng.graph.commit_relations_batch_sync(
        [
            CausalEdge(source="krzemiany", predicate="causes", target="okrzemki", weight=0.88),
            CausalEdge(source="fosforany", predicate="causes", target="okrzemki", weight=0.72),
        ]
    )
    inq = EpistemicInquiryEnvelope(
        inquiry_id="inq_krzemiany_1",
        uncertainty_type="EPISTEMIC_GAP",
        missing_or_conflicting_entities=("krzemiany", "okrzemki"),
        expected_info_gain_nats=0.55,
        disambiguating_probe="czy krzemiany powoduje okrzemki",
        query="czy krzemiany powoduje okrzemki w akwarium",
        created_at=time.time(),
        status="OPEN",
    )
    sensing.open_inquiry(inq)

    closure = close_oed_observation_for_sensing(
        sensing,
        subject="akwarium:obserwacja:krzemiany",
        value="wysokie stężenie krzemianów detected",
        confidence=0.92,
        source_id="user_explicit",
        kv_store=eng.kv,
        graph_store=eng.graph,
        target="okrzemki",
    )
    assert closure.status != "node_not_found", closure
    assert closure.entropy_reduction_nats is not None and closure.entropy_reduction_nats > 0.0, closure
    assert closure.closed_inquiries >= 1, closure


def test_wave3_mdl_episodic_compression_nonzero_and_propagated_to_stats(tmp_path: Path) -> None:
    """Recurring episodic entries (including non-digit hashes/letters across sleep cycles) compress under MDL."""
    eng = _make_isolated_engine(tmp_path)
    # 5 similar episodic tool_output warnings with hex hashes (no pure trailing digits)
    # split across two sleep cycles (nrem_wm advances after first 2!)
    for idx in range(2):
        key = f"mnemosyne:ep:tool_output_warning_a{idx:03x}f"
        val = "Tool execution timed out waiting for subprocess pipe handle flush attempt"
        eng.kv.set_state_sync(
            key,
            val,
            confidence=0.72,
            metadata={"source_type": "tool_output", "session_id": f"s_{idx}"},
        )
    asyncio.run(eng.auditor.run_sleep_cycle_consolidation(dream_top_k=5))

    for idx in range(2, 5):
        key = f"mnemosyne:ep:tool_output_warning_b{idx:03x}e"
        val = "Tool execution timed out waiting for subprocess pipe handle flush attempt"
        eng.kv.set_state_sync(
            key,
            val,
            confidence=0.72,
            metadata={"source_type": "tool_output", "session_id": f"s_{idx}"},
        )

    stats = asyncio.run(eng.auditor.run_sleep_cycle_consolidation(dream_top_k=5))
    assert float(stats.mdl_bits_saved) > 0.0, f"Expected mdl_bits_saved > 0, got {stats.mdl_bits_saved}"
    assert int(stats.mdl_schemas_baked) >= 1, f"Expected mdl_schemas_baked >= 1, got {stats.mdl_schemas_baked}"
    assert int(stats.mdl_episodes_compressed) >= 1, f"Expected mdl_episodes_compressed >= 1, got {stats.mdl_episodes_compressed}"
