"""V357+V358 Behavioral RED->GREEN Gate: Unified MCTS + SOP-Options Credit Assignment, Automatic Z3 NL/SOP Extractor, and Pure-ONNX Relex Activation."""
from __future__ import annotations

import asyncio
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src" / "atlas_memory"


def _build_real_engine(tmp_path: Path) -> Any:
    from atlas_memory.cognition.active_sensing import ActiveSensingEngine
    from atlas_memory.cognition.engine import HybridMemoryEngine
    from atlas_memory.spec.protocols import bind_telemetry_sink
    from atlas_memory.substrate.graph_store import LadybugGraphStore
    from atlas_memory.substrate.kv_wal import VerifiedKVStore
    from atlas_memory.substrate.vector_index import DeterministicFallbackEncoder, USearchVectorStore
    from atlas_memory.telemetry.logging_sink import EngineTelemetrySink
    from atlas_memory.telemetry.pipeline import _DEFAULT_ENGINE

    bind_telemetry_sink(EngineTelemetrySink())
    _DEFAULT_ENGINE.arrow_ring.reset()
    ring = _DEFAULT_ENGINE.arrow_ring
    kv = VerifiedKVStore(db_path=str(tmp_path / "atlas.db"), audit_db_path=str(tmp_path / "atlas_audit.db"))
    vs = USearchVectorStore(
        location=str(tmp_path / "qdrant"),
        dimension=64,
        encoder=DeterministicFallbackEncoder(dimension=64),
    )
    gs = LadybugGraphStore(db_path=str(tmp_path / "ladybug"))
    sensing = ActiveSensingEngine(kv_store=kv)
    eng = HybridMemoryEngine(
        vector_store=vs,
        graph_client=gs,
        kv_store=kv,
        active_sensing_engine=sensing,
    )
    eng._test_telemetry_ring = ring
    return eng


def _close_engine(eng: Any) -> None:
    for attr in ("vector_store", "graph", "kv"):
        obj = getattr(eng, attr, None)
        if obj is not None and hasattr(obj, "close"):
            try:
                res = obj.close()
                if asyncio.iscoroutine(res):
                    asyncio.run(res)
            except Exception:
                pass


def test_t1_unified_mcts_factory_and_zero_detached_planners(tmp_path: Path) -> None:
    """T1 (Ekscyzja #3): HybridMemoryEngine exposes single get_mcts_planner() factory shared across PrefetchEngine, SleepPipeline, CausalController & SensingController."""
    from atlas_memory.runtime.rpc_handlers import CausalController, SensingController

    eng = _build_real_engine(tmp_path)
    try:
        assert hasattr(eng, "get_mcts_planner"), "HybridMemoryEngine missing unified get_mcts_planner() factory"
        p1 = eng.get_mcts_planner()
        p2 = eng.get_mcts_planner()
        assert p1 is p2, "get_mcts_planner() did not return singleton instance"
        assert p1.procedural_store is eng.procedural_store and p1.procedural_store is not None

        ctrl = CausalController(
            engine=eng,
            causal_engine=eng.causal_engine,
            graph_client=eng.graph,
            latent_buffer=eng.latent,
            daemon=None,
            vector_store=eng.vector_store,
        )
        assert ctrl._get_mcts_planner() is p1, "CausalController built a separate LatentMCTSPlanner"

        sensing_ctrl = SensingController(engine=eng, daemon=None)
        sensing_ctrl.verify_macro_execution("nonexistent_probe", delta_f=0.05)
        assert getattr(sensing_ctrl, "_popper_planner", p1) is p1, "SensingController built a separate planner"
        assert eng.auditor.engine is eng, "MemoryAuditor missing bound engine reference"

        # Source scan: zero LatentMCTSPlanner instantiations in cognition/runtime (other than engine.get_mcts_planner())
        direct_calls: list[str] = []
        pattern = re.compile(r"\bLatentMCTSPlanner\s*\(")
        for py in sorted(_SRC_ROOT.rglob("*.py")):
            rel = str(py.relative_to(_SRC_ROOT))
            if rel in ("math/mcts.py", "cognition/engine.py") or rel.startswith("spec/"):
                continue
            text = py.read_text(encoding="utf-8")
            for idx, line in enumerate(text.splitlines(), start=1):
                if pattern.search(line) and "import " not in line:
                    direct_calls.append(f"{rel}:{idx}: {line.strip()}")
        assert not direct_calls, f"Divergent LatentMCTSPlanner instantiations outside engine.get_mcts_planner(): {direct_calls}"
    finally:
        _close_engine(eng)


@pytest.mark.requires_encoder
def test_t2_sop_options_empirical_deltas_and_beta_credit_pruning(tmp_path: Path) -> None:
    """T2: Polars/Arrow empirical Delta z_hat in C-contiguous NumPy (<0.5ms), macro selection lowers G, and 5 failures falsify SOP (<0.35) & remove it from candidates."""
    from atlas_memory.cognition.read_pipeline import PrefetchEngine
    from atlas_memory.cognition.sop_baker import ProcedureStep, StandardProcedure
    from atlas_memory.runtime.rpc_handlers import CausalController

    # Create real trajectories.parquet with tool sequences to compute empirical Delta z_o in R^32
    rng = np.random.default_rng(357)
    n_rows = 12
    vecs = np.zeros((n_rows, 32), dtype=np.float32)
    z = rng.standard_normal(32).astype(np.float32)
    z /= np.linalg.norm(z)
    goal_dir = rng.standard_normal(32).astype(np.float32)
    goal_dir /= np.linalg.norm(goal_dir)
    tools = ["check_health", "apply_patch", "verify_tests"] * 4
    for i in range(n_rows):
        if i % 3 == 1:
            z = z + 0.35 * goal_dir
        elif i % 3 == 2:
            z = z + 0.35 * goal_dir
        z = (z / max(1e-6, float(np.linalg.norm(z)))).astype(np.float32)
        vecs[i] = z
    pq.write_table(
        pa.table({
            "step_id": list(range(1, n_rows + 1)),
            "timestamp": [1795000000.0 + i for i in range(n_rows)],
            "session_id": ["s_opt"] * n_rows,
            "latent_vector": pa.FixedSizeListArray.from_arrays(pa.array(vecs.reshape(-1), type=pa.float32()), 32),
            "action_name": tools,
            "reward": [1.0] * n_rows,
            "uncertainty": [0.05] * n_rows,
            "metadata": ['{"success": true}'] * n_rows,
        }),
        tmp_path / "trajectories.parquet",
    )

    eng = _build_real_engine(tmp_path)
    try:
        good_sop = StandardProcedure(
            procedure_id="sop_good_fast",
            name="SOP: check_health -> apply_patch -> verify_tests",
            signature="check_health->apply_patch->verify_tests",
            steps=[
                ProcedureStep(tool_name="check_health", parameters={"target": "reactor:core"}),
                ProcedureStep(tool_name="apply_patch", parameters={"target": "reactor:core"}),
                ProcedureStep(tool_name="verify_tests", parameters={"target": "reactor:core"}),
            ],
            success_rate=0.96,
            invocations_count=8,
            mean_free_energy_delta=-0.65,
            provenance_grade="CORROBORATED_FACT",
            precondition_predicates=["reactor:core"],
            postcondition_predicates=["verified"],
        )
        bad_sop = StandardProcedure(
            procedure_id="sop_bad_flaky",
            name="SOP: blind_restart -> ignore_alert",
            signature="blind_restart->ignore_alert",
            steps=[
                ProcedureStep(tool_name="blind_restart", parameters={"target": "reactor:core"}),
                ProcedureStep(tool_name="ignore_alert", parameters={"target": "reactor:core"}),
            ],
            success_rate=0.55,
            invocations_count=2,
            mean_free_energy_delta=0.25,
            provenance_grade="HYPOTHESIS",
            precondition_predicates=["reactor:core"],
            postcondition_predicates=["unknown"],
        )
        asyncio.run(eng.procedural_store.bake_into_sop(good_sop, kv_store=eng.kv, vector_store=eng.vector_store, write_path=eng.write_path, engine=eng))
        asyncio.run(eng.procedural_store.bake_into_sop(bad_sop, kv_store=eng.kv, vector_store=eng.vector_store, write_path=eng.write_path, engine=eng))
        eng.procedural_store.baked_sops["sop_good_fast"] = good_sop
        eng.procedural_store.baked_sops["sop_bad_flaky"] = bad_sop

        planner = eng.get_mcts_planner()
        delta_vec = eng.procedural_store.get_option_delta_vector("sop_good_fast")
        assert delta_vec is not None and delta_vec.shape == (32,) and delta_vec.flags["C_CONTIGUOUS"], delta_vec
        assert float(np.linalg.norm(delta_vec)) > 0.05

        # Hot-path lookup latency must be < 0.5ms
        t0 = time.perf_counter()
        for _ in range(100):
            eng.procedural_store.get_option_delta_vector("sop_good_fast")
        lookup_ms = ((time.perf_counter() - t0) * 1000.0) / 100.0
        assert lookup_ms < 0.5, f"SOP option delta lookup too slow: {lookup_ms:.3f}ms"

        # Atomic-only vs SOP-Option comparison on expected_free_energy_G (Kill Criterion check)
        from atlas_memory.math.mcts import LatentMCTSPlanner
        atomic_planner = LatentMCTSPlanner.create_unified(
            latent_buffer=eng.latent, causal_engine=eng.causal_engine, vector_store=eng.vector_store, engine=eng,
        )
        atomic_cands = ["causes:coolant_valve", "verify:pressure"]
        plan_atomic = atomic_planner.plan(
            entity="reactor:core", action="mitigate", depth=2, goal=goal_dir,
            n_sims=64, engine=eng, preselected_candidates=atomic_cands, emit_pulse=False,
        )
        plan_with_sop = planner.plan(
            entity="reactor:core", action="mitigate", depth=2, goal=goal_dir,
            n_sims=64, engine=eng, preselected_candidates=atomic_cands, emit_pulse=False,
        )
        assert "macro:sop_good_fast" in plan_with_sop.optimal_policy_actions, plan_with_sop.optimal_policy_actions
        assert plan_with_sop.expected_free_energy_G <= plan_atomic.expected_free_energy_G, (
            f"SOP-Options did not improve expected_free_energy_G: sop={plan_with_sop.expected_free_energy_G} vs atomic={plan_atomic.expected_free_energy_G}"
        )

        # Verify what_if exposes macro:sop_good_fast in optimal_counterfactual_policy
        ctrl = CausalController(engine=eng, causal_engine=eng.causal_engine, graph_client=eng.graph, latent_buffer=eng.latent, daemon=None, vector_store=eng.vector_store)
        wif = asyncio.run(ctrl._handle_what_if({"entity": "reactor:core", "action": "mitigate", "depth": 2}))
        assert "macro:sop_good_fast" in (wif.get("optimal_counterfactual_policy") or []), wif

        # Verify PrefetchEngine MCTS helper exposes macro:sop_good_fast
        pref_plan = PrefetchEngine._maybe_run_system2_precognition(
            query="why should we mitigate reactor:core failure?",
            selected=[{"subject": "reactor:core", "key": "reactor:core", "cpof_severity_prob": 0.65}],
            eff_engine=eng,
        )
        assert pref_plan is not None and "macro:sop_good_fast" in pref_plan.optimal_policy_actions, pref_plan

        # 5 failures on macro:sop_bad_flaky -> Beta posterior P(success|o) < 0.35 -> falsified/superseded & evicted from candidates
        out_res = None
        for idx in range(5):
            out_res = eng.active_sensing.record_action_outcome(
                plan_id=f"plan_fail_{idx}",
                observed_outcome="service crash",
                success=False,
                actual_cost=1.0,
                action="macro:sop_bad_flaky",
                engine=eng,
                planner=planner,
            )
        assert out_res is not None
        assert planner.get_action_beta_posterior("macro:sop_bad_flaky")[3] < 0.35
        stored_bad = eng.procedural_store.baked_sops["sop_bad_flaky"]
        assert stored_bad.epistemic_status.value.upper() in ("FALSIFIED", "SUPERSEDED"), stored_bad.epistemic_status
        kv_bad = eng.kv.get_sync("sop:procedure:sop_bad_flaky") or {}
        kv_bad_meta = kv_bad.get("metadata") or {}
        assert str(kv_bad_meta.get("epistemic_status") or "").lower() in ("falsified", "superseded") or str(kv_bad_meta.get("status") or "").lower() == "superseded", kv_bad

        cands_after = planner.collect_candidates("reactor:core", "mitigate", max_candidates=16)
        assert "macro:sop_bad_flaky" not in cands_after, cands_after
    finally:
        _close_engine(eng)


def test_t3_automatic_z3_nl_extractor_without_metadata(tmp_path: Path) -> None:
    """T3: Automatic PL/EN NL Z3 extractor catches conflicts WITHOUT manual smt_var/smt_op metadata and logs smt_unsat_triggered=1 to ops_write."""
    eng = _build_real_engine(tmp_path)
    try:
        # Case A: Polish temperature rule vs heater command (ZERO smt_* metadata)
        r1 = asyncio.run(eng.write_path.write_async(
            key="rule:water_max_temp",
            value="maksymalna temperatura wody to 26 C",
            confidence=0.95,
            metadata={"session_id": "v358_t3"},
            session_id="v358_t3",
        ))
        assert r1.persisted is True, r1

        t0 = time.perf_counter()
        r2 = asyncio.run(eng.write_path.write_async(
            key="cmd:heater_set",
            value="ustaw grzałkę na 30 C",
            confidence=0.85,
            metadata={"session_id": "v358_t3"},
            session_id="v358_t3",
        ))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert r2.status == "rejected" and r2.persisted is False, r2
        r2_det = r2.details or {}
        assert r2.reason == "z3_constraint_unsat" or r2_det.get("smt_reason") == "z3_constraint_unsat", r2
        assert r2_det.get("smt_unsat_triggered") is True or bool(r2.smt_unsat_core), r2
        core = list(r2.smt_unsat_core) or list(r2_det.get("smt_unsat_core") or [])
        assert "rule:water_max_temp" in core and "cmd:heater_set" in core, core
        assert elapsed_ms < 50.0, f"Write arbitration took unexpectedly long: {elapsed_ms:.2f}ms"

        # Case B: English timeout rule vs setpoint (ZERO smt_* metadata)
        r3 = asyncio.run(eng.write_path.write_async(
            key="rule:api_timeout",
            value="timeout < 400 ms",
            confidence=0.92,
            metadata={"session_id": "v358_t3"},
            session_id="v358_t3",
        ))
        assert r3.persisted is True, r3
        r4 = asyncio.run(eng.write_path.write_async(
            key="cfg:api_timeout",
            value="timeout = 600 ms",
            confidence=0.88,
            metadata={"session_id": "v358_t3"},
            session_id="v358_t3",
        ))
        r4_det = r4.details or {}
        assert r4.status == "rejected" and (r4_det.get("smt_unsat_triggered") is True or bool(r4.smt_unsat_core)), r4
        core_en = list(r4.smt_unsat_core) or list(r4_det.get("smt_unsat_core") or [])
        assert "rule:api_timeout" in core_en and "cfg:api_timeout" in core_en, core_en

        # Check ops_write Arrow telemetry row
        df_write = pl.from_arrow(eng._test_telemetry_ring.to_arrow_table("ops_write"))
        assert df_write.height >= 4
        trig_rows = df_write.filter(pl.col("smt_unsat_triggered") == 1)
        assert trig_rows.height >= 2, df_write
        assert int(trig_rows["smt_unsat_core_len"].min()) >= 2
    finally:
        _close_engine(eng)


def test_t4_multivariable_z3_plan_rules_three_element_unsat_core() -> None:
    """T4: Multi-variable linear plan constraints (A >= 10, B >= A + 5, B = 12) yield UNSAT with 3-element unsat_core, while consistent SAT plans pass, and domain exclusions block."""
    from atlas_memory.math.symbolic import check_consistency_smt, extract_smt_constraints_nl
    from atlas_memory.spec.bus import SmtClaim

    t0 = time.perf_counter()
    for _ in range(50):
        extract_smt_constraints_nl("plan:x", "B >= A + 5", {})
    parse_ms = ((time.perf_counter() - t0) * 1000.0) / 50.0
    assert parse_ms < 0.5, f"NL/linear Z3 parser exceeded 0.5ms SLA: {parse_ms:.3f}ms"

    # Mathematically consistent plan: A <= 10, B >= A + 5, B = 12 -> SAT (e.g., A=7, B=12)
    sat_verdict = check_consistency_smt(
        (
            SmtClaim(key="plan:s1", var_scope="test", kind="constraint", raw_value="A <= 10"),
            SmtClaim(key="plan:s2", var_scope="test", kind="constraint", raw_value="B >= A + 5"),
        ),
        incoming=SmtClaim(key="plan:s3", var_scope="test", kind="constraint", raw_value="B = 12"),
    )
    assert sat_verdict.satisfiable is True and sat_verdict.status == "SAT", sat_verdict

    # 3-fact linear chain UNSAT: A >= 10, B >= A + 5, B = 12 -> implies B >= 15 and B = 12 -> 3-element UNSAT core!
    unsat_verdict = check_consistency_smt(
        (
            SmtClaim(key="plan:f1", var_scope="test", kind="constraint", raw_value="A >= 10"),
            SmtClaim(key="plan:f2", var_scope="test", kind="constraint", raw_value="B >= A + 5"),
        ),
        incoming=SmtClaim(key="plan:f3", var_scope="test", kind="constraint", raw_value="B = 12"),
    )
    assert unsat_verdict.satisfiable is False and unsat_verdict.status == "UNSAT", unsat_verdict
    assert unsat_verdict.reason == "z3_constraint_unsat", unsat_verdict
    assert set(unsat_verdict.unsat_core) == {"plan:f1", "plan:f2", "plan:f3"}, unsat_verdict

    # Domain exclusion rule
    excl_verdict = check_consistency_smt(
        (SmtClaim(key="policy:prod", var_scope="test", kind="constraint", raw_value="nigdy nie włączaj debug_mode"),),
        incoming=SmtClaim(key="cmd:debug", var_scope="test", kind="observation", raw_value="włącz debug_mode"),
    )
    assert excl_verdict.satisfiable is False and excl_verdict.status == "UNSAT", excl_verdict
    assert set(excl_verdict.unsat_core) == {"policy:prod", "cmd:debug"}, excl_verdict


@pytest.mark.requires_encoder
def test_t5_onnx_relex_live_readiness_and_latency() -> None:
    """T5: Exported OnnxRelexAdapter activates without torch/transformers and extracts clean PL/EN triples within SLA."""
    from atlas_memory.substrate.onnx_relex import OnnxRelexAdapter

    adapter = OnnxRelexAdapter()
    st = adapter.get_status()
    assert st.get("ready") is True and st.get("backend") == "onnxruntime_relex", st
    assert "torch" not in sys.modules and "transformers" not in sys.modules

    sentences = [
        "Pompa główna zasila układ chłodzenia w reaktorze.",
        "Router Sigma firewall blocks unauthorized SSH traffic.",
        "Turbine A drives Generator B under normal load.",
    ]
    # Warmup
    triples_pl = adapter.extract_relations(sentences[0])
    triples_en = adapter.extract_relations(sentences[1])
    assert triples_pl and triples_en, f"Empty ONNX Relex output: pl={triples_pl}, en={triples_en}"
    for tr in triples_pl + triples_en:
        assert tr.get("subject") and tr.get("predicate") and tr.get("object"), tr
        assert float(tr.get("confidence", 0.0)) >= 0.5, tr

    latencies_ms: list[float] = []
    for i in range(10):
        txt = sentences[i % len(sentences)]
        t0 = time.perf_counter()
        out = adapter.extract_relations(txt)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        assert len(out) >= 1
    p50 = float(np.percentile(latencies_ms, 50))
    p95 = float(np.percentile(latencies_ms, 95))
    assert p50 < 25.0 or p95 < 50.0, f"OnnxRelex too slow on CPU: p50={p50:.2f}ms, p95={p95:.2f}ms"
    assert "torch" not in sys.modules and "transformers" not in sys.modules
