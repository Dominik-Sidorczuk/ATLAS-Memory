"""Cycle 5 RED gate: Ring 3 closure (write_pipeline, engine, active_sensing, sop_baker).

Zero mocks (hand-built fixtures + real ConflictArbiter/VerifiedKVStore/engine), zero PII.
All tests in-process; budget < 3 s total (no daemon, no UDS).

Target defects (confirmed on HEAD 47558d0, pre-edit RED):
  C5-T1 write_pipeline.py:777  arbiter action "blocked" missing from reject set ->
        exclusivity collision on a DIFFERENT EAV axis persists as conflict_warning.
        write_pipeline.py:965  shadow_reconcile() feeds ConflictArbiter.arbitrate()
        existing_items={} instead of engine.kv candidates -> blocked/conflict shadow
        writes get is_state_variable=True promotion.
  C5-T2 engine.py commit_observation() never propagates record.source_session_id
        into metadata["session_id"] nor write_path.write_async(session_id=...) ->
        cross-session leak in gather_candidates.
  C5-T3 active_sensing.py:38   _JEPA_W_S_FROBENIUS_CAP = 2.0 collapses I_32
        (Frobenius sqrt(32)=5.66) on the FIRST failing outcome; _is_finite_float
        accepts "nan"/"inf"; detect_discrepancy string-compares "10" vs "10.0" ->
        false CRITICAL when tolerance is None.
  C5-T4 sop_baker.py:288-300  generated handler uses Dict/List/Callable imported
        only as Any/Optional -> NameError from typing.get_type_hints();
        compile_sop_to_skill() hardcodes ~/.hermes/skills instead of
        resolve_hermes_home(); hydrate_from_kv() calls async kv.get() -> coroutine
        is truthy -> poisoned records.
"""
from __future__ import annotations

import asyncio
import inspect
import math
import os
import types
import typing
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from atlas_memory.cognition.active_sensing import (
    ActiveSensingEngine,
    PredictionCheck,
)
from atlas_memory.cognition.arbiter import ConflictArbiter, EpistemicDecisionKernel
from atlas_memory.cognition.engine import HybridMemoryEngine
from atlas_memory.cognition.sop_baker import (
    SleepBaker,
    compile_sop_to_skill,
    generate_handler,
)
from atlas_memory.cognition.write_pipeline import (
    MemoryOrchestrator,
    arbitrate_epistemic_conflict,
)
from atlas_memory.spec.contracts import PredictionCommitment
from atlas_memory.spec.models import MemoryRecord, ProcedureStep, StandardProcedure
from atlas_memory.substrate.kv_wal import VerifiedKVStore
from atlas_memory.substrate.write_path import EpistemicWritePath

_EXCL_ESTABLISHED = "only restart_gate for production database"
_EXCL_INCOMING = "only restart service alpha"


def _excl(value: str) -> dict[str, Any]:
    """Fixture tokenized from the arbiter's literal EXCLUSIVITY/AFFIRMATIVE word sets."""
    return {
        "value": value,
        "metadata": {
            "value": value,
            "claim_source": "user_explicit",
            "epistemic_status": "active",
            "status": "active",
        },
    }


class _PathStub:
    """Hand-built stand-in exposing exactly the attributes arbitrate_epistemic_conflict reads."""

    def __init__(self, kv_store: Any, arbiter: ConflictArbiter) -> None:
        self.kv_store = kv_store
        self.conflict_arbiter = arbiter
        self.jepa_buffer = None
        self.vector_store = None
        self.engine = None


def test_c5_t1_blocked_action_rejected_and_shadow_uses_real_candidates() -> None:
    # --- Part A: same exclusivity signal, different EAV axis -> arbiter says "blocked" ---
    established = _excl(_EXCL_ESTABLISHED)
    other_axis_key = "rule:c5:other:window"
    assert not EpistemicDecisionKernel.is_same_eav_axis("rule:c5:exclusive:gate", other_axis_key)
    incoming_value = _EXCL_INCOMING
    arb = ConflictArbiter()
    pre = arb.arbitrate(
        key=other_axis_key, val=incoming_value, confidence=0.9,
        metadata={"claim_source": "user_explicit"},
        existing_items={"rule:c5:exclusive:gate": established},
    )
    assert pre.action == "blocked" and pre.reason == "exclusivity_collision", (
        f"harness precondition broken: action={pre.action} reason={pre.reason}"
    )

    kv_stub = types.SimpleNamespace(
        get_arbitration_candidates_sync=lambda **kw: {
            "rule:c5:exclusive:gate": established,
        },
        get_sync=lambda key: None,
    )
    wp_stub = _PathStub(kv_stub, ConflictArbiter())
    arb_res, _existing, reject = arbitrate_epistemic_conflict(
        write_path=wp_stub,
        key=other_axis_key,
        value=incoming_value,
        confidence=0.9,
        metadata={"claim_source": "user_explicit"},
        source_type="user_explicit",
        session_id="c5_t1",
    )
    assert arb_res.action == "blocked", (
        f"arbiter returned {arb_res.action!r}; contract: blocked collisions are authoritative"
    )
    assert reject is not None, "blocked arbitration must return a rejection response, not None"
    assert reject.get("status") == "rejected" and reject.get("persisted") is False, (
        f"blocked write leaked as: {reject}"
    )

    # --- Part B: shadow_reconcile must feed REAL candidates from engine.kv ---
    seen: dict[str, Any] = {}

    class _ArbView:
        def arbitrate(self, *, key: str, val: Any, confidence: float, metadata: dict, existing_items: dict):
            seen["existing_items"] = existing_items
            return arb_res  # blocked

    class _KvView:
        def get_arbitration_candidates_sync(self, *, key: str, value: Any, limit: int = 16):
            return {"rule:c5:exclusive:gate": established}

        def get_sync(self, key: str):
            return None

    class _EngineView:
        kv = _KvView()
        conflict_arbiter = _ArbView()

    orch = MemoryOrchestrator(
        engine=_EngineView(),
        shadow_extractor=lambda u, a: [
            {
                "subject": "fact:c5:shadow:gate",
                "predicate": "exclusive_operation",
                "object": incoming_value,
                "source_type": "agent_inference",
                "is_state_variable": True,
            }
        ],
    )
    recs = asyncio.run(orch.shadow_reconcile("msg", "resp", session_id="c5_shadow", triple_add_fn=None))
    assert seen.get("existing_items"), (
        "shadow_reconcile fed empty existing_items to ConflictArbiter (must read engine.kv)"
    )
    blocked_promotions = [
        (r.subject, r.is_state_variable, r.metadata.get("shadow_promotion"))
        for r in recs
        if r.is_state_variable or r.metadata.get("shadow_promotion") == "arbitration_promoted"
    ]
    assert not blocked_promotions, (
        f"blocked/conflict shadow write got is_state_variable promotion: {blocked_promotions}"
    )


class _RecordingWritePath:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def write_async(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        return {"status": "ok", "persisted": True}

    async def write_command_async(self, command: Any, **kwargs: Any) -> Any:
        from atlas_memory.spec.bus import WriteReceipt

        self.calls.append(
            {
                "key": command.key,
                "value": command.value,
                "confidence": command.confidence,
                "metadata": dict(command.metadata or {}),
                "source_type": command.source_type,
                "reason": command.reason,
                "session_id": command.session_id,
                "vector_record": command.vector_record,
            }
        )
        return WriteReceipt(status="ok", key=command.key, persisted=True, action="persisted")


class _CanonicalizerStub:
    def canonicalize(self, subject: str) -> str:
        return str(subject)


def test_c5_t2_commit_observation_propagates_source_session_id(tmp_path: Path) -> None:
    eng = HybridMemoryEngine.__new__(HybridMemoryEngine)
    eng.canonicalizer = _CanonicalizerStub()
    eng.ttt = None
    eng.latent = None
    eng.free_energy = None
    eng.write_path = _RecordingWritePath()
    rec = MemoryRecord(
        subject="fact:c5:session",
        predicate="observed",
        object="probe_value",
        confidence=0.8,
        source_type="tool_output",
        is_state_variable=False,
        metadata={},
        source_session_id="sess_shadow_a",
    )
    asyncio.run(eng.commit_observation(rec))
    assert eng.write_path.calls, "commit_observation never reached write_path.write_async"
    call = eng.write_path.calls[-1]
    assert call.get("session_id") == "sess_shadow_a", (
        f"write_async call lost source_session_id: {call.get('session_id')!r}"
    )
    meta = call.get("metadata") or {}
    assert meta.get("session_id") == "sess_shadow_a", (
        f"metadata not stamped with source_session_id: {meta.get('session_id')!r}"
    )
    assert (rec.metadata or {}).get("session_id") == "sess_shadow_a", (
        "record.metadata mutated without session_id"
    )
    # End-to-end isolation on a REAL KV via the real EpistemicWritePath.
    kv = VerifiedKVStore(str(tmp_path / "c5_t2_kv.db"))
    wp = EpistemicWritePath(kv_store=kv, conflict_arbiter=ConflictArbiter())

    class _WPBridge:
        def __init__(self, inner: EpistemicWritePath) -> None:
            self.inner = inner
            self.calls: list[dict[str, Any]] = []

        async def write_async(self, **kwargs: Any) -> Any:
            self.calls.append(kwargs)
            return self.inner.write(**kwargs)

        async def write_command_async(self, command: Any, **kwargs: Any) -> Any:
            call_d = {
                "key": command.key,
                "value": command.value,
                "confidence": command.confidence,
                "metadata": dict(command.metadata or {}),
                "source_type": command.source_type,
                "reason": command.reason,
                "session_id": command.session_id,
                "vector_record": command.vector_record,
            }
            self.calls.append(call_d)
            return self.inner.write_command(command, **kwargs)

    bridge = _WPBridge(wp)
    eng2 = HybridMemoryEngine.__new__(HybridMemoryEngine)
    eng2.canonicalizer = _CanonicalizerStub()
    eng2.ttt = None
    eng2.latent = None
    eng2.free_energy = None
    eng2.write_path = bridge
    rec2 = MemoryRecord(
        subject="fact:c5:iso",
        predicate="observed",
        object="isolation_probe",
        confidence=0.8,
        source_type="tool_output",
        is_state_variable=False,
        metadata={},
        source_session_id="sess_shadow_a",
    )
    asyncio.run(eng2.commit_observation(rec2))
    bcall = bridge.calls[-1]
    bkey = bcall["key"]
    stored = kv.get_sync(bkey)
    assert stored is not None, "fact was not persisted through the real write path"
    s_meta = (stored.get("metadata") or {}) if isinstance(stored, dict) else {}
    assert s_meta.get("session_id") == "sess_shadow_a", (
        f"KV metadata session leak: stored session_id={s_meta.get('session_id')!r}"
    )
    from atlas_memory.cognition.candidates import gather_candidates

    hits_a = asyncio.run(gather_candidates(
        "isolation_probe", session_id="sess_shadow_a", limit=50, kv_store=kv,
    ))
    keys_a = {str(h.get("key")) for h in hits_a if isinstance(h, dict)}
    hits_b = asyncio.run(gather_candidates(
        "isolation_probe", session_id="sess_shadow_b", limit=50, kv_store=kv,
    ))
    keys_b = {str(h.get("key")) for h in hits_b if isinstance(h, dict)}
    assert bkey in keys_a, f"owner session cannot gather its own fact ({bkey!r} not in {sorted(keys_a)[:8]})"
    assert bkey not in keys_b, f"foreign session sees the fact: {sorted(keys_b)[:8]}"


class _LatentStub:
    """Minimal JEPA latent surface consumed by record_action_outcome (real ndarray state)."""

    def __init__(self, dim: int = 32) -> None:
        self.w_s = np.eye(dim, dtype=np.float32)

    @property
    def norm(self) -> float:
        return float(np.linalg.norm(self.w_s))


def test_c5_t3_jepa_scale_finite_and_numeric_discrepancy() -> None:
    dim = 32
    cap_scaled = 1.5 * math.sqrt(dim)
    sensing = ActiveSensingEngine()
    lat = _LatentStub(dim)
    engine_stub = types.SimpleNamespace(latent=lat, vector_store=None, config=None)
    commitment = PredictionCommitment(
        plan_id="c5-plan-scale", entity="svc:c5", chosen_action="restart_gate",
        predicted_G=0.5, predicted_hazard=0.4,
        predicted_latent=tuple(np.ones(dim, dtype=np.float64) / math.sqrt(dim)),
    )
    sensing.register_prediction_commitment(commitment)
    n0 = lat.norm
    assert abs(n0 - math.sqrt(dim)) < 0.05
    sensing.record_action_outcome(
        plan_id="c5-plan-scale", observed_outcome="crash_timeout", success=False,
        actual_cost=1.0, action="restart_gate", engine=engine_stub, planner=None,
    )
    n1 = lat.norm
    assert n1 >= 4.5, (
        f"w_s collapsed after ONE failure: {n1:.3f} < 4.5 "
        f"(fixed cap 2.0 destroys an orthogonal-scale matrix)"
    )
    for _ in range(150):
        sensing.record_action_outcome(
            plan_id="c5-plan-scale", observed_outcome="timeout", success=False,
            actual_cost=1.0, action="restart_gate", engine=engine_stub, planner=None,
        )
    n2 = lat.norm
    assert math.isfinite(n2), f"w_s Frobenius norm non-finite after 150 failures: {n2}"
    assert n2 <= cap_scaled + 1e-3, (
        f"w_s norm {n2:.3f} exceeds scaled cap {cap_scaled:.3f} (boundedness lost)"
    )
    assert n2 >= 4.5, f"w_s norm collapsed to {n2:.3f} after repeated failures"

    assert ActiveSensingEngine._is_finite_float("nan") is False, "'nan' accepted as finite float"
    assert ActiveSensingEngine._is_finite_float("inf") is False, "'inf' accepted as finite float"

    eng = ActiveSensingEngine()
    eng.register_expectation(PredictionCheck(
        check_id="c5_t3", target_entity="svc:c5", expected_predicate="latency",
        expected_value="10.0", check_type="exact", tolerance=None,
    ))
    err = eng.detect_discrepancy("svc:c5", "latency", "10")
    assert err is None, (
        f"'10' vs expected '10.0' flagged {getattr(err, 'severity', None)} (string compare, tolerance None)"
    )
    err2 = eng.detect_discrepancy("svc:c5", "latency", "13.0")
    assert err2 is not None, "genuine numeric divergence '13.0' vs '10.0' must stay CRITICAL"


def _make_sop() -> StandardProcedure:
    step = ProcedureStep(
        step_id=1, tool_name="probe_tool", parameters={"x": 1},
        expected_outcome="success",
    )
    return StandardProcedure(
        procedure_id="c5_sop_probe", name="C5 probe procedure", steps=[step],
        success_rate=0.95, invocations_count=8, trigger_pattern="probe",
        tool_sequence=["probe_tool"],
    )


def test_c5_t4_generated_handler_compiles_hermes_home_and_sync_hydration(tmp_path: Path) -> None:
    sop = _make_sop()
    code = generate_handler(sop)
    mod = types.ModuleType("c5_generated_handler")
    exec(compile(code, "<c5_generated_handler>", "exec"), mod.__dict__)
    cls = None
    for attr in vars(mod).values():
        if inspect.isclass(attr) and attr.__module__ == mod.__name__:
            cls = attr
            break
    assert cls is not None, "generated code defines no class"
    try:
        typing.get_type_hints(cls)
        typing.get_type_hints(cls.run)
    except NameError as exc:
        pytest.fail(f"generated handler has unresolved type names (NameError: {exc}); code head:\n{code[:400]}")

    home = tmp_path / "hermes_home_override"
    old_home = os.environ.get("HERMES_HOME")
    os.environ["HERMES_HOME"] = str(home)
    try:
        out = compile_sop_to_skill(sop)
        assert str(out).startswith(str(home / "skills")), (
            f"compile_sop_to_skill ignored HERMES_HOME, wrote to {out}"
        )
    finally:
        if old_home is None:
            os.environ.pop("HERMES_HOME", None)
        else:
            os.environ["HERMES_HOME"] = old_home

    class _GetOnlyKV:
        def __init__(self, recs: dict[str, dict[str, Any]]) -> None:
            self.recs = recs
            self.get_sync_calls = 0
            self.get_calls = 0

        def list_prefix_keys_sync(self, prefix: str, limit: int = 50) -> list[str]:
            return [k for k in self.recs if k.startswith(prefix)]

        async def get(self, key: str):
            self.get_calls += 1
            return self.recs.get(key)

        def get_sync(self, key: str):
            self.get_sync_calls += 1
            return self.recs.get(key)

    payload = {
        "sop_id": "c5_sop_kv", "name": "KV SOP", "status": "active",
        "steps": [{"step_id": 1, "tool_name": "alpha", "parameters": {}, "expected_outcome": "ok"}],
        "trigger_signature": "alpha", "tool_sequence": "alpha",
        "precondition_predicates": ["p:ready"], "postcondition_predicates": ["q:done"],
        "epistemic_status": "VERIFIED",
    }
    rec = {"key": "sop:procedure:c5_sop_kv", "value": payload, "metadata": {"status": "active"},
           "confidence": 0.9, "source": "agent_inference", "reason": "seed"}
    kv_probe = _GetOnlyKV({"sop:procedure:c5_sop_kv": rec})
    baker = SleepBaker()
    n = baker.hydrate_from_kv(kv_probe)
    assert n == 1, f"hydration dropped the SOP (got {n} baked_sops={list(baker.baked_sops)})"
    assert kv_probe.get_sync_calls > 0 and kv_probe.get_calls == 0, (
        f"hydrate_from_kv used async get() ({kv_probe.get_calls}) instead of get_sync() "
        f"({kv_probe.get_sync_calls}) -> coroutine objects poison records"
    )
