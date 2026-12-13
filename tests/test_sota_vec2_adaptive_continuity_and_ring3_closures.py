"""VECTOR 2 Lane A: adaptive continuity + Ring-3 closures (V2-T1..T3), zero mocks, in-process.

RED->GREEN gate for the SOTA adaptive-continuity workstream. Pinned inter-lane contract:

  V2-T1  ZERO-AMNESIA RESTART. A live HybridMemoryEngine with an attached PrefetchEngine
         (ConformalPIDController) and ActiveSensingEngine persists its cognitive control
         state through ``engine.checkpoint()`` into ONE Ring-2 archive
         ``<base_dir>/cognitive_control_state.zst`` (msgspec msgpack + Zstd, Zstd frame
         magic 0x28 0xB5 0x2F 0xFD, no scattered JSON). A FRESH engine on the same
         base_dir (SIGTERM -> start) hydrates regime thresholds (0.24, 0.68),
         sleep_cycles_completed/last_sleep_ts, the conformal quantile/steps (after
         ``attach_prefetch_engine``) and the OPEN domain inquiries (after
         ``attach_active_sensing``). Ephemeral ``self:*`` pings are NEVER persisted.
         Negative control: a corrupt archive degrades to a clean boot (defaults, no
         crash) and logs a WARNING through the real ``atlas.agi`` logger.

  V2-T2  COUNTERFACTUAL DREAMING. ``MemoryAuditor.run_counterfactual_dreaming()`` replays
         the painful episode through the planner; a plan with expected_free_energy_G == 0.0
         against a historical actual_g == 0.50 must yield delta_g == 0.50 and persist a
         ``lesson:counterfactual:*`` record (lessons_count > 0). A zero G is a REAL
         measurement, not a missing value: it must not be coalesced back to actual_g.

  V2-T3  Ring-3 functional-slot revision. ``ConflictArbiter.arbitrate`` must flag the
         cross-namespace slot revision ``config:svc_alpha:port`` (9090) vs the established
         ``fact:svc_alpha:port`` (8080) as a conflict (action != 'accept'); the SAME value
         (8080/8080) is not a conflict and is accepted.

Zero unittest.mock: every collaborator is a real class instance; the only injection is a
real duck-typed planner object installed on the live auditor's engine (W4A precedent for
swapping a real method on a live instance). No PII: entities are synthetic service ids.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import pytest

_CTRL_FILENAME = "cognitive_control_state.zst"
_ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"
_PINNED_FIELDS = (
    "schema_version",
    "regime_low",
    "regime_high",
    "sleep_cycles_completed",
    "last_sleep_ts",
    "conformal_quantile",
    "conformal_steps",
    "conformal_integral",
    "conformal_prev_err",
    "open_frontier",
)


class _ListLogHandler(logging.Handler):
    """Collects (levelno, message) records from the real ``atlas.agi`` logger."""

    def __init__(self) -> None:
        super().__init__()
        self.records: list[tuple[int, str]] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append((int(record.levelno), record.getMessage()))


def _require_cognitive_control_api() -> Any:
    """Asserts the pinned Ring-2 archive API exists before exercising it."""
    from atlas_memory.substrate import checkpoints as ckpt

    missing = [
        name
        for name in ("CognitiveControlSnapshot", "save_cognitive_control_state", "load_cognitive_control_state")
        if not hasattr(ckpt, name)
    ]
    assert not missing, f"pinned Ring-2 cognitive-control API missing from substrate.checkpoints: {missing}"
    return ckpt


def _make_engine(base: Path, *, sensing: Any = None) -> Any:
    """Builds a real HybridMemoryEngine over real on-disk stores rooted at ``base``."""
    from atlas_memory.cognition.engine import HybridMemoryEngine
    from atlas_memory.substrate.graph_store import LadybugGraphStore
    from atlas_memory.substrate.kv_wal import VerifiedKVStore
    from atlas_memory.substrate.vector_index import DeterministicFallbackEncoder, USearchVectorStore

    kv = VerifiedKVStore(db_path=str(base / "memory.db"), audit_db_path=str(base / "audit.db"))
    vec = USearchVectorStore(
        location=str(base / "vec_idx"), dimension=64, encoder=DeterministicFallbackEncoder(dimension=64),
    )
    graph = LadybugGraphStore(db_path=str(base / "graph"))
    return HybridMemoryEngine(
        vector_store=vec, graph_client=graph, kv_store=kv, active_sensing_engine=sensing,
    )


def _open_domain_inquiry(sensing: Any, *, inquiry_id: str, entity: str, created_at: float) -> Any:
    """Registers a real domain OED inquiry through the existing public API."""
    from atlas_memory.spec.contracts import EpistemicInquiryEnvelope

    return sensing.open_inquiry(
        EpistemicInquiryEnvelope(
            inquiry_id=inquiry_id,
            uncertainty_type="EPISTEMIC_GAP",
            missing_or_conflicting_entities=(entity,),
            expected_info_gain_nats=1.20,
            disambiguating_probe=f"read live port of {entity}",
            query=f"what is the live port of {entity}?",
            created_at=created_at,
        )
    )


def _open_self_ping(sensing: Any, *, inquiry_id: str, created_at: float) -> Any:
    """Registers the ephemeral drift-sleep heartbeat exactly as sleep_pipeline emits it."""
    from atlas_memory.spec.contracts import EpistemicInquiryEnvelope

    return sensing.open_inquiry(
        EpistemicInquiryEnvelope(
            inquiry_id=inquiry_id,
            uncertainty_type="EPISTEMIC_GAP",
            missing_or_conflicting_entities=("self:introspection",),
            expected_info_gain_nats=0.70,
            disambiguating_probe="drift heartbeat",
            query="is my own state drifting?",
            created_at=created_at,
        )
    )


def _frontier_entities(sensing: Any) -> list[str]:
    """Flattens get_open_frontier() into a single entity list (real public API)."""
    out: list[str] = []
    for entry in sensing.get_open_frontier():
        entities = entry.missing_or_conflicting_entities if hasattr(entry, "missing_or_conflicting_entities") else (entry.get("missing_or_conflicting_entities") or ())
        out.extend(str(e) for e in entities)
    return out


# ---------------------------------------------------------------------------
# V2-T1: zero amnesia after a real restart (regime / sleep / conformal / frontier).
# ---------------------------------------------------------------------------


def test_v2_t1_zero_amnesia_restart_from_cognitive_control_snapshot(tmp_path: Path) -> None:
    from atlas_memory.cognition.active_sensing import ActiveSensingEngine
    from atlas_memory.cognition.read_pipeline import PrefetchEngine

    ckpt = _require_cognitive_control_api()

    # Pinned frozen schema: msgspec struct with defaults (schema_version == 1).
    fields = getattr(ckpt.CognitiveControlSnapshot, "__struct_fields__", ())
    for name in _PINNED_FIELDS:
        assert name in fields, f"CognitiveControlSnapshot missing pinned field {name!r}: {fields}"
    blank = ckpt.CognitiveControlSnapshot()
    assert blank.schema_version == 1
    assert blank.regime_low is None and blank.conformal_quantile is None
    assert list(blank.open_frontier) == []

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    sensing = ActiveSensingEngine()
    engine = _make_engine(run_dir, sensing=sensing)
    assert engine.base_dir == run_dir
    for hook in ("attach_prefetch_engine", "attach_active_sensing", "checkpoint"):
        assert callable(getattr(engine, hook, None)), f"pinned HybridMemoryEngine hook missing: {hook}"

    prefetch = PrefetchEngine(engine=engine)
    q0 = float(prefetch._conformal_pid.quantile)
    prefetch.record_conformal_feedback(covered=False)
    prefetch.record_conformal_feedback(covered=False)
    q_before = float(prefetch._conformal_pid.quantile)
    steps_before = int(prefetch._conformal_pid.steps)
    assert q_before > q0 and steps_before == 2

    _open_domain_inquiry(sensing, inquiry_id="oed:svc:valve_alpha", entity="svc:valve_alpha", created_at=time.time())
    _open_self_ping(sensing, inquiry_id="introspection_latest", created_at=time.time() + 1.0)
    engine.attach_prefetch_engine(prefetch)
    engine.attach_active_sensing(sensing)

    engine._regime_thresholds = (0.24, 0.68)
    engine.sleep_cycles_completed = 3
    engine.last_sleep_ts = 1764900000.0

    assert engine.checkpoint(run_dir) is True
    archive = run_dir / _CTRL_FILENAME
    assert archive.is_file(), f"engine.checkpoint() must persist {_CTRL_FILENAME} in base_dir"
    assert archive.stat().st_size > 0
    assert archive.read_bytes()[:4] == _ZSTD_MAGIC, "cognitive control archive must be a Zstd frame"
    # ONE binary archive: no per-field JSON sprawl next to it.
    sprawl = [p.name for p in run_dir.iterdir() if p.suffix == ".json" and "cognit" in p.name.lower()]
    assert sprawl == [], f"cognitive control state must not be split into JSON files: {sprawl}"

    persisted = ckpt.load_cognitive_control_state(run_dir)
    assert persisted is not None and persisted.schema_version == 1
    assert (persisted.regime_low, persisted.regime_high) == pytest.approx((0.24, 0.68))
    assert int(persisted.sleep_cycles_completed) == 3
    assert float(persisted.last_sleep_ts) == pytest.approx(1764900000.0)
    assert float(persisted.conformal_quantile) == pytest.approx(q_before, rel=0, abs=1e-12)
    assert int(persisted.conformal_steps) == steps_before

    # SIGTERM -> start: a FRESH engine over the same base_dir, fresh collaborators.
    sensing2 = ActiveSensingEngine()
    engine2 = _make_engine(run_dir, sensing=sensing2)
    prefetch2 = PrefetchEngine(engine=engine2)
    engine2.attach_prefetch_engine(prefetch2)
    engine2.attach_active_sensing(sensing2)

    assert engine2._regime_thresholds == pytest.approx((0.24, 0.68)), "regime thresholds lost across restart"
    assert int(engine2.sleep_cycles_completed) == 3, "sleep cycle counter lost across restart"
    assert float(engine2.last_sleep_ts) == pytest.approx(1764900000.0), "last_sleep_ts lost across restart"
    assert float(prefetch2._conformal_pid.quantile) == pytest.approx(q_before, rel=0, abs=1e-12)
    assert int(prefetch2._conformal_pid.steps) == steps_before
    assert float(prefetch2._last_conformal_quantile) == pytest.approx(q_before, rel=0, abs=1e-12)

    entities = _frontier_entities(sensing2)
    assert "svc:valve_alpha" in entities, f"domain OED inquiry lost across restart: {entities}"
    assert not [e for e in entities if e.startswith("self:")], f"ephemeral self:* ping must not persist: {entities}"

    # NEGATIVE CONTROL: corrupt archive -> clean boot (defaults, no crash) + WARNING.
    bad_dir = tmp_path / "corrupt"
    bad_dir.mkdir()
    (bad_dir / _CTRL_FILENAME).write_bytes(b"\x00\xff\xde\xad" + bytes(range(64)))
    assert ckpt.load_cognitive_control_state(bad_dir) is None

    agi_logger = logging.getLogger("atlas.agi")
    handler = _ListLogHandler()
    agi_logger.addHandler(handler)
    old_level = agi_logger.level
    agi_logger.setLevel(logging.DEBUG)
    try:
        sensing3 = ActiveSensingEngine()
        engine3 = _make_engine(bad_dir, sensing=sensing3)  # must not raise
    finally:
        agi_logger.removeHandler(handler)
        agi_logger.setLevel(old_level)

    assert getattr(engine3, "_regime_thresholds", None) is None
    assert int(engine3.sleep_cycles_completed) == 0
    assert float(engine3.last_sleep_ts) == 0.0
    assert _frontier_entities(sensing3) == []
    warnings = [msg for lvl, msg in handler.records if lvl >= logging.WARNING]
    assert any("cognitive control state" in msg.lower() for msg in warnings), (
        f"corrupt archive must log a WARNING through atlas.agi, got: {warnings[-5:]}"
    )


# ---------------------------------------------------------------------------
# V2-T2: counterfactual dreaming honours a real zero expected_free_energy_G.
# ---------------------------------------------------------------------------


class _ZeroGPlanner:
    """Real duck-typed planner (no mock): returns a genuine MCTSPlanResult with G == 0.0.

    A zero expected free energy is a measurement of a FREE alternative, so the
    counterfactual delta must stay 0.50 instead of collapsing to 0.0.
    """

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def plan(self, **kwargs: Any) -> Any:
        from atlas_memory.spec.models import MCTSPlanResult

        self.calls.append(dict(kwargs))
        return MCTSPlanResult(
            optimal_policy_actions=["verify:svc:valve_alpha"],
            expected_free_energy_G=0.0,
            mcts_latency_us=12.0,
            tree_simulations=int(kwargs.get("n_sims") or 0),
        )


def test_v2_t2_counterfactual_dreaming_keeps_real_zero_g_delta(tmp_path: Path) -> None:
    from atlas_memory.spec.models import ActionPlan, LatentState, PredictedTransition

    base = tmp_path / "dream"
    base.mkdir()
    engine = _make_engine(base)

    dim = int(engine.latent.state_dim)
    state = LatentState(vector=[0.0] * dim, dimension=dim, step_index=1, timestamp=time.time())
    engine.trajectory_buffer.append_transition(
        PredictedTransition(
            previous_state=state,
            action=ActionPlan(name="probe_valve", parameters={"entity": "svc:valve_alpha"}),
            predicted_state=state,
            simulated_reward=0.0,
            uncertainty=0.40,
        ),
        session_id="sess_v2_t2",
        metadata={"entity": "svc:valve_alpha", "actual_cost": 0.50, "prediction_error": 0.0},
    )

    planner = _ZeroGPlanner()
    engine.get_mcts_planner = lambda: planner  # real-method swap on the live instance (W4A)

    result = engine.auditor.run_counterfactual_dreaming(top_k=5)

    assert planner.calls, "counterfactual replay never reached the planner"
    assert result["replay_episodes_n"] == 1, result
    assert result["replay_mean_G"] == pytest.approx(0.0), "planner G == 0.0 must be honoured verbatim"
    assert result["lessons_count"] > 0, (
        f"expected_free_energy_G == 0.0 vs actual_g == 0.50 must persist a lesson, got {result}"
    )
    lesson = result["lessons"][0]
    assert lesson["key"].startswith("lesson:counterfactual:"), lesson
    assert lesson["entity"] == "svc:valve_alpha"
    assert lesson["preferred_action"] == "verify:svc:valve_alpha"
    assert float(lesson["delta_G"]) == pytest.approx(0.50, abs=1e-9)

    stored = engine.kv.get_sync(lesson["key"])
    assert isinstance(stored, dict), f"counterfactual lesson not persisted in KV: {lesson['key']}"
    meta = stored.get("metadata") or {}
    assert meta.get("source") == "counterfactual_sleep_dream"
    assert meta.get("avoid_action") == "probe_valve"
    assert float(meta.get("delta_G")) == pytest.approx(0.50, abs=1e-9)


# ---------------------------------------------------------------------------
# V2-T3: Ring-3 functional slot revision (different value = conflict, same value = accept).
# ---------------------------------------------------------------------------


def test_v2_t3_functional_slot_revision_is_flagged_as_conflict() -> None:
    from atlas_memory.cognition.arbiter import ConflictArbiter

    arbiter = ConflictArbiter()
    established = {"fact:svc_alpha:port": {"value": "8080", "confidence": 0.90}}

    revision = arbiter.arbitrate(
        key="config:svc_alpha:port",
        val="9090",
        confidence=0.80,
        existing_items=established,
    )
    assert revision.is_conflict is True, (
        f"port revision 8080 -> 9090 on the same entity must be a conflict, got {revision.to_dict() if hasattr(revision, 'to_dict') else revision}"
    )
    assert revision.action != "accept", f"functional slot revision must not be silently accepted: {revision.action}"
    assert revision.conflicting_key == "fact:svc_alpha:port", revision.conflicting_key
    assert revision.best_candidate is not None and revision.best_candidate.reason == "functional_slot_revision"

    same_value = arbiter.arbitrate(
        key="config:svc_alpha:port",
        val="8080",
        confidence=0.80,
        existing_items={"fact:svc_alpha:port": {"value": "8080", "confidence": 0.90}},
    )
    assert same_value.is_conflict is False, f"identical value must not raise a conflict: {same_value.action}"
    assert same_value.action == "accept", same_value.action

    # Ring-3 closure invariant: the functional-slot-revision candidate bonus must, on its
    # own, clear high_score_threshold. Otherwise a cross-namespace slot revision whose
    # lexical base is weak (< 35 - bonus) falls through to a silent action='accept'.
    ctx = {
        "key": "config:svc_alpha:port",
        "ex_k": "fact:svc_alpha:port",
        "val": "9090",
        "ex_val": "8080",
        "ex_meta": {"subject": "svc:svc_alpha"},
        "same_entity_root": False,
    }
    detected = ConflictArbiter._detect_functional_slot_revision(ctx)
    assert detected is not None, "functional slot revision detector did not fire on the pinned keys"
    payload, bonus = detected
    assert payload["conflict_type"] == "functional_slot_revision"
    threshold = float(arbiter.config.get("high_score_threshold", 35.0))
    assert float(bonus) >= threshold, (
        f"functional_slot_revision bonus {bonus} < high_score_threshold {threshold}: "
        "a weak-lexical-base slot revision would be silently accepted"
    )
