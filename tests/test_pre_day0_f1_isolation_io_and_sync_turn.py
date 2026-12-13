"""Cycle F1 RED/GREEN suite: restart session isolation via reach, D1/D2 concurrency & fsync coalescing, sync_turn JEPA, MCTS skip gate."""
from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import pytest

from atlas_memory.cognition.candidates import gather_candidates
from atlas_memory.cognition.engine import HybridMemoryEngine
from atlas_memory.cognition.read_pipeline import PrefetchEngine
from atlas_memory.math.inference import build_epistemic_inquiry
from atlas_memory.math.manifolds import get_stiefel_projector
from atlas_memory.runtime.rpc import MemoryController
from atlas_memory.spec.contracts import EpistemicInquiryEnvelope
from atlas_memory.spec.models import ActionPlan, EpistemicSource, MemoryRecord
from atlas_memory.substrate.hot_buffer import extract_effective_session
from atlas_memory.substrate.kv_wal import VerifiedKVStore
from atlas_memory.substrate.vector_index import load_vector_backend
from atlas_memory.substrate.write_path import EpistemicWritePath


@pytest.mark.asyncio
async def test_f1_t1_restart_session_isolation_via_reach_and_hermes_persistent_global(tmp_path: Path) -> None:
    """F1-T1: extract_effective_session & restart KV isolation respect reach='session:<id>', and hermes_persistent is global."""
    assert extract_effective_session("fact:s3:alpha_net", {"reach": "session:sess_A"}) == "sess_A"

    db_path = str(tmp_path / "kv.db")
    audit_path = str(tmp_path / "audit.db")
    kv1 = VerifiedKVStore(db_path=db_path, audit_db_path=audit_path)
    wp1 = EpistemicWritePath(kv_store=kv1)
    # Persist record with explicit reach="session:sess_A" and NO "session_id" key in metadata
    wp1.write(
        "fact:s3:alpha_net",
        "Alpha net internal endpoint 10.20.30.40",
        confidence=0.93,
        metadata={"reach": "session:sess_A", "subject": "alpha_net", "predicate": "endpoint"},
    )
    wp1.write(
        "fact:s3:shared_doc",
        "Shared cluster protocol alpha_net v2",
        confidence=0.92,
        session_id="hermes_persistent",
        metadata={"subject": "alpha_net", "predicate": "protocol"},
    )
    shared_row = kv1.get_sync("fact:s3:shared_doc")
    assert shared_row is not None
    assert shared_row.get("reach") == "global_domain", f"Expected global_domain, got {shared_row.get('reach')!r}"
    await kv1.close()

    # Reopen disk store (simulated daemon restart)
    kv2 = VerifiedKVStore(db_path=db_path, audit_db_path=audit_path)
    try:
        cands_b = await gather_candidates("alpha_net", session_id="sess_B", kv_store=kv2)
        keys_b = {str(c.get("key") or "") for c in cands_b}
        assert "fact:s3:alpha_net" not in keys_b, f"Private sess_A record leaked into sess_B after restart: {keys_b}"
        assert "fact:s3:shared_doc" in keys_b

        cands_a = await gather_candidates("alpha_net", session_id="sess_A", kv_store=kv2)
        keys_a = {str(c.get("key") or "") for c in cands_a}
        assert "fact:s3:alpha_net" in keys_a
        assert "fact:s3:shared_doc" in keys_a
    finally:
        await kv2.close()


@pytest.mark.asyncio
async def test_f1_t2_frontier_pid_thread_safety_and_remember_fsync_coalescing(tmp_path: Path) -> None:
    """F1-T2: Zero race on _epistemic_frontier/PID across 8 threads & remember hot-path heavy fsync coalescing."""
    engine = HybridMemoryEngine.create_default(
        db_path=str(tmp_path / "engine_kv.db"),
        vector_location=str(tmp_path / "vec"),
        ladybug_path=str(tmp_path / "graph"),
        vector_backend=load_vector_backend(),
        require_disk=False,
    )
    pe = PrefetchEngine(engine=engine)
    engine._prefetch_engine = pe
    sensing = engine.active_sensing

    # Seed baseline inquiry
    init_inq = build_epistemic_inquiry(
        query="core gateway check",
        decision_state="ABSTAIN_UNKNOWN",
        u_epist_nats=1.2,
        u_contra_nats=0.0,
        entities=["GatewayBase"],
    )
    if init_inq is not None:
        sensing.open_inquiry(init_inq)

    # 1. Concurrency test: 6 writers mutating frontier & PID while 2 readers persist 500x
    errors: list[BaseException] = []
    persist_failures: list[int] = []
    stop_evt = threading.Event()

    def _writer(tid: int) -> None:
        try:
            for step in range(90):
                eid = f"inq_race_{tid}_{step % 15}"
                sensing.open_inquiry(
                    EpistemicInquiryEnvelope(
                        inquiry_id=eid,
                        uncertainty_type="EPISTEMIC_GAP",
                        missing_or_conflicting_entities=(f"Entity_{tid}_{step}",),
                        expected_info_gain_nats=0.8,
                        disambiguating_probe=f"probe {tid} {step}",
                        query=f"query {tid} {step}",
                        status="OPEN",
                        created_at=1_700_000_000.0 + float(step),
                    )
                )
                sensing.resolve_matching_inquiries(f"Entity_{tid}_{step}", "resolved", confidence=0.95)
                pe.record_conformal_feedback(covered=(step % 3 != 0))
        except BaseException as exc:
            errors.append(exc)

    def _reader() -> None:
        try:
            for idx in range(250):
                front = sensing.get_open_frontier()
                assert isinstance(front, list)
                ok = engine.persist_cognitive_control_state(tmp_path)
                if not ok:
                    persist_failures.append(idx)
                if stop_evt.is_set() and idx >= 249:
                    break
        except BaseException as exc:
            errors.append(exc)

    writers = [threading.Thread(target=_writer, args=(idx,)) for idx in range(6)]
    readers = [threading.Thread(target=_reader) for _ in range(2)]
    for t in (*writers, *readers):
        t.start()
    for t in writers:
        t.join()
    stop_evt.set()
    for t in readers:
        t.join()
    assert not errors, f"Concurrent D1 frontier/PID errors: {errors}"
    assert not persist_failures, f"persist_cognitive_control_state returned False {len(persist_failures)} times"

    # 2. D2 fsync coalescing test: wrap heavy persist methods with delegating counters (0 mocks)
    ttt_calls = 0
    parquet_calls = 0
    orig_ttt_persist = engine.ttt.persist_state
    orig_sync_parquet = engine.trajectory_buffer.sync_to_default_parquet

    def _counting_ttt_persist(*args: object, **kwargs: object) -> bool:
        nonlocal ttt_calls
        ttt_calls += 1
        return bool(orig_ttt_persist(*args, **kwargs))

    def _counting_sync_parquet(*args: object, **kwargs: object) -> object:
        nonlocal parquet_calls
        parquet_calls += 1
        return orig_sync_parquet(*args, **kwargs)

    engine.ttt.persist_state = _counting_ttt_persist  # type: ignore[method-assign]
    engine.trajectory_buffer.sync_to_default_parquet = _counting_sync_parquet  # type: ignore[method-assign]

    for idx in range(50):
        rec = MemoryRecord(
            subject=f"fact:coalesce_{idx}:slot",
            predicate="state",
            object=f"stable value {idx}",
            confidence=0.92,
            source_type=EpistemicSource.USER_EXPLICIT,
            source_session_id="f1_coalesce",
        )
        await engine.commit_observation(rec)
        if idx == 0:
            engine.record_mental_transition(
                ActionPlan(name="observe", parameters={"idx": idx}),
                session_id="f1_coalesce",
            )
        fut = engine._l0_future
        if fut is not None:
            fut.result(timeout=5.0)

    assert ttt_calls <= 3, f"Hot-path remember triggered {ttt_calls} heavy TTT .zst writes (expected <= 3)"
    assert parquet_calls <= 3, f"Hot-path remember triggered {parquet_calls} parquet rewrites (expected <= 3)"

    before_ckpt_ttt = ttt_calls
    before_ckpt_pq = parquet_calls
    assert engine.checkpoint(tmp_path) is True
    assert ttt_calls == before_ckpt_ttt + 1
    assert parquet_calls == before_ckpt_pq + 1
    zst_files = list(tmp_path.glob("*.zst"))
    assert len(zst_files) >= 4, f"Expected all 4 .zst checkpoints, found {[p.name for p in zst_files]}"
    assert (tmp_path / "trajectories.parquet").is_file()
    await engine.kv.close()


@pytest.mark.asyncio
async def test_f1_t3_sync_turn_grounds_jepa_latent_state(tmp_path: Path) -> None:
    """F1-T3: sync_turn feeds turn text/ONNX projection into JEPA so distinct turns diverge semantically."""
    engine = HybridMemoryEngine.create_default(
        db_path=str(tmp_path / "jepa_kv.db"),
        vector_location=str(tmp_path / "jepa_vec"),
        ladybug_path=str(tmp_path / "jepa_graph"),
        vector_backend=load_vector_backend(),
        require_disk=False,
    )
    ctrl = MemoryController(engine=engine, write_path=engine.write_path)

    res1 = await ctrl._handle_sync_turn({
        "user_msg": "Jak komunikuje się pamięć epizodyczna?",
        "assistant_msg": "Przez Unix Domain Socket.",
        "session_id": "f1_sync_s1",
    })
    assert res1.get("status") == "ok"
    v_sock = np.asarray(engine.latent.current_state.vector, dtype=np.float64)
    v_sock_unit = v_sock / max(1e-12, float(np.linalg.norm(v_sock)))

    res2 = await ctrl._handle_sync_turn({
        "user_msg": "Jaka jest temperatura rdzenia reaktora?",
        "assistant_msg": "Temperatura wynosi 420 kelwinów w strefie chłodzenia.",
        "session_id": "f1_sync_s1",
    })
    assert res2.get("status") == "ok"
    v_temp = np.asarray(engine.latent.current_state.vector, dtype=np.float64)
    v_temp_unit = v_temp / max(1e-12, float(np.linalg.norm(v_temp)))

    cos_turns = float(np.dot(v_sock_unit, v_temp_unit))
    assert cos_turns < 0.99, f"Expected distinct semantic turns in JEPA, got cos={cos_turns:.6f}"

    raw_fact = np.asarray(
        engine.vector_store.encoder.encode(
            "Pamięć epizodyczna ATLAS komunikuje się wyłącznie przez gniazdo Unix Domain Socket."
        ),
        dtype=np.float64,
    )
    v32_fact = np.asarray(get_stiefel_projector().project(raw_fact, target_dim=32), dtype=np.float64)
    v32_fact /= max(1e-12, float(np.linalg.norm(v32_fact)))
    assert float(np.dot(v32_fact, v_sock_unit)) > 0.0
    await engine.kv.close()


def test_f1_t4_routine_mcts_skip_gate_and_negative_controls() -> None:
    """F1-T4: Routine safe hit skips heavy MCTS, while conflict/causal/CPoF/deep controls force MCTS."""
    base_kw = {
        "selected": [{"key": "fact:a", "score": 0.62}],
        "has_direct_conflict": False,
        "is_causal_voc": False,
        "cpof_cnt": 0,
        "max_sev_voc": 0.05,
        "u_contra_nats": 0.0,
        "u_epist_nats": 0.80,
        "top1_score": 0.62,
        "regime_label": "MODERATE_SEARCH",
    }
    assert PrefetchEngine._should_skip_compact_sys2(**base_kw) is True

    negative_overrides = [
        {"has_direct_conflict": True},
        {"u_contra_nats": 0.25},
        {"is_causal_voc": True},
        {"max_sev_voc": 0.25},
        {"cpof_cnt": 1},
        {"regime_label": "DEEP_COUNTERFACTUAL"},
    ]
    for ov in negative_overrides:
        kw = {**base_kw, **ov}
        assert PrefetchEngine._should_skip_compact_sys2(**kw) is False, f"Gate wrongly skipped MCTS for {ov}"
