"""R5-2 Lane A (TEST GATE): runtime isolation, concurrency & SLA contracts.

R5-2-T1: reach="session:<id>" drives effective-session isolation across a disk restart;
         session_id is materialized from the reach column on read; hermes_persistent
         records are global_domain and visible to every session.
R5-2-T2: frontier/PID concurrency SLA (0 RuntimeError, 0 ok=False) under 6 writers +
         2 persisting readers x 500 iterations; fsync storm coalescing (<=3 heavy
         .zst writes / parquet rewrites for 50 fast writes) and explicit
         engine.checkpoint() flushing all 4 .zst artifacts + trajectories.parquet.
R5-2-T3: routine regime short-circuits compact Sys2 (_should_skip_compact_sys2 True;
         every adversarial flip -> False); touch_access is off-thread so synchronous
         recall latency is not blocked, and access_count is still persisted.

0 mocks / 0 unittest.mock: instrumentation wraps real callables and delegates to them.
All state lives under pytest tmp_path; no writes to ~/.hermes/atlas/.
"""
from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path
from typing import Any, Callable

import pytest

from atlas_memory.cognition.candidates import gather_candidates
from atlas_memory.cognition.engine import HybridMemoryEngine
from atlas_memory.cognition.read_pipeline import PrefetchEngine
from atlas_memory.spec.contracts import EpistemicInquiryEnvelope
from atlas_memory.spec.models import ActionPlan, MemoryRecord
from atlas_memory.substrate.hot_buffer import extract_effective_session
from atlas_memory.substrate.kv_wal import VerifiedKVStore
from atlas_memory.substrate.vector_index import load_vector_backend
from atlas_memory.substrate.write_path import EpistemicWritePath

_ZST_ARTIFACTS = (
    "l0_ttt_state.zst",
    "l1_jepa_hopfield.zst",
    "stiefel_projector.zst",
    "cognitive_control_state.zst",
)


def _make_engine(tmp_path: Path) -> HybridMemoryEngine:
    engine = HybridMemoryEngine.create_default(
        db_path=str(tmp_path / "r52_kv.db"),
        vector_location=str(tmp_path / "vec"),
        ladybug_path=str(tmp_path / "graph"),
        vector_backend=load_vector_backend(),
        require_disk=False,
    )
    engine._prefetch_engine = PrefetchEngine(engine=engine)
    return engine


def _wrap_counter(obj: Any, attr: str, counter: list[int]) -> None:
    """Wrap a real method with a delegating call counter (instrumentation, not a mock)."""
    orig: Callable[..., Any] = getattr(obj, attr)

    def _counting(*args: Any, **kwargs: Any) -> Any:
        counter.append(len(counter) + 1)
        return orig(*args, **kwargs)

    setattr(obj, attr, _counting)


# ---------------------------------------------------------------------------
# R5-2-T1a: reach="session:<id>" beats missing metadata["session_id"]
# ---------------------------------------------------------------------------

def test_t1a_extract_effective_session_reach_wins_without_session_id() -> None:
    assert extract_effective_session("fact:s3:alpha_net", {"reach": "session:sess_A"}) == "sess_A"


# ---------------------------------------------------------------------------
# R5-2-T1b: disk KV restart materializes metadata["session_id"] from reach column
# ---------------------------------------------------------------------------

def test_t1b_disk_kv_restart_materializes_session_id_from_reach(tmp_path: Path) -> None:
    db_path, audit_path = str(tmp_path / "t1b_kv.db"), str(tmp_path / "t1b_audit.db")
    kv1 = VerifiedKVStore(db_path=db_path, audit_db_path=audit_path)
    wp1 = EpistemicWritePath(kv_store=kv1)
    # No metadata["session_id"] key at all - only reach declares the session.
    res = wp1.write(
        "fact:s3:alpha_net",
        "Alpha net internal endpoint 10.20.30.40",
        confidence=0.93,
        metadata={"reach": "session:sess_A", "subject": "alpha_net", "predicate": "endpoint"},
    )
    assert res.status == "ok", f"write_path.write rejected the record: {res}"
    row1 = kv1.get_sync("fact:s3:alpha_net")
    assert row1 is not None, "durable fact missing immediately after write"
    assert row1.get("reach") == "session:sess_A"
    kv1.close_sync()

    kv2 = VerifiedKVStore(db_path=db_path, audit_db_path=audit_path)
    try:
        row2 = kv2.get_sync("fact:s3:alpha_net")
        assert row2 is not None, "durable fact lost across restart"
        assert row2.get("reach") == "session:sess_A"
        assert (row2.get("metadata") or {}).get("session_id") == "sess_A", (
            f"session_id not materialized from reach column on read: {row2.get('metadata')!r}"
        )
    finally:
        kv2.close_sync()


# ---------------------------------------------------------------------------
# R5-2-T1c: cross-session gather isolation + hermes_persistent -> global_domain
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_t1c_gather_candidates_isolation_and_hermes_persistent_global(tmp_path: Path) -> None:
    db_path, audit_path = str(tmp_path / "t1c_kv.db"), str(tmp_path / "t1c_audit.db")
    kv1 = VerifiedKVStore(db_path=db_path, audit_db_path=audit_path)
    wp1 = EpistemicWritePath(kv_store=kv1)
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
    # hermes_persistent session record must be materialized as global_domain reach.
    assert shared_row.get("reach") == "global_domain", (
        f"hermes_persistent record must get reach='global_domain', got {shared_row.get('reach')!r}"
    )
    await kv1.close()

    kv2 = VerifiedKVStore(db_path=db_path, audit_db_path=audit_path)
    try:
        cands_b = await gather_candidates("alpha_net", session_id="sess_B", kv_store=kv2)
        keys_b = {str(c.get("key") or "") for c in cands_b}
        assert "fact:s3:alpha_net" not in keys_b, f"private sess_A record leaked into sess_B: {keys_b}"

        cands_a = await gather_candidates("alpha_net", session_id="sess_A", kv_store=kv2)
        keys_a = {str(c.get("key") or "") for c in cands_a}
        assert "fact:s3:alpha_net" in keys_a, f"own-session sess_A record not returned: {keys_a}"
        assert "fact:s3:shared_doc" in keys_a and "fact:s3:shared_doc" in keys_b, (
            f"global_domain record not visible to both sessions: a={keys_a} b={keys_b}"
        )
    finally:
        await kv2.close()


# ---------------------------------------------------------------------------
# R5-2-T2a: frontier/PID concurrency SLA - 6 writers + 2 persisting readers, 500 iters
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_t2a_frontier_concurrency_500_iter_zero_errors_zero_false_ok(tmp_path: Path) -> None:
    engine = _make_engine(tmp_path)
    try:
        sensing = engine.active_sensing
        pe = engine._prefetch_engine
        assert pe is not None
        errors: list[BaseException] = []
        persist_failures: list[int] = []
        none_returns: list[str] = []
        stop_evt = threading.Event()

        def _writer(tid: int) -> None:
            try:
                for step in range(500):
                    eid = f"inq_r52_{tid}_{step % 15}"
                    env = sensing.open_inquiry(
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
                    if env is None:
                        none_returns.append(f"open_inquiry({eid})")
                    closed = sensing.resolve_matching_inquiries(f"Entity_{tid}_{step}", "resolved", confidence=0.95)
                    if not isinstance(closed, list):
                        none_returns.append(f"resolve_matching_inquiries({tid},{step})")
                    pe.record_conformal_feedback(covered=(step % 3 != 0))
            except BaseException as exc:  # noqa: BLE001 - contract is ZERO escaped exceptions
                errors.append(exc)

        def _reader() -> None:
            try:
                for idx in range(500):
                    front = sensing.get_open_frontier()
                    if not isinstance(front, list):
                        none_returns.append(f"get_open_frontier@{idx}")
                    ok = engine.persist_cognitive_control_state(tmp_path)
                    if not ok:
                        persist_failures.append(idx)
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        writers = [threading.Thread(target=_writer, args=(i,)) for i in range(6)]
        readers = [threading.Thread(target=_reader) for _ in range(2)]
        for t in (*writers, *readers):
            t.start()
        for t in writers:
            t.join()
        stop_evt.set()
        for t in readers:
            t.join()

        assert not errors, f"concurrent frontier/persist raised {len(errors)} exceptions: {errors[:3]}"
        assert not persist_failures, f"persist_cognitive_control_state returned ok=False {len(persist_failures)}x"
        assert not none_returns, f"frontier API returned unexpected None/non-list: {none_returns[:3]}"
    finally:
        await engine.kv.close()


# ---------------------------------------------------------------------------
# R5-2-T2b: fsync storm - 50 fast writes coalesce to <=3 heavy .zst / parquet rewrites
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_t2b_fsync_storm_50_fast_writes_coalesce_to_le3_heavy_persists(tmp_path: Path) -> None:
    engine = _make_engine(tmp_path)
    try:
        ttt_calls: list[int] = []
        parquet_calls: list[int] = []
        _wrap_counter(engine.ttt, "persist_state", ttt_calls)
        _wrap_counter(engine.trajectory_buffer, "sync_to_default_parquet", parquet_calls)

        for idx in range(50):
            if idx % 2 == 0:
                res = engine.write_path.write(
                    f"fact:r52:t2b_slot_{idx}",
                    f"Stable durable value for coalescing slot {idx}",
                    confidence=0.9,
                    metadata={"subject": "t2b_slot", "predicate": f"slot_{idx}"},
                    session_id="r52_t2b",
                )
                if res.status not in ("ok", "stored", "no_op"):
                    raise AssertionError(f"write_path.write returned ok=False at idx={idx}: {res}")
            else:
                rec = MemoryRecord(
                    subject=f"t2b_obs_{idx}",
                    predicate="observation",
                    value=f"Observed stable value {idx}",
                    confidence=0.9,
                    source_session_id="r52_t2b",
                    metadata={"subject": f"t2b_obs_{idx}", "predicate": "observation"},
                )
                await engine.commit_observation(rec)
            fut = engine._l0_future
            if fut is not None:
                fut.result(timeout=15.0)

        assert len(ttt_calls) <= 3, f"heavy TTT .zst writes fired {len(ttt_calls)}x for 50 fast writes (expected <=3)"
        assert len(parquet_calls) <= 3, f"trajectories.parquet rewritten {len(parquet_calls)}x for 50 fast writes (expected <=3)"
    finally:
        await engine.kv.close()


# ---------------------------------------------------------------------------
# R5-2-T2c: explicit engine.checkpoint() immediately persists 4x .zst + parquet
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_t2c_explicit_checkpoint_flushes_all_zst_and_parquet(tmp_path: Path) -> None:
    engine = _make_engine(tmp_path)
    try:
        ttt_calls: list[int] = []
        parquet_calls: list[int] = []
        _wrap_counter(engine.ttt, "persist_state", ttt_calls)
        _wrap_counter(engine.trajectory_buffer, "sync_to_default_parquet", parquet_calls)

        rec = MemoryRecord(
            subject="t2c_seed",
            predicate="observation",
            value="Seed record before explicit checkpoint",
            confidence=0.9,
            source_session_id="r52_t2c",
            metadata={"subject": "t2c_seed", "predicate": "observation"},
        )
        await engine.commit_observation(rec)
        # Real public API: a trajectory entry is the precondition for a parquet rewrite.
        engine.record_mental_transition(
            ActionPlan(name="observe", parameters={"idx": 0}),
            session_id="r52_t2c",
        )
        fut = engine._l0_future
        if fut is not None:
            fut.result(timeout=15.0)

        before_ttt, before_pq = len(ttt_calls), len(parquet_calls)
        assert engine.checkpoint(tmp_path) is True, "engine.checkpoint() returned False"
        assert len(ttt_calls) == before_ttt + 1, (
            f"checkpoint must trigger exactly one heavy TTT persist: {before_ttt} -> {len(ttt_calls)}"
        )
        assert len(parquet_calls) == before_pq + 1, (
            f"checkpoint must trigger exactly one parquet rewrite: {before_pq} -> {len(parquet_calls)}"
        )
        for name in _ZST_ARTIFACTS:
            assert (tmp_path / name).is_file(), f"checkpoint did not persist {name}"
        assert (tmp_path / "trajectories.parquet").is_file(), "checkpoint did not persist trajectories.parquet"
    finally:
        await engine.kv.close()


# ---------------------------------------------------------------------------
# R5-2-T3a: routine regime short-circuits compact Sys2
# ---------------------------------------------------------------------------

def test_t3a_routine_regime_skips_compact_sys2() -> None:
    routine_rec = MemoryRecord(subject="alpha_net", predicate="endpoint", value="probe", confidence=0.9)
    is_true = PrefetchEngine._should_skip_compact_sys2(
        selected=[routine_rec],
        has_direct_conflict=False,
        is_causal_voc=False,
        cpof_cnt=0,
        max_sev_voc=0.2,  # < 0.25
        u_contra_nats=0.0,
        u_epist_nats=0.95,
        top1_score=0.58,
        regime_label="CRYSTALLIZED",
    )
    assert is_true is True


# ---------------------------------------------------------------------------
# R5-2-T3b: adversarial flips block the skip + touch_access never blocks recall
# ---------------------------------------------------------------------------

def test_t3b_negative_controls_block_compact_sys2_skip() -> None:
    base: dict[str, Any] = dict(
        selected=[MemoryRecord(subject="alpha_net", predicate="endpoint", value="probe", confidence=0.9)],
        has_direct_conflict=False,
        is_causal_voc=False,
        cpof_cnt=0,
        max_sev_voc=0.2,
        u_contra_nats=0.0,
        u_epist_nats=0.95,
        top1_score=0.58,
        regime_label="CRYSTALLIZED",
    )
    flips: dict[str, dict[str, Any]] = {
        "has_direct_conflict=True": {"has_direct_conflict": True},
        "u_contra>0": {"u_contra_nats": 0.05},
        "is_causal_voc=True": {"is_causal_voc": True},
        "max_sev>=0.25": {"max_sev_voc": 0.25},
    }
    for label, override in flips.items():
        kwargs = dict(base)
        kwargs.update(override)
        assert PrefetchEngine._should_skip_compact_sys2(**kwargs) is False, (
            f"negative control {label} must keep _should_skip_compact_sys2 False"
        )


@pytest.mark.asyncio
async def test_t3b_touch_access_offthread_recall_latency_and_access_count(tmp_path: Path) -> None:
    engine = _make_engine(tmp_path)
    pe = engine._prefetch_engine
    assert pe is not None
    try:
        res = engine.write_path.write(
            "fact:r52:zeta_quorom_probe",
            "Zeta quorom probe endpoint alpha_net for recall latency",
            confidence=0.93,
            metadata={"subject": "zeta_quorom_probe", "predicate": "endpoint"},
            session_id="r52_t3b",
        )
        assert res.status == "ok", f"seed write rejected: {res}"

        # Warm-up (real objects, no mocks) so the timing baseline is stable.
        warm = await pe.prefetch("zeta_quorom_probe alpha_net", session_id="r52_t3b", force=True)
        assert warm, "recall must return the seeded record (precondition for touch_access path)"

        # Wrap the real touch_access_batch_sync with a deliberately slow delegate.
        kv = engine.kv
        orig_touch = kv.touch_access_batch_sync
        touch_calls: list[list[str]] = []
        slow_s = 1.0

        def _slow_touch(keys: Any, _orig=orig_touch, _calls=touch_calls) -> int:
            _calls.append([str(k) for k in keys])
            time.sleep(slow_s)
            return int(_orig(keys))

        kv.touch_access_batch_sync = _slow_touch  # type: ignore[method-assign]

        t0 = time.monotonic()
        hits = await pe.prefetch("zeta_quorom_probe alpha_net", session_id="r52_t3b", force=True)
        elapsed = time.monotonic() - t0
        assert hits, "recall returned no records"
        assert elapsed < slow_s, (
            f"touch_access blocked synchronous recall return: recall took {elapsed:.3f}s "
            f"with a {slow_s:.1f}s touch delegate (must be off-thread)"
        )
        # Give the background touch executor its slice, then verify the counter still landed.
        await asyncio.sleep(slow_s + 0.5)
        assert touch_calls, "touch_access_batch_sync was never invoked for the winners"
        row = kv.get_sync("fact:r52:zeta_quorom_probe")
        assert row is not None
        meta = row.get("metadata") or {}
        access_count = int(row.get("access_count") or meta.get("access_count") or 0)
        assert access_count >= 1, f"access_count not preserved/incremented after touch: row={row!r}"
    finally:
        await engine.kv.close()


# ---------------------------------------------------------------------------
# R5-2-T1d: legacy-row backfill must map neutral sessions (hermes_persistent)
# to reach=global_domain - never to "session:hermes_persistent".
# ---------------------------------------------------------------------------

def test_t1d_backfill_maps_neutral_session_to_global_domain(tmp_path: Path) -> None:
    import sqlite3 as sqlite3_mod

    from atlas_memory.substrate.state_repo import (
        _backfill_epistemic_envelopes,
        init_state_variables_schema,
    )

    conn = sqlite3_mod.connect(str(tmp_path / "legacy_r52.db"))
    conn.row_factory = sqlite3_mod.Row
    try:
        init_state_variables_schema(conn)
        now = time.time()
        legacy_rows = [
            ("fact:s3:legacy_persistent", '{"session_id": "hermes_persistent"}'),
            ("fact:s3:legacy_private", '{"session_id": "sess_A"}'),
            ("fact:s3:legacy_global_tok", '{"session_id": "global"}'),
        ]
        for key, meta_json in legacy_rows:
            conn.execute(
                "INSERT INTO state_variables (key, value, confidence, timestamp, metadata, "
                "value_hash, falsifier, reach, derivation_envelope, epistemic_status) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (key, '"legacy value"', 0.9, now, meta_json, None, None, None, None, "active"),
            )
        conn.commit()
        _backfill_epistemic_envelopes(conn.cursor())
        conn.commit()
        reach_by_key = {str(r["key"]): r["reach"] for r in conn.execute("SELECT key, reach FROM state_variables")}
        assert reach_by_key["fact:s3:legacy_persistent"] == "global_domain", (
            f"neutral session 'hermes_persistent' backfilled as {reach_by_key['fact:s3:legacy_persistent']!r} "
            "(must be global_domain, never session:hermes_persistent)"
        )
        assert reach_by_key["fact:s3:legacy_global_tok"] == "global_domain", (
            f"neutral session 'global' backfilled as {reach_by_key['fact:s3:legacy_global_tok']!r}"
        )
        # Positive control: an explicit session keeps a session-scoped reach.
        assert reach_by_key["fact:s3:legacy_private"] == "session:sess_A", (
            f"explicit session lost its scoped reach: {reach_by_key['fact:s3:legacy_private']!r}"
        )
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# R5-2-T2d: a dump already in flight must not swallow the newer L0 step delta
# (dirty flag + follow-up persist), so the durable counter never lags.
# ---------------------------------------------------------------------------

def test_t2d_l0_persist_delta_not_lost_when_dump_in_flight(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    engine = _make_engine(tmp_path)
    ttt = engine.ttt
    assert ttt is not None
    kv = engine.kv
    assert kv is not None
    real_save = kv.save_l0_step_counter
    saved: list[int] = []
    started = threading.Event()
    release = threading.Event()

    def _slow_save(step_count: int, total_energy: float = 0.0) -> None:
        saved.append(int(step_count))
        started.set()
        release.wait(10.0)
        real_save(int(step_count), float(total_energy))

    monkeypatch.setattr(kv, "save_l0_step_counter", _slow_save)
    try:
        ttt.lifetime_step_count = 11
        engine._schedule_l0_persist()
        assert started.wait(10.0), "background L0 persist never called save_l0_step_counter"

        # Newer delta arrives while the first dump is still in flight.
        ttt.lifetime_step_count = 12
        engine._schedule_l0_persist()
        release.set()

        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            fut = engine._l0_future
            in_flight = fut is not None and not fut.done()
            dirty = engine._l0_persist_dirty if hasattr(engine, "_l0_persist_dirty") else False
            if not in_flight and not dirty:
                break
            time.sleep(0.02)

        persisted = kv.load_l0_step_counter()
        assert persisted is not None, "durable L0 counter row missing after persisting"
        assert int(persisted["step_count"]) >= 12, (
            f"L0 step delta lost: durable counter={persisted['step_count']} while ttt.step_count=12 "
            f"(saves recorded: {saved})"
        )
    finally:
        release.set()
        fut = engine._l0_future
        if fut is not None:
            fut.result(timeout=15.0)
        engine.kv.close_sync()
