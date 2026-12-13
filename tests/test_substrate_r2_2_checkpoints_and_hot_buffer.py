"""R2-2 substrate contract (checkpoints.py + hot_buffer.py) - RED gate, zero mocks.

Covers the four R2-2 requirements:

* T1  ArrowTrajectoryBuffer.record_real_trajectory(); latent matrix stays aligned
       with the trimmed (<=2048) column window, incl. the Parquet round-trip.
* T2  O(1)/amortized append_transition storage, hard cap on the step-signature
       vector cache, lock-protected read paths and thread-unique atomic .tmp names.
* T3  HermesSessionHook L1->L2 reconcile() must not materialise phantom empty
       tombstones for keys absent from KV nor rewrite already-superseded records.
* T4  HotBufferPolicy.seed_from_kv() marks seeded entries, take_wave() drains the
       delta queue in ONE critical section, extract_effective_session() honours
       metadata["source_session_id"].
"""

from __future__ import annotations

import asyncio
import inspect
import sqlite3
import threading
import time
from pathlib import Path

import numpy as np

from atlas_memory.math.manifolds import project_vector_orthonormal
from atlas_memory.spec.models import ActionPlan, LatentState, PredictedTransition
from atlas_memory.substrate import hot_buffer as hot_buffer_mod
from atlas_memory.substrate.checkpoints import ArrowTrajectoryBuffer, SubstrateCheckpointStore
from atlas_memory.substrate.hot_buffer import (
    HermesSessionHook,
    HotBufferPolicy,
    extract_effective_session,
)
from atlas_memory.substrate.kv_wal import VerifiedKVStore
from atlas_memory.substrate.write_path import EpistemicWritePath

STATE_DIM = 32
TRIM_KEEP = 2048
CACHE_CAP = 4096


def _vec32(step: int) -> list[float]:
    """Identifiable STATE_DIM vector: vec[0] carries the step index."""
    vec = [0.0] * STATE_DIM
    vec[0] = float(step)
    vec[1] = 1.0
    return vec


def _expected_latent(step: int) -> np.ndarray:
    """Latent row the production path must store for `step` (same real projector)."""
    return project_vector_orthonormal(_vec32(step), target_dim=STATE_DIM).astype(np.float32)


def _transition(step: int) -> PredictedTransition:
    vec = _vec32(step)
    state = LatentState(vector=vec, dimension=STATE_DIM, step_index=0)
    return PredictedTransition(
        previous_state=LatentState(vector=vec, dimension=STATE_DIM, step_index=0),
        action=ActionPlan(name=f"act_{step}"),
        predicted_state=state,
        simulated_reward=0.5,
        uncertainty=0.25,
    )


class _EngineStub:
    """Hand-built engine seam: the hook only reads these four collaborators."""

    def __init__(self, kv: VerifiedKVStore, write_path: EpistemicWritePath, hot_buffer: HotBufferPolicy) -> None:
        self.kv = kv
        self.write_path = write_path
        self.hot_buffer = hot_buffer
        self.trajectory_buffer = None


def _audit_max_seq(kv: VerifiedKVStore, key: str) -> int:
    with sqlite3.connect(str(kv.audit_db_path)) as conn:
        row = conn.execute("SELECT MAX(seq) FROM state_audit_log WHERE key = ?", (key,)).fetchone()
    return -1 if row is None or row[0] is None else int(row[0])


# ---------------------------------------------------------------------------
# T1 - latent matrix must follow the trimmed column window
# ---------------------------------------------------------------------------
def test_r2_2_t1_latent_rows_follow_trimmed_window(tmp_path: Path) -> None:
    buf = ArrowTrajectoryBuffer(state_dim=STATE_DIM)
    steps = [{"tool_name": f"op_{i}", "latent_vector": _vec32(i)} for i in range(2060)]
    buf.record_real_trajectory(steps, session_id="r22_t1")

    assert len(buf) == TRIM_KEEP, f"buffer not trimmed to {TRIM_KEEP}: {len(buf)}"
    mat = buf.to_numpy_latent_matrix()
    assert mat.shape == (TRIM_KEEP, STATE_DIM), f"latent matrix shape mismatch: {mat.shape}"
    assert int(buf._steps[-1]) == 2060, f"step column lost the newest step: {buf._steps[-5:]}"

    exp_first = _expected_latent(12)
    exp_last = _expected_latent(2059)
    assert np.allclose(mat[0], exp_first, atol=1e-6), (
        "latent row 0 does not belong to step 12 (latent matrix was not shifted with the "
        f"trim): got {mat[0][:3]!r} expected {exp_first[:3]!r}"
    )
    assert np.allclose(mat[-1], exp_last, atol=1e-6), (
        f"latent last row is not step 2059: got {mat[-1][:3]!r} expected {exp_last[:3]!r}"
    )

    target = tmp_path / "r22_t1.parquet"
    assert buf.dump_to_parquet(target) is True, "dump_to_parquet refused a non-empty buffer"
    loaded = ArrowTrajectoryBuffer.load_from_parquet(target, state_dim=STATE_DIM)
    lmat = loaded.to_numpy_latent_matrix()
    assert lmat.shape == (TRIM_KEEP, STATE_DIM), f"reloaded latent shape mismatch: {lmat.shape}"
    assert np.allclose(lmat[0], exp_first, atol=1e-6), (
        f"Parquet round-trip lost the alignment of row 0: got {lmat[0][:3]!r} expected {exp_first[:3]!r}"
    )
    assert np.allclose(lmat[-1], exp_last, atol=1e-6), (
        f"Parquet round-trip lost the alignment of the last row: got {lmat[-1][:3]!r} expected {exp_last[:3]!r}"
    )


# ---------------------------------------------------------------------------
# T2a - amortized append_transition (no per-call np.concatenate), data integrity
# ---------------------------------------------------------------------------
def test_r2_2_t2a_append_transition_is_amortized() -> None:
    buf = ArrowTrajectoryBuffer(state_dim=STATE_DIM)
    for i in range(3000):
        buf.append_transition(_transition(i))

    assert len(buf) == 3000, f"append_transition dropped rows: len={len(buf)}"
    mat = buf.to_numpy_latent_matrix()
    assert mat.shape == (3000, STATE_DIM), f"latent matrix shape mismatch: {mat.shape}"
    assert list(int(s) for s in buf._steps) == list(range(1, 3001)), "step ids are not 1..3000"
    assert np.allclose(buf._rewards, np.full(3000, 0.5)), "rewards column desynced"
    assert np.allclose(buf._uncertainties, np.full(3000, 0.25)), "uncertainties column desynced"
    expected = np.asarray([_vec32(i) for i in range(3000)], dtype=np.float32)
    assert np.array_equal(mat, expected), "latent rows do not match the appended transitions"

    src = inspect.getsource(ArrowTrajectoryBuffer.append_transition)
    assert "np.concatenate" not in src, (
        "append_transition still rebuilds columns with np.concatenate per call (O(N^2)); "
        "it must write into preallocated NumPy column stores grown by _ensure_capacity()"
    )


# ---------------------------------------------------------------------------
# T2b - bounded step-signature cache
# ---------------------------------------------------------------------------
def test_r2_2_t2b_step_vector_cache_is_capped() -> None:
    buf = ArrowTrajectoryBuffer(state_dim=STATE_DIM)
    steps = [{"tool_name": f"op_{i}", "parameters": {"idx": i}} for i in range(CACHE_CAP + 200)]
    buf.record_real_trajectory(steps, session_id="r22_t2b")
    cache_size = len(buf._step_vector_cache)
    assert cache_size <= CACHE_CAP, (
        f"_step_vector_cache grew unbounded: {cache_size} entries (cap {CACHE_CAP})"
    )


# ---------------------------------------------------------------------------
# T2c - read paths hold the buffer lock
# ---------------------------------------------------------------------------
def test_r2_2_t2c_read_paths_hold_lock() -> None:
    readers = {
        "trajectories": ArrowTrajectoryBuffer.trajectories.fget,
        "to_numpy_latent_matrix": ArrowTrajectoryBuffer.to_numpy_latent_matrix,
        "to_zero_copy_tensor": ArrowTrajectoryBuffer.to_zero_copy_tensor,
        "max_step_id": ArrowTrajectoryBuffer.max_step_id.fget,
        "__len__": ArrowTrajectoryBuffer.__len__,
    }
    unlocked = [name for name, fn in readers.items() if "self._lock" not in inspect.getsource(fn)]
    assert not unlocked, f"read paths run without `with self._lock:`: {unlocked}"

    buf = ArrowTrajectoryBuffer(state_dim=STATE_DIM)
    errors: list[str] = []
    lock = threading.Lock()

    def writer() -> None:
        try:
            for i in range(400):
                buf.append_transition(_transition(i))
        except BaseException as exc:  # noqa: BLE001 - recorded and asserted below
            with lock:
                errors.append(f"append_transition: {exc!r}")

    def reader() -> None:
        try:
            for _ in range(400):
                n = buf.__len__()
                mat = buf.to_numpy_latent_matrix()
                assert mat.ndim == 2 and mat.shape[1] == STATE_DIM
                assert mat.shape[0] <= 400 and n <= 400
                _ = buf.max_step_id
                _ = buf.to_zero_copy_tensor().shape
        except BaseException as exc:  # noqa: BLE001 - recorded and asserted below
            with lock:
                errors.append(f"reader: {exc!r}")

    threads = [threading.Thread(target=writer), threading.Thread(target=reader), threading.Thread(target=reader)]
    for th in threads:
        th.start()
    for th in threads:
        th.join(timeout=60.0)

    assert not errors, f"concurrent readers/writers raised: {errors[:3]}"
    assert len(buf) == 400, f"concurrent appends lost rows: {len(buf)}"


# ---------------------------------------------------------------------------
# T2d - thread-unique atomic .tmp names (6 writers, same target)
# ---------------------------------------------------------------------------
def test_r2_2_t2d_atomic_tmp_names_are_thread_unique(tmp_path: Path) -> None:
    store = SubstrateCheckpointStore()
    target_dir = tmp_path / "ckpt_r22"
    target_dir.mkdir()

    errors: list[str] = []
    flags: list[bool] = []
    lock = threading.Lock()

    def worker(idx: int) -> None:
        for it in range(30):
            payload = f"payload-{idx}-{it}-".encode() * 64
            try:
                ok = store.write_atomic_bytes(target_dir, "shared.zst", payload)
                with lock:
                    flags.append(bool(ok))
            except BaseException as exc:  # noqa: BLE001
                with lock:
                    errors.append(f"write_atomic_bytes[{idx},{it}]: {exc!r}")
            try:
                store.save_json_atomic(target_dir / "shared.json", {"worker": idx, "iter": it})
            except BaseException as exc:  # noqa: BLE001
                with lock:
                    errors.append(f"save_json_atomic[{idx},{it}]: {exc!r}")

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
    for th in threads:
        th.start()
    for th in threads:
        th.join(timeout=120.0)

    assert not errors, f"concurrent atomic writes collided on the .tmp path: {errors[:3]}"
    assert len(flags) == 180, f"write_atomic_bytes did not run every call: {len(flags)}"
    assert all(flags), f"write_atomic_bytes reported failure under 6-thread contention: {flags.count(False)}/180"

    leftovers = sorted(p.name for p in target_dir.iterdir() if ".tmp" in p.name)
    assert leftovers == [], f"atomic writers left .tmp litter behind: {leftovers}"

    final = store.read_bytes(target_dir, "shared.zst")
    assert final is not None and final.startswith(b"payload-"), f"final .zst payload corrupt: {final!r}"
    meta = store.load_json_dict(target_dir / "shared.json")
    assert isinstance(meta, dict) and isinstance(meta.get("worker"), int), f"final JSON payload corrupt: {meta!r}"


# ---------------------------------------------------------------------------
# T3 - L1->L2 reconcile must not create phantom tombstones or rewrite superseded
# ---------------------------------------------------------------------------
def test_r2_2_t3_reconcile_skips_ghost_and_already_superseded(tmp_path: Path) -> None:
    kv = VerifiedKVStore(
        db_path=str(tmp_path / "r22_t3.db"),
        audit_db_path=str(tmp_path / "r22_t3_audit.db"),
    )
    try:
        write_path = EpistemicWritePath(kv_store=kv)
        policy = HotBufferPolicy(maxlen=64)
        hook = HermesSessionHook(_EngineStub(kv=kv, write_path=write_path, hot_buffer=policy))

        kv._set_state_internal(
            key="fact:r22:already_sup",
            value="alpha_v1",
            confidence=0.9,
            metadata={"session_id": "r22_sess", "is_superseded": True, "epistemic_status": "superseded"},
            reason="seed_r22_already_sup",
        )
        seq_before = _audit_max_seq(kv, "fact:r22:already_sup")
        assert seq_before >= 0, "seed record has no audit entry"

        policy.mark_superseded("fact:r22:ghost_missing")
        policy.mark_superseded("fact:r22:already_sup")

        from atlas_memory.spec.bus import SleepCycleReceipt

        asyncio.run(
            hook._reconcile_l1_to_l2(
                "r22_sess",
                {"fact:r22:ghost_missing", "fact:r22:already_sup"},
                SleepCycleReceipt(),
            )
        )

        ghost = kv.get_state_sync("fact:r22:ghost_missing")
        assert ghost is None, (
            "reconcile materialised a phantom tombstone for a key absent from KV: "
            f"{ghost!r} (must skip missing records, never upsert value='')"
        )
        seq_after = _audit_max_seq(kv, "fact:r22:already_sup")
        assert seq_after == seq_before, (
            "reconcile rewrote an already-superseded KV record: "
            f"audit seq {seq_before} -> {seq_after} (must skip is_superseded records)"
        )
        record = kv.get_state_sync("fact:r22:already_sup")
        assert isinstance(record, dict) and record.get("value") == "alpha_v1", (
            f"already-superseded payload was mutated: {record!r}"
        )
    finally:
        kv.close_sync()


# ---------------------------------------------------------------------------
# T4a - seed_from_kv marks seeded entries (get_session_entries filter relies on it)
# ---------------------------------------------------------------------------
def test_r2_2_t4a_seed_from_kv_marks_seeded_entries(tmp_path: Path) -> None:
    kv = VerifiedKVStore(
        db_path=str(tmp_path / "r22_t4a.db"),
        audit_db_path=str(tmp_path / "r22_t4a_audit.db"),
    )
    try:
        keys = [f"fact:r22:seed{i}" for i in range(5)]
        for i, key in enumerate(keys):
            kv._set_state_internal(key=key, value=f"value_{i}", confidence=0.7, reason="seed_r22_t4a")

        policy = HotBufferPolicy(maxlen=16)
        seeded = policy.seed_from_kv(kv, max_age_seconds=3600.0, limit=16)
        assert seeded == len(keys), f"seed_from_kv seeded {seeded} of {len(keys)} records"

        entries = [e for e in policy if str(e.key) in keys]
        assert len(entries) == len(keys), f"seeded entries missing from the buffer: {len(entries)}"
        unflagged = [e.key for e in entries if e.metadata.get("seeded_from_kv") is not True]
        assert not unflagged, (
            "seed_from_kv did not stamp metadata['seeded_from_kv']=True on seeded entries "
            f"(get_session_entries filter depends on it): {unflagged}"
        )

        leaked = [e.key for e in policy.get_session_entries("r22_unrelated_session") if str(e.key) in keys]
        assert not leaked, (
            "KV-seeded default-session entries leak into an unrelated live session "
            f"(seeded_from_kv filter not applied): {leaked}"
        )
    finally:
        kv.close_sync()


# ---------------------------------------------------------------------------
# T4b - take_wave() atomically prune+read+clear the delta queue
# ---------------------------------------------------------------------------
def test_r2_2_t4b_take_wave_drains_atomically() -> None:
    with hot_buffer_mod._DELTA_QUEUE_LOCK:
        hot_buffer_mod._DELTA_QUEUE.clear()

    # TOCTOU contract: take_wave must not split the delta read from the consume
    # into two separate critical sections (that is the lost-update window).
    src = inspect.getsource(hot_buffer_mod.take_wave)
    assert "pending_delta_keys(" not in src or "consume_delta_queue(" not in src, (
        "take_wave() reads the wave with pending_delta_keys() and consumes it with "
        "consume_delta_queue() in two separate lock sections: keys marked between the "
        "two are cleared but never delivered (prune+read+clear must be ONE section)"
    )

    marked: list[str] = []
    delivered: list[str] = []
    mark_lock = threading.Lock()
    stop = threading.Event()

    def producer(idx: int) -> None:
        # total 600 keys stays below the module queue cap (1024) even when
        # consumers momentarily stall, so a loss can only come from the TOCTOU
        local = [f"delta:r22:{idx}:{i}" for i in range(200)]
        for key in local:
            hot_buffer_mod.mark_write_delta([key])
        with mark_lock:
            marked.extend(local)

    def consumer() -> None:
        while not stop.is_set():
            wave, _cap = hot_buffer_mod.take_wave(64)
            if wave:
                with mark_lock:
                    delivered.extend(wave)
            else:
                time.sleep(0.0005)

    producers = [threading.Thread(target=producer, args=(i,)) for i in range(3)]
    consumers = [threading.Thread(target=consumer) for _ in range(2)]
    for th in consumers:
        th.start()
    for th in producers:
        th.start()
    for th in producers:
        th.join(timeout=60.0)
    stop.set()
    for th in consumers:
        th.join(timeout=30.0)

    # drain whatever is left after the race window closes
    wave, _cap = hot_buffer_mod.take_wave(4096)
    delivered.extend(wave)

    missing = sorted(set(marked) - set(delivered))
    duplicated = sorted({k for k in delivered if delivered.count(k) > 1})
    assert not missing, f"take_wave() lost {len(missing)} delta keys (e.g. {missing[:4]})"
    assert not duplicated, f"take_wave() redelivered {len(duplicated)} delta keys (e.g. {duplicated[:4]})"


# ---------------------------------------------------------------------------
# T4c - extract_effective_session honours metadata['source_session_id']
# ---------------------------------------------------------------------------
def test_r2_2_t4c_extract_effective_session_uses_source_session_id() -> None:
    assert extract_effective_session("fact:r22:alpha", {"source_session_id": "sess_src"}) == "sess_src", (
        "persistent-prefix key without session_id must fall back to metadata['source_session_id']"
    )
    assert extract_effective_session("note:r22:beta", {"source_session_id": "sess_src2"}) == "sess_src2", (
        "plain key must fall back to metadata['source_session_id']"
    )
    assert (
        extract_effective_session("fact:r22:alpha", {"session_id": "sess_primary", "source_session_id": "sess_alt"})
        == "sess_primary"
    ), "metadata['session_id'] must take precedence over metadata['source_session_id']"
