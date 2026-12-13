"""R2-3: lakehouse NOTEARS/metadata columns, thread-safe ONNX IOBinding, default-session
vector isolation and KV/FTS5 hygiene — zero-mock contract on real stores + tmp_path."""

from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from atlas_memory.spec.contracts import read_path_guard
from atlas_memory.spec.errors import InvariantViolation
from atlas_memory.spec.models import MemoryRecord
from atlas_memory.substrate import lakehouse as lakehouse_mod
from atlas_memory.substrate.kv_wal import VerifiedKVStore
from atlas_memory.substrate.lakehouse import CognitiveLakehouse
from atlas_memory.substrate.state_repo import (
    SqliteStateRepository,
    _backfill_epistemic_envelopes,
    init_state_variables_schema,
)
from atlas_memory.substrate.vector_index import OnnxDenseEncoder, USearchVectorStore

DIM64 = 64


def _vec(seed: float) -> list[float]:
    rng = np.random.default_rng(int(seed * 1000) + 7)
    v = rng.normal(size=DIM64).astype(np.float32)
    return (v / np.linalg.norm(v)).tolist()


def _trajectory_table() -> pa.Table:
    meta = [
        json.dumps({"entity": "ServiceAlpha", "actual_cost": 2.5, "prediction_error": 0.9}),
        json.dumps({"entity": "DatabaseBeta", "actual_cost": 1.5, "prediction_error": 0.7}),
        json.dumps({"entity": "ServiceAlpha", "actual_cost": 0.5, "prediction_error": 0.3}),
        json.dumps({"entity": "DatabaseBeta", "actual_cost": 3.0, "prediction_error": 1.1}),
    ]
    latent = [
        [0.1, 0.2, 0.3, 0.4],
        [0.5, 0.6, 0.7, 0.8],
        [0.2, 0.1, 0.4, 0.9],
        [0.9, 0.8, 0.7, 0.6],
    ]
    return pa.table(
        {
            "session_id": pa.array(["sess_r23"] * 4, type=pa.string()),
            "timestamp": pa.array([100.0, 101.0, 102.0, 103.0], type=pa.float64()),
            "step_id": pa.array([1, 2, 3, 4], type=pa.int64()),
            "action_name": pa.array(["inspect", "repair", "inspect", "repair"], type=pa.string()),
            "reward": pa.array([-1.0, -0.5, -0.2, -0.9], type=pa.float64()),
            "latent_vector": pa.array(latent, type=pa.list_(pa.float32())),
            "metadata": pa.array(meta, type=pa.string()),
        }
    )


class _RingStub:
    """Hand-built stand-in for the live Arrow telemetry ring (one unsaved RAM row)."""

    def __init__(self, table: pa.Table) -> None:
        self._table = table

    def to_arrow(self, table_name: str, last_n: int | None = None) -> pa.Table:
        return self._table if last_n is None else self._table.slice(0, int(last_n))


def test_r2_3_t1_lakehouse_latent_metadata_and_telemetry_merge(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    traj_path = tmp_path / "trajectories.parquet"
    pq.write_table(_trajectory_table(), traj_path)
    lh = CognitiveLakehouse(base_dir=tmp_path, trajectories_path=traj_path)

    x_mat, names = lh.build_notears_trajectory_matrix(max_rows=64)
    assert x_mat.shape[0] > 0, "NOTEARS matrix empty: latent_vector column not accepted"
    assert x_mat.shape[1] >= 2, f"NOTEARS matrix too narrow: {x_mat.shape}"
    assert len(names) == x_mat.shape[1], f"names/matrix mismatch: {len(names)} vs {x_mat.shape[1]}"

    episodes = lh.select_high_surprise_episodes(top_k=8)
    assert episodes, "no high-surprise episodes selected from metadata JSON"
    assert any(e["entity"] for e in episodes), f"entity not extracted from metadata: {episodes}"
    assert any(e["actual_cost"] > 0.0 for e in episodes), "actual_cost not extracted from metadata"
    assert any(e["prediction_error"] > 0.0 for e in episodes), "prediction_error not extracted"
    assert any(e["pain_score"] > 0.0 for e in episodes), "pain_score never positive"

    # telemetry merge: disk Parquet + disk WAL + 1 RAM ring row, dedup by (pid, seq_id)
    tel_dir = tmp_path / "telemetry"
    pq_dir = tel_dir / "parquet" / "ops_recall"
    pq_dir.mkdir(parents=True)
    disk = pa.table(
        {
            "pid": pa.array([11, 11, 11], type=pa.int64()),
            "seq_id": pa.array([1, 2, 3], type=pa.int64()),
            "payload": pa.array(["a", "b", "c"], type=pa.string()),
        }
    )
    pq.write_table(disk, pq_dir / "part-0.parquet")
    wal_dir = tel_dir / "wal"
    wal_dir.mkdir(parents=True)
    wal_rows = pa.table(
        {
            "pid": pa.array([11, 11], type=pa.int64()),
            "seq_id": pa.array([3, 4], type=pa.int64()),
            "payload": pa.array(["c-dup", "d"], type=pa.string()),
        }
    )
    with pa.ipc.new_stream(str(wal_dir / "ops_recall_0001.arrows"), wal_rows.schema) as writer:
        writer.write_table(wal_rows)
    ram = pa.table(
        {
            "pid": pa.array([11], type=pa.int64()),
            "seq_id": pa.array([5], type=pa.int64()),
            "payload": pa.array(["e"], type=pa.string()),
        }
    )
    monkeypatch.setattr(lakehouse_mod, "resolve_atlas_data_root", lambda: tmp_path)
    monkeypatch.setattr(lakehouse_mod, "get_arrow_ring", lambda: _RingStub(ram))
    merged = CognitiveLakehouse(base_dir=tmp_path)._load_arrow_telemetry_pl("ops_recall")
    assert merged.height == 5, f"disk history truncated/not merged: height={merged.height}"
    assert sorted(int(s) for s in merged["seq_id"].to_list()) == [1, 2, 3, 4, 5]


@pytest.mark.requires_encoder
def test_r2_3_t2_vector_index_threaded_iobinding_and_session_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ATLAS_STRICT_WRITE_TRAP", "1")
    enc = OnnxDenseEncoder(dimension=512, corpus_centering=False, lazy_init=True)
    texts = ["ServiceAlpha wymaga DatabaseBeta", "cache wyborczy indeks wektorowy", "graf relacji epistemologia"]
    baseline = [tuple(enc.encode(t)) for t in texts]
    results: list[list[tuple[float, ...]]] = []
    errors: list[BaseException] = []
    lock = threading.Lock()

    def worker() -> None:
        try:
            local = [tuple(enc.encode(t)) for t in texts]
            q = tuple(enc.encode_query(texts[0]))
            with lock:
                results.append(local + [q])
        except BaseException as exc:  # noqa: BLE001 — recorded and asserted below
            with lock:
                errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for th in threads:
        th.start()
    for th in threads:
        th.join(timeout=60.0)
    assert not errors, f"concurrent encode raised: {errors[:2]}"
    assert len(results) == 8
    for run in results:
        for idx, base in enumerate(baseline):
            assert run[idx] == base, f"thread-local IOBinding drift on text {idx}"

    store = USearchVectorStore(location=str(tmp_path / "vec.db"), dimension=DIM64, owner="r23")
    priv_vec = _vec(1.0)
    glob_vec = _vec(2.0)
    store._insert_internal(
        MemoryRecord(
            subject="PrivateAlpha", predicate="requires", object="PrivateBeta",
            source_session_id="sess_private", vector=priv_vec,
        ),
        upsert_key="fact:r23:private",
    )
    store._insert_internal(
        MemoryRecord(subject="GlobalAlpha", predicate="requires", object="GlobalBeta", vector=glob_vec),
        upsert_key="fact:r23:global",
    )
    priv_pid = store._key_to_id["fact:r23:private"]
    assert store._payloads[priv_pid]["session_id"] == "sess_private", (
        f"source_session_id not honoured in payload: {store._payloads[priv_pid]['session_id']!r}"
    )

    def _keys(hits: list[Any]) -> set[str]:
        return {str(h.upsert_key or h.kv_key) for h in hits}

    for neutral in (None, "default", "hermes_default"):
        hits = asyncio.run(store.search(query="x", query_vector=priv_vec, top_k=5, session_id=neutral))
        assert "fact:r23:private" not in _keys(hits), f"private record leaked into session {neutral!r}"
    own = asyncio.run(store.search(query="x", query_vector=priv_vec, top_k=5, session_id="sess_private"))
    assert "fact:r23:private" in _keys(own), "owning session cannot see its private record"
    glob_hits = asyncio.run(store.search(query="x", query_vector=glob_vec, top_k=5, session_id="default"))
    assert "fact:r23:global" in _keys(glob_hits), "global record hidden from default session"

    with pytest.raises(InvariantViolation) as exc_info:
        store.insert_sync(MemoryRecord(subject="DirectAlpha", predicate="writes", object="Beta"))
    hint = str(getattr(exc_info.value, "hint", "") or exc_info.value)
    assert "vector_index.py" not in hint, f"trap attributes internal frame instead of caller: {hint}"

    probe_done = threading.Event()
    holder_ready = threading.Event()

    def _hold_lock() -> None:
        with store._sync_lock:
            holder_ready.set()
            time.sleep(0.6)

    holder = threading.Thread(target=_hold_lock, daemon=True)
    holder.start()
    assert holder_ready.wait(2.0), "could not acquire store lock for the probe"

    def _probe() -> None:
        store.get_vectors_by_keys_sync(["fact:r23:global"])
        probe_done.set()

    prober = threading.Thread(target=_probe, daemon=True)
    prober.start()
    blocked = not probe_done.wait(0.2)
    holder.join(timeout=5.0)
    prober.join(timeout=5.0)
    assert blocked, "get_vectors_by_keys_sync() ignored _sync_lock"
    assert probe_done.wait(2.0), "get_vectors_by_keys_sync() never completed after lock release"


def test_r2_3_t3_kv_suspend_unseal_purge_savepoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ATLAS_STRICT_WRITE_TRAP", "1")
    kv = VerifiedKVStore(db_path=str(tmp_path / "atlas.db"), audit_db_path=str(tmp_path / "audit.db"))
    try:
        key = "probe:r23:tmp"
        kv._set_state_internal(key=key, value={"answer": 42}, confidence=0.8, reason="seed_r23")

        entry = asyncio.run(kv.suspend(key, reason="epoche_r23"))
        assert isinstance(entry, str) and entry, "suspend() self-blocked or returned no audit entry"
        row = kv._ensure_conn().execute("SELECT epistemic_status FROM state_variables WHERE key = ?", (key,)).fetchone()
        assert row is not None and str(row[0]).lower() == "suspended"

        with read_path_guard():
            with pytest.raises(ValueError):
                asyncio.run(kv.suspend(key))
        unsealed = asyncio.run(kv.unseal(key, reason="unseal_r23"))
        assert isinstance(unsealed, str) and unsealed, "unseal() alias returned no audit entry"
        unsealed_again = asyncio.run(kv.unseal(key, reason="unseal_r23_again"))
        assert isinstance(unsealed_again, str) and unsealed_again, "second unseal of same key not idempotent"
        with pytest.raises(InvariantViolation):
            kv.unseal_sync(key, reason="unseal_external")

        store = USearchVectorStore(location=str(tmp_path / "vec.db"), dimension=DIM64, owner="r23-kv")
        store._insert_internal(
            MemoryRecord(subject="ProbeAlpha", predicate="is", object="Temporary", vector=_vec(3.0)),
            upsert_key=key,
        )
        assert store.contains_key_sync(key)
        old_key = "probe:r23:old"
        kv._set_state_internal(key=old_key, value="stale", confidence=0.5, reason="seed_old")
        store._insert_internal(
            MemoryRecord(subject="ProbeOld", predicate="is", object="Stale", vector=_vec(4.0)),
            upsert_key=old_key,
        )
        time.sleep(0.01)
        purged = kv.purge_ephemeral_namespaces_sync(max_age_s=0.0, vector_store=store)
        assert purged >= 1
        assert store.contains_key_sync(old_key) is False, "purge_ephemeral left the vector point behind"

        with pytest.raises(ValueError):
            kv.savepoint("bad; DROP TABLE state_variables")
        assert kv._active_savepoints == 0, "savepoint lock leaked after validation failure"
    finally:
        kv.close_sync()


def test_r2_3_t4_state_repo_backfill_fts_malformed_and_tamper(tmp_path: Path) -> None:
    db_path = tmp_path / "kv.db"
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        init_state_variables_schema(conn)
        envelope = json.dumps(
            {
                "jepa_energy": 0.0,
                "jepa_divergence": 0.42,
                "ttt_step": 3,
                "telemetry_provenance": "measured",
            },
            sort_keys=True,
        )
        now = time.time()
        for idx in range(10):
            k = f"fact:r23:seed{idx}"
            val = json.dumps(
                {"v": idx, "text": f"ServiceAlpha DatabaseBeta cache wyborczy indeks wektorowy seed{idx}"}
            )
            conn.execute(
                "INSERT OR REPLACE INTO state_variables "
                "(key, value, confidence, timestamp, metadata, value_hash, falsifier, reach, "
                " derivation_envelope, epistemic_status) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    k, val, 1.0, now, json.dumps({"session_id": "sess_r23"}),
                    hashlib.sha256(val.encode("utf-8")).hexdigest(),
                    "contradictory_observation()", "session:sess_r23", envelope, "active",
                ),
            )
        conn.commit()

        updates: list[str] = []
        conn.set_trace_callback(lambda stmt: updates.append(stmt) if stmt.strip().upper().startswith("UPDATE") else None)
        try:
            cur = conn.cursor()
            _backfill_epistemic_envelopes(cur)
            cur.close()
            conn.commit()
        finally:
            conn.set_trace_callback(None)
        assert updates == [], f"_backfill re-wrote complete rows: {len(updates)} UPDATE(s)"

        repo = SqliteStateRepository()
        cands = repo.get_arbitration_candidates(
            conn, key="unrelated:key_r23", value="ServiceAlpha DatabaseBeta cache wyborczy indeks wektorowy"
        )
        fts_rows = [c for k, c in cands.items() if k.startswith("fact:r23:seed")]
        assert fts_rows, f"FTS5 branch returned no candidates: {list(cands)}"
        required = ("falsifier", "reach", "derivation_envelope", "epistemic_status")
        for cand in fts_rows:
            missing = [c for c in required if c not in cand]
            assert not missing, f"FTS5 candidate lost columns: {missing}"
            for col in required:
                col_val = cand.get(col)
                assert col_val is not None and str(col_val).strip(), (
                    f"FTS5 candidate {cand.get('key')!r} has empty {col}: {col_val!r}"
                )

        assert repo.get_state(conn, "malformed::key with spaces") is None
        assert repo.delete_state(conn, "malformed::key with spaces") is False

        big_original = "A" * 12000
        big_tampered = "B" * 12000
        tamper_key = "fact:r23:tamper"
        conn.execute(
            "INSERT OR REPLACE INTO state_variables "
            "(key, value, confidence, timestamp, metadata, value_hash, falsifier, reach, "
            " derivation_envelope, epistemic_status) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                tamper_key, big_original, 1.0, now, "{}",
                hashlib.sha256(big_original.encode("utf-8")).hexdigest(),
                "f()", "global_domain", envelope, "active",
            ),
        )
        conn.execute("UPDATE state_variables SET value = ? WHERE key = ?", (big_tampered, tamper_key))
        conn.commit()
        tampered = repo.get_state(conn, tamper_key)
        assert tampered is not None and tampered.get("tampered") is True, (
            "tamper not detected for >8 KB value"
        )
    finally:
        conn.close()
