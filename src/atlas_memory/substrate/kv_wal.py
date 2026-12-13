"""Ring 2 (substrate): VerifiedKVStore ACID/WAL & SHA-256 Hash-Chained Audit Ledger."""
from __future__ import annotations

import asyncio
import builtins
import contextlib
import hashlib
import inspect
import os
import sqlite3
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pyarrow as pa

from atlas_memory.spec import text as native_json
from atlas_memory.spec.bus import EpistemicStatus, record_epistemic_status, stamp_epistemic_status
from atlas_memory.spec.constants import CONTROL_PLANE_PREFIXES
from atlas_memory.spec.contracts import SourceTrustRecord, is_read_path_active
from atlas_memory.spec.errors import InvariantViolation
from atlas_memory.spec.models import MemoryRecord, clamp_conf, contradiction_falsifier
from atlas_memory.spec.protocols import emit_log_event as log_event
from atlas_memory.spec.text import compute_audit_entry_hash, compute_value_hash, has_recursive_prefix, validate_sql_identifier
from atlas_memory.substrate.audit_wal import (
    REDACTION_LEGACY_REASON,
    Sha256AuditLedgerRepository,
)
from atlas_memory.substrate.state_repo import (
    L0StepCounterRepository,
    SleepCheckpointRepository,
    SqliteConnectionManager,
    SqliteStateRepository,
    TransactionIntentRepository,
    export_kv_snapshot_arrow,
)

# V330-A F-01: zamknięty zbiór prefiksów kluczy obsługiwanych przez bramę wewnętrzną
# (audytowane bookkeeping-i poza EpistemicWritePath). ZMIANA wymaga świadomej decyzji.
INNER_GATE_ALLOWED_KEY_PREFIXES: frozenset = frozenset(
    {
        "atlas:ingest_watermark:",
        "atlas:consolidator:",
        "atlas:hermes_fallback:",
    }
)
INNER_GATE_SOURCE_TYPE = "inner_gate"


def write_trap_enforced() -> bool:
    """V330-A F-01: effective status of the single-choke write trap.

    Default ON since V330-A: absence of the env means enforced. The explicit
    ``ATLAS_STRICT_WRITE_TRAP=0`` remains the official legacy opt-out.
    """
    return os.environ.get("ATLAS_STRICT_WRITE_TRAP", "1") == "1"


def _log_kv_integrity_error(op: str, key: str, ie: sqlite3.IntegrityError) -> None:
    log_event(
        "l2_semantic.kv_store",
        "ERROR",
        "SQLite IntegrityError in %s(%s) sqlite_errorcode=%s: %s",
        op,
        key,
        getattr(ie, "sqlite_errorcode", None),
        ie,
    )


class VerifiedKVStore:
    """Kryptograficznie weryfikowany magazyn klucz-wartość (SHA-256 hash-chain ledger)."""

    def __init__(self, db_path: str = ":memory:", audit_db_path: str | None = None):
        if os.environ.get("ATLAS_REQUIRE_DISK") == "1" and (not db_path or db_path == ":memory:"):
            raise InvariantViolation(
                module="l2_semantic.kv_store",
                name="disk_requirement_guard",
                observed=0,
                expected=1,
                hint="VerifiedKVStore requires physical disk path when ATLAS_REQUIRE_DISK=1",
            )
        self.db_path = db_path
        self._audit_db_path_override = audit_db_path
        self.audit_db_path: str | None = None
        self._lock = asyncio.Lock()
        self._sync_lock = threading.RLock()
        self._saga_tx_lock = threading.RLock()
        self._conn: sqlite3.Connection | None = None
        self._prev_hash: str = "0" * 64
        self._audit_cols: set[str] = set()
        self._active_savepoints: int = 0
        self._savepoint_prev_hashes: dict[str, str] = {}
        self._local_reader: threading.local | None = None
        self._reader_conns: list[sqlite3.Connection] = []

        self._connection_mgr = SqliteConnectionManager()
        self._state_repo = SqliteStateRepository()
        self._audit_repo = Sha256AuditLedgerRepository()
        self._tx_repo = TransactionIntentRepository()
        self._checkpoint_repo = SleepCheckpointRepository()
        self._l0_repo = L0StepCounterRepository()

        self._init_db()

    def _tx_scope(self, conn: sqlite3.Connection) -> contextlib.AbstractContextManager[Any]:
        """Use SQLite connection auto-commit context only when no SAVEPOINT is active."""
        return contextlib.nullcontext() if self._active_savepoints > 0 else conn

    def _ensure_conn(self) -> sqlite3.Connection:
        """Returns active SQLite connection or raises RuntimeError when closed."""
        if self._conn is None:
            raise RuntimeError("VerifiedKVStore database connection is closed.")
        return self._conn

    def _get_read_conn(self) -> sqlite3.Connection:
        """Returns a thread-local reader SQLite connection when db_path is on disk."""
        primary = self._ensure_conn()
        if self.db_path == ":memory:":
            return primary
        local = self._local_reader
        if local is None:
            local = threading.local()
            self._local_reader = local
        conn = getattr(local, "conn", None)
        if conn is None:
            conn, _, _ = self._connection_mgr.connect(self.db_path, self._audit_db_path_override)
            local.conn = conn
            with self._sync_lock:
                self._reader_conns.append(conn)
        return conn

    # API:reserved: public live connection invariant guard on VerifiedKVStore
    def ensure_connection(self) -> sqlite3.Connection:
        """Public invariant guard returning the live sqlite3 connection."""
        if self._conn is None:
            raise InvariantViolation(
                module="l2_semantic.kv_store",
                name="kv_connection_open",
                observed=0,
                expected=1,
                hint=(
                    "VerifiedKVStore connection is closed; do not write to a dead "
                    "handle. Reopen the store (delete_state or new VerifiedKVStore) "
                    "instead of bypassing the public API."
                ),
            )
        return self._conn

    _compute_entry_hash = staticmethod(compute_audit_entry_hash)

    @staticmethod
    def _row_to_state_dict(row: sqlite3.Row) -> dict[str, Any]:
        """Converts `state_variables` row to unified state dict with quarantine & tampering verification."""
        return SqliteStateRepository.row_to_state_dict(row)

    def _init_db(self) -> None:
        self._conn, self.audit_db_path, target_audit = self._connection_mgr.connect(
            db_path=self.db_path,
            audit_db_path_override=self._audit_db_path_override,
        )
        with self._conn:
            self._state_repo.init_schema(self._conn)
            self._audit_cols, self._prev_hash = self._audit_repo.init_schema(
                conn=self._conn,
                db_path=self.db_path,
                audit_db_path=self.audit_db_path,
                target_audit=target_audit,
            )
            self._tx_repo.init_schema(self._conn)
            self._checkpoint_repo.init_schema(self._conn)
            self._l0_repo.init_schema(self._conn)


    def _set_state_internal(
        self,
        key: str,
        value: Any,
        confidence: float = 1.0,
        metadata: dict[str, Any] | None = None,
        reason: str = "update",
        ttl: int | None = None,
    ) -> str:
        """Internal uncapped write routine executed by EpistemicWritePath.

        Returns the verified SHA-256 audit-chain entry_hash.
        """
        confidence = clamp_conf(confidence)
        now = time.time()
        meta = dict(metadata or {})
        if ttl is not None:
            meta["ttl"] = int(ttl)
            meta["is_temporary"] = True
            meta["expires_at"] = now + float(ttl)

        sub_s = str(meta.get("subject") or key)
        pred_s = str(meta.get("predicate") or (key.split(":", 1)[1] if ":" in key else "state_value"))
        if not meta.get("falsifier"):
            meta["falsifier"] = contradiction_falsifier(sub_s, pred_s, confidence)
        if not meta.get("reach"):
            sess_s = str(meta.get("session_id") or "").strip()
            is_neutral_sess = sess_s.lower() in ("", "default", "hermes_default", "global", "hermes_persistent")
            if str(key).startswith(("hermes:user_md:", "hermes:memory_md:", "hermes:runtime:")):
                meta["reach"] = "agent_internal"
            else:
                is_global_k = str(key).startswith(("rule:", "concept:", "hermes:", "axiom:", "sop:", "domain:")) or bool(
                    meta.get("durable")
                )
                meta["reach"] = f"session:{sess_s}" if (sess_s and not is_neutral_sess and not is_global_k) else "global_domain"
        if not meta.get("derivation_envelope"):
            meta["derivation_envelope"] = {
                "ttt_step": 0, "ttt_step_energy": 0.0, "ttt_lifetime_energy": 0.0,
                "jepa_energy": 0.0, "jepa_divergence": 0.0,
                "source": str(meta.get("source_type") or "user_explicit"), "ts": now,
                "telemetry_provenance": "uninitialized",
            }

        val_json = native_json.dumps_str(value, default=str, ensure_ascii=False)
        meta_json = native_json.dumps_str(meta, default=str, ensure_ascii=False)
        val_hash = compute_value_hash(val_json)

        falsifier = str(meta["falsifier"])
        reach = str(meta["reach"])
        deriv_env = meta["derivation_envelope"]
        deriv_env_json = (
            deriv_env if isinstance(deriv_env, str) else native_json.dumps_str(deriv_env, default=str, ensure_ascii=False)
        )
        epistemic_status = record_epistemic_status({"metadata": meta}).value

        with self._saga_tx_lock, self._sync_lock:
            conn = self._ensure_conn()
            try:
                if self._active_savepoints > 0:
                    self._state_repo.set_state(
                        conn,
                        key,
                        val_json,
                        confidence,
                        now,
                        meta_json,
                        val_hash,
                        falsifier=falsifier,
                        reach=reach,
                        derivation_envelope=deriv_env_json,
                        epistemic_status=epistemic_status,
                    )
                    next_seq, prev_h = self._audit_repo.get_last_entry(conn)
                    entry_hash = self._audit_repo.compute_entry_hash(next_seq, now, key, val_hash, prev_h)
                    self._audit_repo.insert_audit_entry(
                        conn=conn,
                        audit_cols=self._audit_cols,
                        seq=next_seq,
                        timestamp=now,
                        key=key,
                        val_hash=val_hash,
                        prev_h=prev_h,
                        entry_hash=entry_hash,
                        val_json=val_json,
                        confidence=confidence,
                        reason=reason,
                    )
                else:
                    with conn:
                        self._state_repo.set_state(
                            conn,
                            key,
                            val_json,
                            confidence,
                            now,
                            meta_json,
                            val_hash,
                            falsifier=falsifier,
                            reach=reach,
                            derivation_envelope=deriv_env_json,
                            epistemic_status=epistemic_status,
                        )
                        next_seq, prev_h = self._audit_repo.get_last_entry(conn)
                        entry_hash = self._audit_repo.compute_entry_hash(next_seq, now, key, val_hash, prev_h)
                        self._audit_repo.insert_audit_entry(
                            conn=conn,
                            audit_cols=self._audit_cols,
                            seq=next_seq,
                            timestamp=now,
                            key=key,
                            val_hash=val_hash,
                            prev_h=prev_h,
                            entry_hash=entry_hash,
                            val_json=val_json,
                            confidence=confidence,
                            reason=reason,
                        )
                if self._active_savepoints == 0 and conn.in_transaction:
                    conn.commit()
            except sqlite3.IntegrityError as ie:
                _log_kv_integrity_error("_set_state_internal", key, ie)
                raise
            self._prev_hash = entry_hash
        return entry_hash

    @staticmethod
    def _enforce_direct_write_trap(
        allowed_files: tuple[str, ...] = (
            "write_path.py",
            "write_tx.py",
            "sleep_pipeline.py",
            "kv_wal.py",
        ),
    ) -> None:
        """Fail-fast guard blocking direct KV mutations bypassing EpistemicWritePath.

        V330-A F-01: trap is DEFAULT-ON (absence of the env means enforced); the explicit
        ``ATLAS_STRICT_WRITE_TRAP=0`` remains the official legacy opt-out.
        """
        if not write_trap_enforced():
            return
        cur_frame = inspect.currentframe()
        helper_frame = cur_frame.f_back if cur_frame else None
        caller_frame = helper_frame.f_back if helper_frame else None
        caller_name = caller_frame.f_code.co_name if caller_frame else ""
        caller_file = caller_frame.f_code.co_filename if caller_frame else ""
        if not any(af in caller_file for af in allowed_files):
            raise InvariantViolation(
                module="l2_semantic.kv_store",
                name="direct_write_trap",
                observed=0,
                expected=1,
                hint=f"Direct write bypassed EpistemicWritePath: caller={caller_name} in {caller_file}",
            )

    def set_epistemic_status_sync(self, key: str, status: str) -> bool:
        """V243 (F-101): Aktualizuje epistemic_status dla zadanego klucza w KV."""
        self._enforce_direct_write_trap()
        with self._saga_tx_lock, self._sync_lock:
            conn = self._ensure_conn()
            try:
                res = self._state_repo.update_epistemic_status(conn, key, status)
                if self._active_savepoints == 0 and conn.in_transaction:
                    conn.commit()
                return res
            except sqlite3.IntegrityError as ie:
                _log_kv_integrity_error("set_epistemic_status_sync", key, ie)
                raise

    def set_sync(  # Boundary I/O: SQLite KV state row writer
        self,
        key: str,
        value: Any,
        confidence: float = 1.0,
        metadata: dict[str, Any] | None = None,
        reason: str = "update",
        ttl: int | None = None,
    ) -> str:
        """Synchronous version of set_state returning the verified audit-chain entry_hash."""
        if is_read_path_active():
            raise ValueError(f"Read path is forbidden from mutating state_variables (key={key!r})")
        self._enforce_direct_write_trap()
        return self._set_state_internal(
            key=key,
            value=value,
            confidence=confidence,
            metadata=metadata,
            reason=reason,
            ttl=ttl,
        )

    set_state_sync = set_sync

    def _inner_gate_validate(self, key: str, source_module: Any, *, op: str) -> None:
        """V330-A F-01: closed-set contract for the internal audited gate.

        Raises ``InvariantViolation`` unless (i) ``source_module`` is a non-empty
        attribution string and (ii) ``key`` starts with one of the exact prefixes in
        ``INNER_GATE_ALLOWED_KEY_PREFIXES`` (prefix membership, never substring match).
        """
        src = str(source_module or "").strip()
        if not src:
            raise InvariantViolation(
                module="l2_semantic.kv_store",
                name="inner_gate_source_missing",
                observed=0,
                expected=1,
                hint=f"inner_gate_{op}_sync requires non-empty source_module for audit attribution",
            )
        k = str(key)
        if not any(k.startswith(prefix) for prefix in INNER_GATE_ALLOWED_KEY_PREFIXES):
            raise InvariantViolation(
                module="l2_semantic.kv_store",
                name="inner_gate_key_not_allowed",
                observed=0,
                expected=1,
                hint=(
                    f"inner_gate_{op}_sync rejects key {k!r} (source_module={src!r}): "
                    f"closed prefix set {sorted(INNER_GATE_ALLOWED_KEY_PREFIXES)}"
                ),
            )

    def inner_gate_write_sync(
        self,
        key: str,
        value: Any,
        *,
        source_module: str,
        confidence: float | None = None,
        reason: str | None = None,
    ) -> bool:
        """V330-A F-01: the ONLY sanctioned internal write path outside EpistemicWritePath.

        Reserved for audited bookkeeping on the closed prefix set; the write itself
        goes through the same SHA-256 audit hash-chain (``_set_state_internal``) with
        ``source_type=inner_gate`` and ``gate_source=<source_module>`` metadata.
        Returns True on success.
        """
        self._inner_gate_validate(key, source_module, op="write")
        self._set_state_internal(
            key=str(key),
            value=value,
            confidence=1.0 if confidence is None else float(confidence),
            metadata={
                "source_type": INNER_GATE_SOURCE_TYPE,
                "gate_source": str(source_module),
                "reach": "agent_internal",
            },
            reason=str(reason or f"inner_gate:{source_module}"),
        )
        return True

    def inner_gate_delete_sync(self, key: str, *, source_module: str) -> bool:
        """V330-A F-01: gated delete for closed-prefix bookkeeping keys (audit-chained)."""
        self._inner_gate_validate(key, source_module, op="delete")
        return bool(self.delete_sync(str(key), reason=f"inner_gate_delete:{source_module}"))

    def set_internal_metadata_sync(  # Boundary I/O: SQLite control-plane metadata writer
        self,
        key: str,
        value: Any,
        confidence: float = 1.0,
        metadata: dict[str, Any] | None = None,
        reason: str = "internal_meta",
    ) -> str:
        """Persists internal control-plane metadata/watermarks (`CONTROL_PLANE_PREFIXES`) without domain-fact bypass."""
        if is_read_path_active():
            raise ValueError(f"Read path is forbidden from mutating state_variables (key={key!r})")
        self._enforce_direct_write_trap()
        k_str = str(key or "").strip()
        if not k_str.startswith(CONTROL_PLANE_PREFIXES):
            raise ValueError(f"set_internal_metadata_sync only allows control-plane prefixes {CONTROL_PLANE_PREFIXES}, got {key!r}")
        if has_recursive_prefix(k_str):
            raise ValueError(f"set_internal_metadata_sync rejects recursive prefix key {key!r}")
        return self._set_state_internal(
            key=k_str,
            value=value,
            confidence=confidence,
            metadata=metadata,
            reason=reason,
        )

    async def set_state(  # Boundary I/O: SQLite KV state row writer
        self,
        key: str,
        value: Any,
        confidence: float = 1.0,
        metadata: dict[str, Any] | None = None,
        reason: str = "update",
        ttl: int | None = None,
    ) -> None:
        """Persists state variable with SHA-256 audit log entry."""
        async with self._lock:
            self.set_sync(
                key=key,
                value=value,
                confidence=confidence,
                metadata=metadata,
                reason=reason,
                ttl=ttl,
            )

    def get_sync(self, key: str) -> dict[str, Any] | None:  # Boundary I/O: SQLite KV row reader
        """Synchronous version of get_state with case-insensitive fallback."""
        if self.db_path != ":memory:" and self._active_savepoints == 0:
            try:
                conn = self._get_read_conn()
                return self._state_repo.get_state(conn, key)
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                log_event("l2_semantic.kv_store", "WARNING", "Thread-local get_sync failed: %s", exc)
        with self._sync_lock:
            conn = self._ensure_conn()
            return self._state_repo.get_state(conn, key)

    get_state_sync = get_sync

    async def get_state(self, key: str) -> dict[str, Any] | None:  # Boundary I/O: SQLite KV row reader
        """Asynchronous state retrieval offloaded via `asyncio.to_thread`."""
        return await asyncio.to_thread(self.get_sync, key)

    def get_states_sync(self, keys: list[str]) -> dict[str, Any]:  # Boundary I/O: SQLite KV batch row reader
        """Synchronous batch retrieval of multiple state variables."""
        if not keys:
            return {}
        if self.db_path != ":memory:" and self._active_savepoints == 0:
            try:
                conn = self._get_read_conn()
                return self._state_repo.get_states(conn, keys)
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                log_event("l2_semantic.kv_store", "WARNING", "Thread-local get_states failed: %s", exc)
        with self._sync_lock:
            conn = self._ensure_conn()
            return self._state_repo.get_states(conn, keys)

    async def get_states(self, keys: list[str]) -> dict[str, Any]:  # Boundary I/O: SQLite KV batch row reader
        """Asynchronous batch retrieval of multiple state variables."""
        if not keys:
            return {}
        return await asyncio.to_thread(self.get_states_sync, keys)

    def find_premise_dependents_sync(self, premise_key: str, limit: int = 256) -> dict[str, Any]:  # Boundary I/O: SQLite JTMS query
        """JTMS read-only: ACTIVE records whose metadata/envelope reference ``premise_key``."""
        if self.db_path != ":memory:" and self._active_savepoints == 0:
            try:
                conn = self._get_read_conn()
                return self._state_repo.find_premise_dependents(conn, premise_key, limit=limit)
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                log_event("l2_semantic.kv_store", "WARNING", "Thread-local find_premise_dependents failed: %s", exc)
        with self._sync_lock:
            conn = self._ensure_conn()
            return self._state_repo.find_premise_dependents(conn, premise_key, limit=limit)

    def filter_existing_keys_sync(self, keys: Sequence[str]) -> builtins.set[str]:
        """Returns subset of keys that physically exist in KV (single SQL query)."""
        if not keys:
            return set()
        if self.db_path != ":memory:" and self._active_savepoints == 0:
            try:
                conn = self._get_read_conn()
                return self._state_repo.filter_existing_keys(conn, keys)
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                log_event("l2_semantic.kv_store", "WARNING", "Thread-local filter_existing_keys failed: %s", exc)
        with self._sync_lock:
            conn = self._ensure_conn()
            return self._state_repo.filter_existing_keys(conn, keys)

    async def filter_existing_keys(self, keys: Sequence[str]) -> builtins.set[str]:
        """Asynchronous batch existence check for keys in KV."""
        if not keys:
            return set()
        return await asyncio.to_thread(self.filter_existing_keys_sync, keys)

    def count_sync(self) -> int:
        """Returns total record count in `state_variables` (O(1) in SQLite)."""
        with self._sync_lock:
            conn = self._ensure_conn()
            return self._state_repo.count(conn)

    def list_active_keys_sync(self) -> list[str]:
        """Returns active non-watermark keys via Ring 2 read path (no Ring 4 sqlite3 access)."""
        with self._sync_lock:
            conn = self._ensure_conn()
            return self._state_repo.list_active_keys(conn)

    def get_journal_mode_sync(self) -> str:
        """Returns active SQLite journal mode via Ring 2 read path."""
        with self._sync_lock:
            conn = self._ensure_conn()
            return self._state_repo.get_journal_mode(conn)

    def count_prefix_keys_sync(self, prefix: str) -> int:
        """Counts keys matching a prefix (e.g., `sop:`)."""
        with self._sync_lock:
            conn = self._ensure_conn()
            return self._state_repo.count_by_prefix(conn, str(prefix))

    def list_prefix_keys_sync(self, prefix: str, limit: int = 50) -> list:
        """Lists keys matching a prefix (up to `limit`)."""
        with self._sync_lock:
            conn = self._ensure_conn()
            return self._state_repo.list_keys_by_prefix(conn, str(prefix), limit)

    def get_source_trust_sync(self, source_id: str) -> SourceTrustRecord:
        """Returns persisted Beta(alpha_s, beta_s) provenance trust record for a claim source."""
        if self.db_path != ":memory:" and self._active_savepoints == 0:
            try:
                conn = self._get_read_conn()
                return self._state_repo.get_source_trust(conn, source_id)
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                log_event("l2_semantic.kv_store", "WARNING", "Thread-local get_source_trust failed: %s", exc)
        with self._sync_lock:
            conn = self._ensure_conn()
            return self._state_repo.get_source_trust(conn, source_id)

    def ensure_source_trust_sync(self, source_id: str) -> SourceTrustRecord:
        """Atomically ensures a claim source has a persisted prior row in SQLite source_trust."""
        with self._saga_tx_lock, self._sync_lock:
            conn = self._ensure_conn()
            rec = self._state_repo.ensure_source_trust(conn, source_id)
            if self._active_savepoints == 0 and conn.in_transaction:
                conn.commit()
            return rec

    def update_source_trust_sync(
        self,
        source_id: str,
        *,
        outcome: str,
        weight: float | None = None,
    ) -> SourceTrustRecord:
        """Atomically updates Beta(alpha_s, beta_s) provenance trust in SQLite WAL."""
        with self._saga_tx_lock, self._sync_lock:
            conn = self._ensure_conn()
            rec = self._state_repo.update_source_trust(conn, source_id, outcome=outcome, weight=weight)
            if self._active_savepoints == 0 and conn.in_transaction:
                conn.commit()
            return rec

    def list_source_trust_sync(self) -> list[SourceTrustRecord]:
        """Lists all persisted Beta source trust records."""
        if self.db_path != ":memory:" and self._active_savepoints == 0:
            try:
                conn = self._get_read_conn()
                return self._state_repo.list_source_trust(conn)
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                log_event("l2_semantic.kv_store", "WARNING", "Thread-local list_source_trust failed: %s", exc)
        with self._sync_lock:
            conn = self._ensure_conn()
            return self._state_repo.list_source_trust(conn)

    async def count(self) -> int:
        """Asynchronous record count."""
        async with self._lock:
            return await asyncio.to_thread(self.count_sync)

    def delete_sync(self, key: str, reason: str = "delete") -> bool:
        """Synchronously deletes a state variable from KV and appends to SHA-256 audit chain."""
        self._enforce_direct_write_trap(
            allowed_files=(
                "write_path.py",
                "write_tx.py",
                "sleep_pipeline.py",
                "kv_wal.py",
            )
        )
        with self._saga_tx_lock, self._sync_lock:
            conn = self._ensure_conn()
            try:
                with self._tx_scope(conn):
                    deleted = self._state_repo.delete_state(conn, key)
                    if deleted:
                        now = time.time()
                        val_hash = hashlib.sha256(b'"__DELETED__"').hexdigest()
                        next_seq, prev_h = self._audit_repo.get_last_entry(conn)
                        entry_hash = self._audit_repo.compute_entry_hash(next_seq, now, key, val_hash, prev_h)
                        self._audit_repo.insert_audit_entry(
                            conn=conn,
                            audit_cols=self._audit_cols,
                            seq=next_seq,
                            timestamp=now,
                            key=key,
                            val_hash=val_hash,
                            prev_h=prev_h,
                            entry_hash=entry_hash,
                            val_json='"__DELETED__"',
                            confidence=0.0,
                            reason=str(reason or "delete"),
                        )
                        self._prev_hash = entry_hash
                if self._active_savepoints == 0 and conn.in_transaction:
                    conn.commit()
            except sqlite3.IntegrityError as ie:
                _log_kv_integrity_error("delete_sync", key, ie)
                raise
            return deleted

    def _delete_state_from_async(self, key: str, reason: str) -> bool:
        return self.delete_sync(key, reason=reason)

    async def delete_state(self, key: str, reason: str = "delete") -> bool:
        """Asynchronously deletes a state variable from KV with SHA-256 audit log entry."""
        async with self._lock:
            return await asyncio.to_thread(self._delete_state_from_async, key, reason)

    # Nagrobkowy marker zapisywany przez delete_sync: value_hash = sha256(b'"__DELETED__"').
    # Drugi wariant (bez cudzysłowów) pokrywa legacy-entry'e rozpoznawane w verify_audit_log.
    _DELETED_TOMBSTONE_HASHES: tuple[str, ...] = (
        hashlib.sha256(b'"__DELETED__"').hexdigest(),
        hashlib.sha256(b"__DELETED__").hexdigest(),
    )

    def list_deleted_tombstone_keys_sync(self) -> set[str]:
        """Zwraca klucze, których NAJNOWSZY wpis state_audit_log jest jawnym nagrobkiem usunięcia.

        C3-T5: publiczny protokół Ring 2 — konsumenci z Ring 3 (ingest) nie wolno im
        grzebać w prywatnych `_sync_lock`/`_ensure_conn`; pojedynczy JOIN na MAX(seq)
        per key czyta łańcuch audytu tylko do odczytu.
        """
        try:
            if self.db_path != ":memory:" and self._active_savepoints == 0:
                try:
                    return self._query_deleted_tombstone_keys(self._get_read_conn())
                except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                    log_event("l2_semantic.kv_store", "WARNING", "Thread-local tombstone read failed, falling back to sync lock: %s", exc)
            with self._sync_lock:
                return self._query_deleted_tombstone_keys(self._ensure_conn())
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            log_event(
                "l2_semantic.kv_store",
                "WARNING",
                "[SWALLOW:tombstone-list-query-failed] %r",
                exc,
                fields={
                    "subsystem": "l2_semantic.kv_store", "error_type": type(exc).__name__,
                    "error_repr": repr(exc)[:200],
                    "swallow_decision": "tombstone_list_returns_empty_set",
                },
            )
            return set()

    def _query_deleted_tombstone_keys(self, conn: sqlite3.Connection) -> builtins.set[str]:
        """Single JOIN on MAX(seq) per key against the audit chain (read-only, no mutation)."""
        with contextlib.closing(conn.cursor()) as cursor:
            cursor.execute(
                "SELECT a.key FROM state_audit_log a "
                "JOIN (SELECT key, MAX(seq) AS max_seq FROM state_audit_log GROUP BY key) m "
                "ON a.key = m.key AND a.seq = m.max_seq "
                "WHERE a.value_hash IN (?, ?)",
                self._DELETED_TOMBSTONE_HASHES,
            )
            return {str(row[0]) for row in cursor.fetchall() if row and row[0]}

    def search_candidates_sync(  # Boundary I/O: SQLite FTS5/PK candidate reader
        self,
        query: str = "",
        limit: int = 100,
        words: list[str] | None = None,
        stems: list[str] | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Candidate search in SQL (PK index + FTS5) instead of O(N) table scan."""
        if self.db_path != ":memory:" and self._active_savepoints == 0:
            try:
                conn = self._get_read_conn()
                return self._state_repo.search_candidates(
                    conn=conn,
                    query=query,
                    limit=limit,
                    words=words,
                    stems=stems,
                )
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                log_event("l2_semantic.kv_store", "WARNING", "Thread-local read failed, falling back to sync lock: %s", exc)
        with self._sync_lock:
            conn = self._ensure_conn()
            return self._state_repo.search_candidates(
                conn=conn,
                query=query,
                limit=limit,
                words=words,
                stems=stems,
            )

    def get_arbitration_candidates_sync(  # Boundary I/O: SQLite arbiter candidate reader
        self,
        key: str,
        value: Any = None,
        limit: int = 100,
    ) -> dict[str, dict[str, Any]]:
        """Narrows ConflictArbiter candidates in SQL instead of O(N) scan."""
        with self._sync_lock:
            conn = self._ensure_conn()
            return self._state_repo.get_arbitration_candidates(
                conn=conn,
                key=key,
                value=value,
                limit=limit,
            )

    def get_constraint_candidates_sync(self, limit: int = 64) -> dict[str, dict[str, Any]]:  # Boundary I/O: SQLite Z3 candidate reader
        """Fetches active rule/constraint/plan/config records for Z3 SMT arbitration."""
        with self._sync_lock:
            conn = self._ensure_conn()
            return self._state_repo.get_constraint_candidates(conn=conn, limit=limit)

    def get_salience_candidates_sync(  # Boundary I/O: SQLite JSON-pushdown salience reader
        self,
        touched_keys: list[str] | None = None,
        since_timestamp: float | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Zwraca kandydatów salience bezpośrednio z silnika SQLite (V210 JSON-pushdown)."""
        with self._sync_lock:
            conn = self._ensure_conn()
            return self._state_repo.get_salience_candidates(
                conn=conn,
                touched_keys=touched_keys,
                since_timestamp=since_timestamp,
                limit=limit,
            )

    async def get_salience_candidates(  # Boundary I/O: SQLite JSON-pushdown salience reader
        self,
        touched_keys: list[str] | None = None,
        since_timestamp: float | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Asynchroniczne pobranie kandydatów salience (V210)."""
        async with self._lock:
            return await asyncio.to_thread(
                self.get_salience_candidates_sync,
                touched_keys=touched_keys,
                since_timestamp=since_timestamp,
                limit=limit,
            )

    def get_all_sync(self, limit: int = 1000, offset: int = 0, paged: bool = True) -> dict[str, Any]:  # Boundary I/O: paginated SQLite KV reader
        """Paginated retrieval of KV records."""
        if paged is False:
            raise ValueError(
                "get_all_sync without pagination is prohibited (V80.3 T1). "
                "Specify paged=True and limit to iterate safely over state_variables."
            )
        with self._sync_lock:
            conn = self._ensure_conn()
            return self._state_repo.get_all(conn, limit=limit, offset=offset)

    async def get_all_states(self, limit: int = 1000, offset: int = 0, paged: bool = True) -> dict[str, Any]:  # Boundary I/O: paginated SQLite KV reader
        """Asynchronous paginated retrieval of KV records."""
        if paged is False:
            raise ValueError(
                "get_all_states without pagination is prohibited (V80.3 T1). "
                "Specify paged=True and limit."
            )
        async with self._lock:
            return await asyncio.to_thread(self.get_all_sync, limit=limit, offset=offset, paged=True)

    def get_recent_sync(self, max_age_seconds: float = 900.0, limit: int = 25) -> list[dict[str, Any]]:  # Boundary I/O: recent SQLite KV reader
        """Returns most recently written states ordered chronologically."""
        with self._sync_lock:
            conn = self._ensure_conn()
            return self._state_repo.get_recent(conn, max_age_seconds=max_age_seconds, limit=limit)

    set = set_sync
    get = get_sync
    get_all = get_all_sync
    get_recent = get_recent_sync

    def checkpoint_wal_sync(self, truncate: bool = True) -> dict[str, Any]:  # Boundary I/O: SQLite WAL checkpoint stats
        """Executes controlled WAL checkpoint for main and audit databases."""
        with self._sync_lock:
            # R2-3: NIE commitujemy na obcych (thread-local) połączeniach czytelników.
            # SQLite WAL nie wymaga COMMIT na read-only/autocommit połączeniu innego
            # wątku, a commit na obcym handlerze to cross-thread race z równoległym
            # odczytem (checkpoint dotyczy wyłącznie połączenia zapisującego).
            return self._connection_mgr.checkpoint_wal(
                conn=self._conn,
                db_path=self.db_path,
                audit_db_path=self.audit_db_path,
                truncate=truncate,
            )

    async def checkpoint_wal(self, truncate: bool = True) -> dict[str, Any]:  # Boundary I/O: SQLite WAL checkpoint stats
        """Async wrapper for `checkpoint_wal_sync`."""
        async with self._lock:
            return self.checkpoint_wal_sync(truncate=truncate)


    def close_sync(self) -> None:
        """Closes KV connection after TRUNCATE WAL checkpoint."""
        with self._sync_lock:
            self._connection_mgr.close(
                conn=self._conn,
                db_path=self.db_path,
                audit_db_path=self.audit_db_path,
                checkpoint_fn=self.checkpoint_wal_sync,
            )
            self._conn = None
            for r_conn in list(self._reader_conns):
                try:
                    r_conn.close()
                except (sqlite3.Error, OSError, RuntimeError) as exc:
                    log_event("l2_semantic.kv_store", "WARNING", "reader conn close skipped: %s", exc)
            self._reader_conns = []
            local = self._local_reader
            if local is not None:
                conn = getattr(local, "conn", None)
                if conn is not None:
                    try:
                        conn.close()
                    except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                        log_event("l2_semantic.kv_store", "WARNING", "thread-local reader close skipped: %s", exc)
                self._local_reader = None

    async def close(self) -> None:
        """Asynchronously closes KV store with WAL checkpoint."""
        async with self._lock:
            self.close_sync()


    def authorize_redaction(
        self,
        seq: int,
        key: str,
        value_hash: str,
        reason: str = REDACTION_LEGACY_REASON,
    ) -> dict[str, str | int | bool]:
        """Public API registering an authorized redaction in `audit_redactions`."""
        with self._saga_tx_lock, self._sync_lock:
            conn = self._ensure_conn()
            with self._tx_scope(conn):
                return self._audit_repo.authorize_redaction(conn, seq, key, value_hash, reason)

    def redact_audit_entry(
        self,
        seq: int,
        reason: str = "SEC-001",
        redacted_value: str | None = None,
    ) -> dict[str, str | int | bool]:
        """Authorized content redaction of an audit entry (V87/T1, ADR-008)."""
        with self._saga_tx_lock, self._sync_lock:
            conn = self._ensure_conn()
            return self._audit_repo.redact_audit_entry(conn, seq, reason, redacted_value)

    def save_l0_step_counter(self, step_count: int, total_energy: float = 0.0) -> None:
        """Persists monotonic L0-TTT step counter."""
        with self._saga_tx_lock, self._sync_lock:
            conn = self._ensure_conn()
            with self._tx_scope(conn):
                self._l0_repo.save_step_counter(conn, step_count, total_energy)

    def load_l0_step_counter(self) -> dict[str, int | float] | None:
        """Loads last persistent L0-TTT step counter state or None."""
        with self._sync_lock:
            conn = self._ensure_conn()
            return self._l0_repo.load_step_counter(conn)

    def append_audit_log_sync(self, entry: dict[str, Any]) -> str:  # Boundary I/O: SQLite SHA-256 audit row writer
        """Synchronously appends a new entry to the cryptographic SHA-256 Hash-Chain."""
        with self._saga_tx_lock, self._sync_lock:
            conn = self._ensure_conn()
            with self._tx_scope(conn):
                entry_hash = self._audit_repo.append_audit_log(
                    conn=conn,
                    audit_cols=self._audit_cols,
                    entry=entry,
                )
            if self._active_savepoints == 0 and conn.in_transaction:
                conn.commit()
            self._prev_hash = entry_hash
            return entry_hash

    async def append_audit_log(self, entry: dict[str, Any]) -> str:  # Boundary I/O: SQLite SHA-256 audit row writer
        """Appends a new entry to the cryptographic SHA-256 Hash-Chain."""
        async with self._lock:
            return await asyncio.to_thread(self.append_audit_log_sync, entry)

    @property
    def last_stale_derivations(self) -> list[str]:
        """Returns stale derivations discovered in the last deep audit check."""
        # Kontrakt: Sha256AuditLedgerRepository inicjalizuje last_stale_derivations w __init__.
        return self._audit_repo.last_stale_derivations

    def batch_flag_stale_derivations_sync(
        self,
        current_ttt_step: int,
        step_delta_threshold: int = 50,
    ) -> list[str]:
        """V193/V319: Atomic batch flagging of stale domain derivations directly in SQLite (O(1) I/O)."""
        with self._saga_tx_lock, self._sync_lock:
            conn = self._ensure_conn()
            try:
                with self._tx_scope(conn):
                    flagged = self._state_repo.batch_flag_stale_derivations(
                        conn=conn,
                        current_ttt_step=current_ttt_step,
                        step_delta_threshold=step_delta_threshold,
                    )
                    if flagged:
                        entry = {
                            "key": "batch:stale_derivations",
                            "value": {
                                "action": "batch_stale_derivation_mark", "count": len(flagged),
                                "keys": flagged, "current_ttt_step": current_ttt_step,
                            },
                            "confidence": 1.0, "reason": "batch_stale_derivation_mark",
                            "timestamp": time.time(),
                        }
                        entry_hash = self._audit_repo.append_audit_log(
                            conn=conn,
                            audit_cols=self._audit_cols,
                            entry=entry,
                        )
                        self._prev_hash = entry_hash
                return flagged
            except sqlite3.IntegrityError as ie:
                _log_kv_integrity_error("batch_flag_stale_derivations_sync", "batch:stale_derivations", ie)
                raise

    def get_records_needing_revalidation_sync(self, limit: int = 5) -> list[dict[str, Any]]:  # Boundary I/O: SQLite revalidation reader
        """Retrieves top-K records needing revalidation for active sleep consolidation."""
        with self._sync_lock:
            conn = self._ensure_conn()
            return self._state_repo.get_records_needing_revalidation(conn=conn, limit=limit)

    def touch_access_batch_sync(self, keys: Sequence[str]) -> int:
        """Atomically increments SQLite access_count and refreshes last_accessed for retrieved winners."""
        unique_keys = [k for k in dict.fromkeys(str(x).strip() for x in keys) if k]
        if not unique_keys:
            return 0
        with self._saga_tx_lock, self._sync_lock:
            conn = self._ensure_conn()
            touched = 0
            try:
                with self._tx_scope(conn):
                    for k in unique_keys:
                        self._state_repo.touch_access(conn, k)
                        touched += 1
                return touched
            except sqlite3.IntegrityError as ie:
                _log_kv_integrity_error("touch_access_batch_sync", f"n={len(unique_keys)}", ie)
                raise

    def update_control_plane_derivation_sync(  # Boundary I/O: SQLite JSON derivation column updater
        self,
        key: str,
        derivation_envelope: dict[str, Any],
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Updates derivation envelope and appends an immutable superseding audit row (never mutates history)."""
        self._enforce_direct_write_trap()
        with self._saga_tx_lock, self._sync_lock:
            conn = self._ensure_conn()
            try:
                with self._tx_scope(conn):
                    self._state_repo.update_control_plane_derivation(
                        conn=conn,
                        key=key,
                        derivation_envelope=derivation_envelope,
                        metadata=metadata,
                    )
                    with contextlib.closing(conn.cursor()) as cur:
                        cur.execute(
                            "SELECT value, value_hash, confidence FROM state_variables WHERE key = ?",
                            (key,),
                        )
                        sv_row = cur.fetchone()
                        cur.execute(
                            "SELECT seq FROM state_audit_log WHERE key = ? ORDER BY seq DESC LIMIT 1",
                            (key,),
                        )
                        prev_audit = cur.fetchone()
                    prev_seq = int(prev_audit["seq"]) if prev_audit is not None else None
                    raw_val_str = str(sv_row["value"]) if (sv_row is not None and sv_row["value"] is not None) else ""
                    val_h = str(sv_row["value_hash"]) if (sv_row is not None and sv_row["value_hash"]) else hashlib.sha256(raw_val_str.encode("utf-8")).hexdigest()
                    conf_val = float(sv_row["confidence"]) if (sv_row is not None and sv_row["confidence"] is not None) else 1.0
                    reason_str = (
                        f"active_epistemic_regrounding:supersedes_seq={prev_seq}"
                        if prev_seq is not None
                        else "active_epistemic_regrounding"
                    )
                    entry = {
                        "key": key,
                        "value": raw_val_str,
                        "raw_value_text": raw_val_str,
                        "value_hash": val_h,
                        "confidence": conf_val,
                        "reason": reason_str,
                        "supersedes_seq": prev_seq,
                        "timestamp": time.time(),
                    }
                    entry_hash = self._audit_repo.append_audit_log(
                        conn=conn,
                        audit_cols=self._audit_cols,
                        entry=entry,
                    )
                    self._prev_hash = entry_hash
            except sqlite3.IntegrityError as ie:
                _log_kv_integrity_error("update_control_plane_derivation_sync", key, ie)
                raise

    def purge_ephemeral_namespaces_sync(
        self,
        max_age_s: float = 3600.0,
        graph_store: Any = None,
        vector_store: Any = None,
        hot_buffer: Any = None,
    ) -> int:
        """GC for probe:* and session_tmp:* ephemeral namespaces."""
        cutoff = time.time() - float(max_age_s)
        purged = 0
        with self._saga_tx_lock, self._sync_lock:
            conn = self._ensure_conn()
            with self._tx_scope(conn):
                cur = conn.cursor()
                cur.execute(
                    "SELECT key FROM state_variables WHERE (key LIKE 'probe:%' OR key LIKE 'session_tmp:%') AND timestamp < ?",
                    (cutoff,),
                )
                expired_keys = [r[0] for r in cur.fetchall()]
            for k in expired_keys:
                try:
                    if self.delete_sync(k):
                        purged += 1
                except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as ex:
                    log_event("l2_semantic.kv_store", "WARNING", "purge_ephemeral_namespaces failed for %s: %s", k, ex)
                if graph_store is not None and callable(getattr(graph_store, "remove_subject_edges_sync", None)):
                    try:
                        graph_store.remove_subject_edges_sync(k)
                    except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                        log_event("l2_semantic.kv_store", "WARNING", "remove_subject_edges_sync skipped for %s: %s", k, exc)
                if vector_store is not None:
                    # R2-3: kasowanie po kluczu upsert (realny nośnik punktu w USearch),
                    # dopiero potem fallback na delete_sync/delete.
                    del_fn = getattr(vector_store, "delete_by_upsert_key_sync", None)
                    if not callable(del_fn):
                        del_fn = getattr(vector_store, "delete_sync", None) or getattr(vector_store, "delete", None)
                    if callable(del_fn):
                        try:
                            del_fn(k)
                        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                            log_event("l2_semantic.kv_store", "WARNING", "vector delete skipped for %s: %s", k, exc)
                if hot_buffer is not None:
                    try:
                        if hasattr(hot_buffer, "purge"):
                            hot_buffer.purge(k)
                        elif hasattr(hot_buffer, "evict"):
                            hot_buffer.evict(k)
                        elif hasattr(hot_buffer, "pop"):
                            hot_buffer.pop(k, None)
                    except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                        log_event("l2_semantic.kv_store", "WARNING", "hot_buffer purge skipped for %s: %s", k, exc)
        return purged

    async def purge_ephemeral_namespaces(
        self,
        max_age_s: float = 3600.0,
        graph_store: Any = None,
        vector_store: Any = None,
        hot_buffer: Any = None,
    ) -> int:
        return await asyncio.to_thread(
            self.purge_ephemeral_namespaces_sync,
            max_age_s=max_age_s,
            graph_store=graph_store,
            vector_store=vector_store,
            hot_buffer=hot_buffer,
        )

    def verify_audit_log_sync(
        self,
        deep: bool = True,
        current_ttt_step_hash: str | None = None,
    ) -> tuple[bool, int]:
        """Strictly read-only verification of SHA-256 hash-chain and F-10 cross-table consistency."""
        with self._sync_lock:
            conn = self._ensure_conn()
            cols = self._audit_cols
            use_ro_uri = (
                self.db_path != ":memory:"
                and self._active_savepoints == 0
                and not conn.in_transaction
                and Path(self.db_path).exists()
            )
            if use_ro_uri:
                ro_conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
                ro_conn.row_factory = sqlite3.Row
                try:
                    if self.audit_db_path and Path(self.audit_db_path).exists():
                        escaped_audit_path = str(self.audit_db_path).replace("'", "''")
                        ro_conn.execute(
                            f"ATTACH DATABASE 'file:{escaped_audit_path}?mode=ro' AS audit"
                        )
                    is_valid, broken_seq, last_hash = self._audit_repo.verify_audit_log(
                        conn=ro_conn,
                        audit_cols=cols,
                        deep=deep,
                        current_ttt_step_hash=current_ttt_step_hash,
                    )
                finally:
                    ro_conn.close()
            else:
                is_valid, broken_seq, last_hash = self._audit_repo.verify_audit_log(
                    conn=conn,
                    audit_cols=cols,
                    deep=deep,
                    current_ttt_step_hash=current_ttt_step_hash,
                )
            if is_valid and last_hash != "0" * 64:
                self._prev_hash = last_hash
            return is_valid, broken_seq


    async def verify_audit_log(
        self,
        deep: bool = True,
        current_ttt_step_hash: str | None = None,
    ) -> tuple[bool, int]:
        """Verifies cryptographic integrity of the entire SHA-256 audit chain."""
        async with self._lock:
            return self.verify_audit_log_sync(deep=deep, current_ttt_step_hash=current_ttt_step_hash)

    async def verify_chain_integrity(self) -> tuple[bool, int]:
        """Alias delegating to verify_audit_log(deep=False)."""
        return await self.verify_audit_log(deep=False)


    def verify_audit_log_chain_sync(self, deep: bool = True) -> tuple[bool, int]:
        """Synchronous alias delegating to verify_audit_log_sync()."""
        return self.verify_audit_log_sync(deep=deep)

    def unseal_sync(self, key: str, reason: str = "unseal") -> str:
        """V187 / N6 Epoché unseal: Sets epistemic_status to 'active' and commits to SHA-256 audit log."""
        if is_read_path_active():
            raise ValueError(f"Read path is forbidden from mutating state_variables (key={key!r})")
        self._enforce_direct_write_trap(allowed_files=("write_path.py", "write_tx.py", "kv_wal.py"))
        existing = self.get_sync(key)
        if existing is None:
            raise KeyError(f"Cannot unseal non-existent key: {key}")
        meta = dict(existing.get("metadata") or {})
        stamp_epistemic_status(meta, EpistemicStatus.ACTIVE)
        for fld in ("falsifier", "reach", "derivation_envelope"):
            if existing.get(fld) is not None and fld not in meta:
                meta[fld] = existing[fld]
        return self._set_state_internal(
            key=str(existing.get("key") or key),
            value=existing.get("value"),
            confidence=float(existing.get("confidence", 1.0)),
            metadata=meta,
            reason=reason,
        )

    async def unseal(self, key: str, reason: str = "unseal") -> str:
        """Async alias for unseal_sync."""
        async with self._lock:
            return self.unseal_sync(key=key, reason=reason)

    def suspend_sync(self, key: str, reason: str = "epoche_suspend") -> str:
        """V187 / N6 Epoché suspend: Sets epistemic_status to SUSPENDED and commits to SHA-256 audit log."""
        if is_read_path_active():
            raise ValueError(f"Read path is forbidden from mutating state_variables (key={key!r})")
        # V330-A F-01: suspension is a state mutation — only EpistemicWritePath (or the
        # kv_store async alias) may reach it when the write trap is enforced.
        self._enforce_direct_write_trap(allowed_files=("write_path.py", "write_tx.py", "kv_wal.py"))
        existing = self.get_sync(key)
        if existing is None:
            raise KeyError(f"Cannot suspend non-existent key: {key}")
        meta = dict(existing.get("metadata") or {})
        stamp_epistemic_status(meta, EpistemicStatus.SUSPENDED)
        for fld in ("falsifier", "reach", "derivation_envelope"):
            if existing.get(fld) is not None and fld not in meta:
                meta[fld] = existing[fld]
        return self._set_state_internal(
            key=str(existing.get("key") or key),
            value=existing.get("value"),
            confidence=float(existing.get("confidence", 1.0)),
            metadata=meta,
            reason=reason,
        )

    async def suspend(self, key: str, reason: str = "epoche_suspend") -> str:
        """Async alias for suspend_sync."""
        async with self._lock:
            return self.suspend_sync(key=key, reason=reason)

    def heal_audit_log_chain(self) -> tuple[int, bool]:
        """Synchronously heal SHA-256 hash-chain integrity and clamp confidence values."""
        with self._sync_lock:
            conn = self._ensure_conn()
            cols = self._audit_cols
            count, ok, last_hash = self._audit_repo.heal_audit_log_chain(
                conn=conn,
                audit_cols=cols,
            )
            self._prev_hash = last_hash
            return count, ok


    def purge_stale_probe_keys(self, prefixes: list[str] | None = None) -> int:
        """Purges test / probe keys from state_variables."""
        self._enforce_direct_write_trap(allowed_files=("write_path.py", "write_tx.py"))
        if not prefixes:
            raise ValueError("prefixes list must be explicitly provided to purge_stale_probe_keys")
        with self._saga_tx_lock, self._sync_lock:
            conn = self._ensure_conn()
            with self._tx_scope(conn):
                return self._state_repo.purge_stale_probe_keys(conn, prefixes)


    async def create_transaction_intent(self, tx_id: str, record: MemoryRecord) -> None:
        """Records transaction intent before external store writes."""
        async with self._lock:
            with self._saga_tx_lock, self._sync_lock:
                conn = self._ensure_conn()
                with self._tx_scope(conn):
                    self._tx_repo.create_intent(conn, tx_id, record)

    async def mark_intent_committed(self, tx_id: str) -> None:
        """Marks transaction intent as committed across all stores."""
        async with self._lock:
            with self._saga_tx_lock, self._sync_lock:
                conn = self._ensure_conn()
                with self._tx_scope(conn):
                    self._tx_repo.mark_committed(conn, tx_id)

    async def mark_intent_failed(self, tx_id: str, error: str) -> None:
        """Marks transaction intent as failed and needing compensation."""
        async with self._lock:
            with self._saga_tx_lock, self._sync_lock:
                conn = self._ensure_conn()
                with self._tx_scope(conn):
                    self._tx_repo.mark_failed(conn, tx_id, error)

    async def get_dangling_intents(self) -> list[dict[str, Any]]:  # Boundary I/O: SQLite intent log reader
        """Returns list of transaction intents remaining in PENDING state."""
        async with self._lock:
            conn = self._ensure_conn()
            return self._tx_repo.get_dangling_intents(conn)

    def create_pending_intent_sync(self, tx_id: str, key: str, predicate: str, value: Any) -> bool:
        """V330-B (F-18): fizyczny PENDING w transaction_intent_log przed zapisem SAGA.

        Insert żyje w tej samej transakcji co zapis KV (savepoint), więc kolumna
        czasu jest atomowa: bez commitu nie ma śladu, po commicie jest PENDING.
        """
        self._enforce_direct_write_trap(
            allowed_files=("write_path.py", "write_tx.py", "kv_wal.py")
        )
        with self._saga_tx_lock, self._sync_lock:
            conn = self._ensure_conn()
            record = MemoryRecord(
                subject=str(key),
                predicate=str(predicate or "state_is"),
                object=str(value),
                confidence=1.0,
                timestamp=time.time(),
                is_state_variable=True,
            )
            created = self._tx_repo.create_intent(conn, tx_id, record) == 1
            if self._active_savepoints == 0 and conn.in_transaction:
                conn.commit()
            return created

    def mark_intent_committed_sync(self, tx_id: str) -> bool:
        """V330-B (F-18): PENDING → COMMITTED dopiero po realnym granicznym commicie."""
        self._enforce_direct_write_trap(
            allowed_files=("write_path.py", "write_tx.py", "kv_wal.py")
        )
        with self._saga_tx_lock, self._sync_lock:
            conn = self._ensure_conn()
            updated = self._tx_repo.mark_committed(conn, tx_id)
            if self._active_savepoints == 0 and conn.in_transaction:
                conn.commit()
        return updated == 1

    def get_dangling_intents_sync(self) -> list[dict[str, Any]]:  # Boundary I/O: SQLite intent log reader
        """Synchronously lists transaction intents remaining in PENDING state."""
        with self._sync_lock:
            conn = self._ensure_conn()
            return self._tx_repo.get_dangling_intents(conn)

    def mark_intent_failed_sync(self, tx_id: str, error: str) -> bool:
        """V330-B (F-18): PENDING → FAILED z udokumentowanym powodem kompensacji."""
        self._enforce_direct_write_trap(
            allowed_files=("write_path.py", "write_tx.py", "kv_wal.py", "boot.py")
        )
        with self._saga_tx_lock, self._sync_lock:
            conn = self._ensure_conn()
            updated = self._tx_repo.mark_failed(conn, tx_id, str(error)[:512])
            if self._active_savepoints == 0 and conn.in_transaction:
                conn.commit()
        return updated == 1

    def audit_entry_count_sync(self, entry_hash: str) -> int:
        """V330-B (F-06): readback fizycznego wpisu audytu po hashu (rowcount z bazy)."""
        with self._sync_lock:
            conn = self._ensure_conn()
            with contextlib.closing(conn.cursor()) as cursor:
                cursor.execute(
                    "SELECT COUNT(*) FROM state_audit_log WHERE entry_hash = ?",
                    (str(entry_hash),),
                )
                row = cursor.fetchone()
                return int(row[0]) if row else 0

    async def record_sleep_checkpoint(
        self,
        checkpoint_id: str,
        last_processed_step_id: int,
        sessions_consolidated: int = 0,
        sops_baked: int = 0,
        facts_superseded: int = 0,
        duration_ms: float = 0.0,
    ) -> bool:
        """Records a sleep consolidation cycle in the checkpoint table and SHA-256 audit log."""
        if not checkpoint_id:
            raise ValueError("checkpoint_id is required for sleep checkpoint record")
        val_json = native_json.dumps_str(
            {
                "last_processed_step_id": int(last_processed_step_id),
                "sessions_consolidated": int(sessions_consolidated), "sops_baked": int(sops_baked),
                "facts_superseded": int(facts_superseded), "duration_ms": float(duration_ms),
            },
            default=str,
            ensure_ascii=False,
        )
        now = time.time()

        async with self._lock:
            with self._saga_tx_lock, self._sync_lock:
                conn = self._ensure_conn()
                with self._tx_scope(conn):
                    created = self._checkpoint_repo.record_checkpoint(
                        conn=conn,
                        checkpoint_id=checkpoint_id,
                        last_processed_step_id=last_processed_step_id,
                        sessions_consolidated=sessions_consolidated,
                        sops_baked=sops_baked,
                        facts_superseded=facts_superseded,
                        duration_ms=duration_ms,
                        timestamp=now,
                    )
                    if not created:
                        return False
                    val_hash = hashlib.sha256(val_json.encode("utf-8")).hexdigest()
                    next_seq, prev_h = self._audit_repo.get_last_entry(conn)
                    entry_hash = self._audit_repo.compute_entry_hash(next_seq, now, checkpoint_id, val_hash, prev_h)
                    self._audit_repo.insert_audit_entry(
                        conn=conn,
                        audit_cols=self._audit_cols,
                        seq=next_seq,
                        timestamp=now,
                        key=checkpoint_id,
                        val_hash=val_hash,
                        prev_h=prev_h,
                        entry_hash=entry_hash,
                        val_json=val_json,
                        confidence=1.0,
                        reason="sleep_checkpoint",
                    )
                    self._prev_hash = entry_hash
            return True




    def count_audit_log_rows_sync(self) -> int:
        """Returns row count of `state_audit_log` across main or attached audit DB."""
        try:
            conn = self._ensure_conn()
            count = self._audit_repo.count_audit_entries(conn)
            if count > 0:
                return count
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            log_event(
                "l2_semantic.kv_store",
                "WARNING",
                "[SWALLOW:audit-count-main-tbl-missing] %r",
                exc,
                fields={
                    "subsystem": "l2_semantic.kv_store", "error_type": type(exc).__name__,
                    "error_repr": repr(exc)[:200],
                    "swallow_decision": "audit_count_fallback_audit_db",
                },
            )
        audit_path = self.audit_db_path
        if audit_path and str(audit_path) != ":memory:":
            try:
                apath = Path(str(audit_path))
                if apath.exists():
                    with sqlite3.connect(str(apath)) as aconn:
                        return self._audit_repo.count_audit_entries(aconn)
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                log_event(
                    "l2_semantic.kv_store",
                    "WARNING",
                    "[SWALLOW:audit-count-separate-db-unreadable] %r",
                    exc,
                    fields={
                        "subsystem": "l2_semantic.kv_store", "error_type": type(exc).__name__,
                        "error_repr": repr(exc)[:200],
                        "swallow_decision": "audit_count_returns_zero",
                    },
                )
        return 0

    def count_pending_intents_sync(self) -> int:
        """Returns count of PENDING `transaction_intents`."""
        with self._sync_lock:
            conn = self._ensure_conn()
            return int(TransactionIntentRepository.count_pending(conn))


    def savepoint(self, name: str = "saga_tx") -> None:
        """Creates a transaction savepoint across KV and attached audit databases."""
        name = validate_sql_identifier(name)
        self._saga_tx_lock.acquire()
        try:
            with self._sync_lock:
                conn = self._ensure_conn()
                conn.execute(f"SAVEPOINT {name};")
                self._active_savepoints = self._active_savepoints + 1
                self._savepoint_prev_hashes[name] = str(self._prev_hash)
        except (sqlite3.Error, OSError, RuntimeError):
            try:
                self._saga_tx_lock.release()
            except RuntimeError as rel_exc:
                log_event("l2_semantic.kv_store", "WARNING", "savepoint _saga_tx_lock release skipped: %s", rel_exc)
            raise

    def rollback_savepoint(self, name: str = "saga_tx") -> None:
        """Rolls back to named savepoint, restoring previous DB state and SHA-256 tip."""
        name = validate_sql_identifier(name)
        try:
            with self._sync_lock:
                conn: sqlite3.Connection | None = None
                rolled_back_ok = False
                try:
                    conn = self._ensure_conn()
                    conn.execute(f"ROLLBACK TO {name};")
                    conn.execute(f"RELEASE {name};")
                    rolled_back_ok = True
                finally:
                    self._active_savepoints = max(0, self._active_savepoints - 1)
                    if conn is not None and self._active_savepoints == 0 and conn.in_transaction:
                        if rolled_back_ok:
                            try:
                                conn.commit()
                            except sqlite3.Error as cm_exc:
                                log_event("l2_semantic.kv_store", "WARNING", "rollback_savepoint commit cleanup failed: %s", cm_exc)
                                try:
                                    conn.rollback()
                                except sqlite3.Error as rb_exc:
                                    log_event("l2_semantic.kv_store", "WARNING", "rollback_savepoint fallback rollback failed: %s", rb_exc)
                        else:
                            try:
                                conn.rollback()
                            except sqlite3.Error as rb_exc:
                                log_event("l2_semantic.kv_store", "WARNING", "rollback_savepoint outer rollback failed: %s", rb_exc)
                    if name in self._savepoint_prev_hashes:
                        self._prev_hash = self._savepoint_prev_hashes.pop(name)
                    elif conn is not None:
                        try:
                            _, self._prev_hash = self._audit_repo.get_last_entry(conn)
                        except sqlite3.Error as hash_exc:
                            log_event("l2_semantic.kv_store", "WARNING", "rollback_savepoint prev_hash re-derive failed: %s", hash_exc)
        finally:
            try:
                self._saga_tx_lock.release()
            except RuntimeError as rel_exc:
                log_event("l2_semantic.kv_store", "WARNING", "rollback_savepoint _saga_tx_lock release skipped: %s", rel_exc)

    def release_savepoint(self, name: str = "saga_tx") -> None:
        """Releases named savepoint on successful multi-store commit."""
        name = validate_sql_identifier(name)
        try:
            with self._sync_lock:
                conn: sqlite3.Connection | None = None
                released_ok = False
                try:
                    conn = self._ensure_conn()
                    conn.execute(f"RELEASE {name};")
                    released_ok = True
                finally:
                    self._active_savepoints = max(0, self._active_savepoints - 1)
                    if released_ok and conn is not None and self._active_savepoints == 0 and conn.in_transaction:
                        try:
                            conn.commit()
                        except sqlite3.Error:
                            try:
                                conn.rollback()
                            except sqlite3.Error as rb_exc:
                                log_event("l2_semantic.kv_store", "WARNING", "release_savepoint rollback after commit failure: %s", rb_exc)
                            if name in self._savepoint_prev_hashes:
                                self._prev_hash = self._savepoint_prev_hashes.pop(name)
                            else:
                                try:
                                    _, self._prev_hash = self._audit_repo.get_last_entry(conn)
                                except sqlite3.Error as hash_exc:
                                    log_event("l2_semantic.kv_store", "WARNING", "release_savepoint prev_hash re-derive failed: %s", hash_exc)
                            raise
                    elif not released_ok and conn is not None and self._active_savepoints == 0 and conn.in_transaction:
                        try:
                            conn.rollback()
                        except sqlite3.Error as rb_exc:
                            log_event("l2_semantic.kv_store", "WARNING", "release_savepoint outer rollback failed: %s", rb_exc)
                    if released_ok:
                        self._savepoint_prev_hashes.pop(name, None)
                    elif name in self._savepoint_prev_hashes:
                        self._prev_hash = self._savepoint_prev_hashes.pop(name)
                    elif conn is not None:
                        try:
                            _, self._prev_hash = self._audit_repo.get_last_entry(conn)
                        except sqlite3.Error as hash_exc:
                            log_event("l2_semantic.kv_store", "WARNING", "release_savepoint prev_hash re-derive failed: %s", hash_exc)
        finally:
            try:
                self._saga_tx_lock.release()
            except RuntimeError as rel_exc:
                log_event("l2_semantic.kv_store", "WARNING", "release_savepoint _saga_tx_lock release skipped: %s", rel_exc)

    def get_latest_audit_hash(self) -> str:
        """Returns the current cryptographic tip hash of the SHA-256 audit log."""
        with self._sync_lock:
            conn = self._ensure_conn()
            _, prev_h = self._audit_repo.get_last_entry(conn)
            return prev_h

    get_last_hash_sync = get_latest_audit_hash

    def export_snapshot_arrow(self, *, include_inactive: bool = False, limit: int = 0) -> pa.Table:
        """Exports canonical ``KV_SNAPSHOT_ARROW_SCHEMA`` Arrow table of state_variables."""
        conn = self._get_read_conn()
        return export_kv_snapshot_arrow(conn, include_inactive=include_inactive, limit=limit)

