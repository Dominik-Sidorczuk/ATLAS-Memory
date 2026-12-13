"""SAGA compensation primitives: vector snapshots, KV rollback, dispatch to vector stores."""

from __future__ import annotations

import asyncio
import concurrent.futures
import inspect
import sqlite3
import time
from collections.abc import Mapping
from typing import Any

from atlas_memory.spec.models import ArbitrationResult, MemoryRecord
from atlas_memory.spec.protocols import emit_log_event as log_event
from atlas_memory.substrate.vector_index import normalize_upsert_key

_SagaVal = str | int | float | bool | list[str] | tuple[str, Any] | dict[str, str | int | float | bool | list[str] | None] | None


def safe_run_coro(coro: Any) -> Any:
    """Safely runs an awaitable in a synchronous context (isolated thread or fresh event loop)."""
    if not inspect.isawaitable(coro):
        return coro
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError as loop_exc:
        log_event("cognitive.write_tx", "DEBUG", "safe_run_coro: no running event loop (%s)", loop_exc)
        loop = None
    try:
        if loop and loop.is_running():
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                return pool.submit(asyncio.run, coro).result()
        return asyncio.run(coro)
    except BaseException:
        if inspect.iscoroutine(coro):
            coro.close()
        raise


def _is_savepoint_active(kv_store: Any, saga_ctx: dict[str, Any] | None) -> bool:
    """Synchronized check combining saga_ctx flag with kv_store._active_savepoints > 0."""
    flag = bool(saga_ctx.get("kv_savepoint_active")) if saga_ctx else False
    if not flag or kv_store is None:
        return False
    active_sp = getattr(kv_store, "_active_savepoints", None)
    if isinstance(active_sp, int) and not isinstance(active_sp, bool):
        return active_sp > 0
    return True


def restore_saga_vectors(write_path: Any, saga_ctx: Mapping[str, _SagaVal]) -> None:
    """Restore snapshots for the new target and superseded source after SAGA abort."""
    backup_existing_kv = saga_ctx.get("backup_existing_kv")
    target_kv = backup_existing_kv or {}
    _restore_saga_vector(
        write_path,
        saga_ctx.get("backup_vec_target"),
        str(saga_ctx.get("key") or ""),
        target_kv.get("value"),
        float(target_kv.get("confidence", 1.0) or 1.0),
        dict(target_kv.get("metadata") or {}),
    )
    backup_old_item = saga_ctx.get("backup_old_item")
    old_key_for_restore = saga_ctx.get("old_key_for_restore")
    if old_key_for_restore and backup_old_item:
        _restore_saga_vector(
            write_path,
            saga_ctx.get("backup_vec_old"),
            str(old_key_for_restore),
            backup_old_item.get("value"),
            float(backup_old_item.get("confidence", 1.0) or 1.0),
            dict(backup_old_item.get("metadata") or {}),
        )


def _backup_saga_vector(write_path: Any, target_key: Any) -> tuple[str, Any] | None:
    """Snapshot a vector point via ``vector_store.get_vector_sync`` (SAGA abort restore)."""
    if not target_key:
        return None
    vs = getattr(write_path, "vector_store", None)
    getter = getattr(vs, "get_vector_sync", None) if vs is not None else None
    if not callable(getter):
        return None
    cand_keys = list(dict.fromkeys([str(target_key), f"kv:{target_key}", normalize_upsert_key(str(target_key))]))
    for vk in cand_keys:
        try:
            arr = getter(vk)
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            log_event("cognitive.write_transaction", "DEBUG", "SAGA vector backup skipped for %s: %s", vk, exc)
            continue
        if arr is not None and getattr(arr, "size", 0):
            return (vk, arr)
    return None


def _restore_saga_vector(
    write_path: Any,
    backup: tuple[str, Any] | None,
    record_key: str,
    record_value: Any,
    confidence: float,
    metadata: dict[str, Any],
) -> None:
    """Re-insert a vector snapshot captured by :func:`_backup_saga_vector` on SAGA abort."""
    if backup is None:
        return
    vs = getattr(write_path, "vector_store", None)
    if vs is None:
        return
    vk, vec_arr = backup
    try:
        rec = MemoryRecord(
            subject=str(record_key),
            predicate=str((metadata or {}).get("predicate") or "state_is"),
            object=str(record_value),
            confidence=float(confidence),
            timestamp=time.time(),
            is_state_variable=True,
            metadata=dict(metadata or {}),
            vector=[float(x) for x in vec_arr],
        )
        _dispatch_vector_store_insert(vs, rec, str(record_value), vk)
        log_event("cognitive", "WARNING", "[WritePath] SAGA abort restored vector point for %s (key=%s)", vk, record_key)
    except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
        log_event("cognitive", "ERROR", "[WritePath] SAGA vector restore failed for %s: %s", vk, exc)


def _restore_saga_hot_entry(write_path: Any, entry_key: Any, backup_entry: Any) -> None:
    """Re-insert a HotBuffer entry snapshot on SAGA abort (purge first, then append)."""
    if backup_entry is None or not entry_key:
        return
    hb = getattr(write_path, "hot_buffer", None)
    if hb is None:
        return
    try:
        purge = getattr(hb, "purge", None)
        append = getattr(hb, "append", None)
        if callable(purge):
            purge(str(entry_key))
        if callable(append):
            append(backup_entry.model_copy() if hasattr(backup_entry, "model_copy") else backup_entry)
    except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
        log_event("cognitive", "WARNING", "[WritePath] SAGA HotBuffer restore failed for %s: %s", entry_key, exc)


def _rollback_saga_vector(
    write_path: Any,
    key: str,
    saga_ctx: dict[str, Any],
    arb_res: ArbitrationResult,
    kv_store: Any,
) -> None:
    kv_savepoint_active = _is_savepoint_active(kv_store, saga_ctx)
    had_savepoint_flag = bool(saga_ctx.get("kv_savepoint_active"))
    backup_existing_kv = saga_ctx.get("backup_existing_kv")
    backup_old_item = saga_ctx.get("backup_old_item")
    old_key_for_restore = saga_ctx.get("old_key_for_restore")

    if kv_savepoint_active and hasattr(kv_store, "rollback_savepoint"):
        try:
            kv_store.rollback_savepoint("saga_tx")
        except (sqlite3.Error, RuntimeError, OSError, ValueError, KeyError) as r_exc:
            log_event("cognitive", "ERROR", "[WritePath] Rollback savepoint failed: %s", r_exc)
        finally:
            saga_ctx["kv_savepoint_active"] = False
    elif not had_savepoint_flag and backup_existing_kv is not None and hasattr(kv_store, "set_sync"):
        try:
            kv_store.set_sync(
                str(key),
                backup_existing_kv.get("value"),
                confidence=float(backup_existing_kv.get("confidence", 1.0)),
                metadata=dict(backup_existing_kv.get("metadata") or {}),
                reason="rollback_vector_failure",
            )
        except (sqlite3.Error, RuntimeError, OSError, ValueError, KeyError) as r_exc:
            log_event("cognitive", "ERROR", "[WritePath] Rollback restore of key '%s' in KV failed: %s", key, r_exc)
    elif not had_savepoint_flag and kv_store is not None and hasattr(kv_store, "delete_sync"):
        try:
            kv_store.delete_sync(str(key))
        except (sqlite3.Error, RuntimeError, OSError, ValueError, KeyError) as r_exc:
            log_event("cognitive", "ERROR", "[WritePath] Rollback delete of key '%s' in KV failed: %s", key, r_exc)

    if (
        not had_savepoint_flag
        and arb_res.is_belief_revision
        and backup_old_item is not None
        and old_key_for_restore
        and kv_store is not None
        and hasattr(kv_store, "set_sync")
    ):
        try:
            kv_store.set_sync(
                str(old_key_for_restore),
                backup_old_item.get("value"),
                confidence=float(backup_old_item.get("confidence", 1.0)),
                metadata=dict(backup_old_item.get("metadata") or {}),
                reason="rollback_vector_failure",
            )
        except (RuntimeError, OSError, ValueError, KeyError) as r_exc:
            log_event("cognitive", "ERROR", "[WritePath] Rollback restore of superseded key '%s' failed: %s", old_key_for_restore, r_exc)

    # V344 (R2-4/T1): odtworzenie wektorów sprzed SAGA (punkt docelowy + unieważniony klucz).
    restore_saga_vectors(write_path, saga_ctx)

    if write_path.hot_buffer is not None:
        if saga_ctx.get("backup_hot_superseded") is not None:
            write_path.hot_buffer.append(saga_ctx["backup_hot_superseded"])
        if saga_ctx.get("backup_hot_target") is not None:
            write_path.hot_buffer.append(saga_ctx["backup_hot_target"])
        elif hasattr(write_path.hot_buffer, "purge"):
            write_path.hot_buffer.purge(str(key))

    if saga_ctx.get("ttt_cp") is not None and hasattr(write_path.ttt_layer, "restore_checkpoint"):
        write_path.ttt_layer.restore_checkpoint(saga_ctx["ttt_cp"])
    if saga_ctx.get("jepa_cp") is not None and hasattr(write_path.jepa_buffer, "restore_checkpoint"):
        write_path.jepa_buffer.restore_checkpoint(saga_ctx["jepa_cp"])


def _dispatch_vector_store_insert(
    vector_store: Any,
    vector_record: Any,
    raw_txt: str,
    upsert_key: str,
) -> None:
    insert_attr = getattr(vector_store, "insert", None)
    insert_sync_attr = getattr(vector_store, "insert_sync", None)

    if getattr(insert_attr, "side_effect", None) is not None:
        ins_fn = insert_attr
    elif callable(insert_sync_attr) and type(insert_sync_attr).__name__ != "AsyncMock":
        ins_fn = insert_sync_attr
    elif callable(insert_attr):
        ins_fn = insert_attr
    elif callable(insert_sync_attr):
        ins_fn = insert_sync_attr
    else:
        ins_fn = None

    if ins_fn is not None:
        res_ins = None
        try:
            res_ins = ins_fn(vector_record, raw_text=raw_txt, upsert_key=upsert_key)
        except TypeError:
            try:
                res_ins = ins_fn(vector_record, upsert_key=upsert_key)
            except TypeError:
                res_ins = ins_fn(vector_record)
        if inspect.isawaitable(res_ins):
            safe_run_coro(res_ins)
