"""Canonical Strictly Read-Only DB Helpers for `scripts/atlas_ds/` (Zero Prod Writes).

Provides:
- `connect_sqlite_ro`: RFC-3986 `path.as_uri()?mode=ro` with `immutable=1` fallback on 0444/0555.
- `is_active_kv_record`: single canonical definition of an active durable KV record.
- `snapshot_ladybug_ro`: atomic temporary copy before `read_only=True` LadybugDB inspection.
"""

from __future__ import annotations

import contextlib
import re
import shutil
import sqlite3
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

_TRANSIENT_SUFFIXES: tuple[str, ...] = (".lock", ".tmp", ".partial")
_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_IMMUTABLE_FALLBACK_MARKERS: tuple[str, ...] = ("readonly", "attempt to write", "unable to open", "permission")
_BUSY_MARKERS: tuple[str, ...] = ("locked", "busy")


def resolve_vector_table(con: sqlite3.Connection) -> tuple[str, str, str | None, str | None] | None:
    """Inspects sqlite_master dynamically to support vector_records, vector_payloads, points, and embeddings."""
    tables = [
        str(r[0])
        for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        if r and r[0] and _IDENT_RE.match(str(r[0]))
    ]
    if not tables:
        return None

    preferred = ("vector_records", "vector_payloads", "points", "embeddings")
    ordered = [t for t in preferred if t in tables] + [t for t in tables if t not in preferred]
    for tbl in ordered:
        cols_raw = con.execute(f'PRAGMA table_info("{tbl}")').fetchall()
        cols = [str(c[1]) for c in cols_raw]
        col_set = set(cols)
        key_col = next((c for c in ("key", "record_key", "point_id", "id") if c in col_set), None)
        blob_col = next((c for c in ("vector", "embedding", "vec") if c in col_set), None)
        json_col = next((c for c in ("vector_json", "embedding_json", "payload") if c in col_set), None)
        if key_col is not None and (blob_col is not None or json_col is not None):
            return tbl, key_col, blob_col, json_col
    return None


@contextlib.contextmanager
def connect_sqlite_ro(
    db_path: Path | str,
    *,
    timeout: float = 2.0,
    retries: int = 3,
    retry_backoff_s: float = 0.05,
) -> Iterator[sqlite3.Connection]:
    """Open SQLite strictly read-only (`?mode=ro`); retry busy/locked without ignoring WAL, immutable=1 only on RO permission errors."""
    resolved = Path(db_path).expanduser().resolve()
    base_uri = resolved.as_uri()
    con: sqlite3.Connection | None = None
    attempts = max(1, int(retries))
    try:
        for attempt in range(attempts):
            try:
                con = sqlite3.connect(f"{base_uri}?mode=ro", uri=True, timeout=timeout)
                con.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchall()
                break
            except sqlite3.OperationalError as exc:
                if con is not None:
                    con.close()
                    con = None
                msg = str(exc).lower()
                if any(marker in msg for marker in _IMMUTABLE_FALLBACK_MARKERS):
                    con = sqlite3.connect(f"{base_uri}?mode=ro&immutable=1", uri=True, timeout=timeout)
                    con.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchall()
                    break
                if any(marker in msg for marker in _BUSY_MARKERS) and (attempt + 1) < attempts:
                    time.sleep(float(retry_backoff_s))
                    continue
                raise
        yield con  # type: ignore[misc]
    finally:
        if con is not None:
            con.close()


def is_active_kv_record(
    key: str | None,
    epistemic_status: str | None,
    metadata: dict[str, Any] | None = None,
) -> bool:
    """Single canonical active-KV predicate shared across `causal_sleep`, `topology`, and `cross_telemetry`."""
    key_s = str(key or "").strip()
    if not key_s or "watermark" in key_s.lower():
        return False

    meta = metadata if isinstance(metadata, dict) else {}
    status_s = str(epistemic_status or meta.get("epistemic_status") or "active").strip().lower()
    if status_s in ("superseded", "suspended", "deleted"):
        return False
    if str(meta.get("is_superseded", "")).strip().lower() in ("true", "1") or bool(meta.get("superseded")):
        return False
    return True


def _open_ladybug_module() -> Any:
    try:
        import ladybug as lb

        return lb
    except ImportError:
        import real_ladybug as lb

        return lb


@contextlib.contextmanager
def snapshot_ladybug_ro(ladybug_dir: Path | str) -> Iterator[tuple[Any, Any, Path]]:
    """Atomically snapshot a live LadybugDB directory into tmp before opening `read_only=True`."""
    src = Path(ladybug_dir).expanduser().resolve()
    lb = _open_ladybug_module()
    tmpdir = Path(tempfile.mkdtemp(prefix="atlas_ds_lb_"))
    snap = tmpdir / "ladybug_snap"
    db: Any = None
    conn: Any = None
    try:
        if src.is_dir():
            snap.mkdir(parents=True, exist_ok=True)
            for item in sorted(src.iterdir()):
                low = item.name.lower()
                if low.endswith(_TRANSIENT_SUFFIXES) or low.startswith("."):
                    continue
                target = snap / item.name
                if item.is_dir():
                    shutil.copytree(item, target, dirs_exist_ok=True)
                elif item.is_file():
                    shutil.copy2(item, target)
        elif src.is_file():
            snap = tmpdir / src.name
            shutil.copy2(src, snap)
        else:
            raise FileNotFoundError(f"LadybugDB path not found: {src}")

        db = lb.Database(str(snap), read_only=True)
        conn = lb.Connection(db)
        yield db, conn, snap
    finally:
        for handle in (conn, db):
            if handle is not None and hasattr(handle, "close"):
                try:
                    handle.close()
                except (RuntimeError, OSError):
                    pass
        shutil.rmtree(tmpdir, ignore_errors=True)


__all__ = ["connect_sqlite_ro", "is_active_kv_record", "resolve_vector_table", "snapshot_ladybug_ro"]
