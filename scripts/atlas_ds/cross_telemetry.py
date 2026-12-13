"""Strictly Read-Only SOTA 2028 Cross-Telemetry (ATLAS <-> Mnemosyne) Analytics Engine.

Uses Polars, PyArrow, DuckDB, NumPy, SciPy, and Statsmodels without ever opening
SQLite databases in read-write mode or touching production `~/.hermes/` state.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import re
import sqlite3
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from scipy import stats as scipy_stats
from statsmodels.stats.multitest import multipletests

from .db_ro import connect_sqlite_ro, is_active_kv_record, resolve_vector_table
from .ring_diagnostics import SYSTEM_NON_VECTOR_PREFIXES
from .stats_core import _adaptive_block_len, _block_resample_matrix, _lag1_autocorr, cliffs_delta

KEY_PREFIX_BUCKETS: tuple[str, ...] = (
    "hermes:memory_md:",
    "hermes:user_md:",
    "hermes:",
    "mnemosyne:",
    "sop:",
    "sense:",
    "atlas:",
    "lesson:",
    "repo:",
    "branch:",
    "fact:",
    "module:",
)

HOT_PATH_SPANS: tuple[tuple[str, str, float], ...] = (
    ("onnx_q", "span_onnx_q_ms", 1.0),
    ("gather", "span_gather_ms", 1.0),
    ("bm25", "span_bm25_ms", 1.0),
    ("fuse", "span_fuse_ms", 1.0),
    ("gate", "span_gate_ms", 1.0),
    ("mcts", "span_mcts_ms", 1.0),
    ("knapsack", "span_knapsack_ms", 1.0),
)

_MAX_RAW_SAMPLES = 500


def _sf(val: Any, digits: int | None = 6) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return round(f, digits) if digits is not None else f


def _json_safe(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return _sf(obj, None)
    if isinstance(obj, np.ndarray):
        return [_json_safe(x) for x in obj.tolist()]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return str(obj)


@contextlib.contextmanager
def _open_sqlite_ro(db_path: Path):
    """Open SQLite strictly read-only (`mode=ro`, `immutable=1` fallback on 0444/0555 dirs)."""
    with connect_sqlite_ro(db_path) as conn:
        yield conn


_NON_WORD_SPACE_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)


def _normalize_text(text: Any) -> str:
    raw = str(text or "").strip().replace("\u0142", "l").replace("\u0141", "L")
    if not raw:
        return ""
    decomposed = unicodedata.normalize("NFKD", raw)
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    cleaned = _NON_WORD_SPACE_RE.sub(" ", stripped.lower())
    return " ".join(cleaned.split())


def _normalize_text_hash(text: Any) -> str:
    norm = _normalize_text(text)
    return hashlib.sha256(norm.encode("utf-8", errors="replace")).hexdigest() if norm else ""


def _decode_kv_text(raw_val: Any, *, _depth: int = 0) -> str:
    if raw_val is None:
        return ""
    raw_s = raw_val.decode("utf-8", errors="replace") if isinstance(raw_val, bytes) else str(raw_val)
    stripped = raw_s.strip()
    if _depth < 4 and stripped.startswith("{") and stripped.endswith("}"):
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict):
                for fld in ("object", "value", "content", "text"):
                    if obj.get(fld) is not None:
                        inner = _decode_kv_text(obj[fld], _depth=_depth + 1)
                        if inner:
                            return inner
                parts = [str(v) for k, v in obj.items() if v is not None and not str(k).startswith("_")]
                if parts:
                    return " ".join(parts)
        except (TypeError, ValueError):
            return stripped
    return stripped


def _key_prefix_bucket(key: str) -> str:
    for pref in KEY_PREFIX_BUCKETS:
        if key.startswith(pref):
            return pref
    return "other"


def audit_atlas_state_ro(atlas_db: Path, vec_db: Path | None = None) -> dict[str, Any]:
    """Read-only audit of `atlas.db` key prefixes, epistemic_status, and KV <-> USearch parity."""
    prefix_counts: dict[str, int] = {p: 0 for p in KEY_PREFIX_BUCKETS}
    prefix_counts["other"] = 0
    status_counts: dict[str, int] = {"active": 0, "NEEDS_REVERIFICATION": 0, "suspended": 0}
    errors: list[str] = []

    if not atlas_db.is_file():
        return {
            "available": False,
            "path": str(atlas_db),
            "reason": "missing_file",
            "prefix_distribution": prefix_counts,
            "epistemic_status_distribution": status_counts,
            "kv_vector_parity": {
                "available": False,
                "kv_total": 0,
                "kv_active": 0,
                "semantic_kv_active": 0,
                "system_non_vector_kv": 0,
                "vector_count": 0,
                "missing_in_vector": 0,
                "semantic_missing_in_vector": 0,
                "orphan_in_vector": 0,
                "parity_ratio": None,
                "semantic_parity_ratio": None,
                "raw_parity_ratio": None,
                "missing_in_vector_by_prefix": {},
            },
            "errors": errors,
        }

    all_kv_keys: set[str] = set()
    active_kv_keys: set[str] = set()
    total_kv = 0

    try:
        with _open_sqlite_ro(atlas_db) as conn:
            cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(state_variables)").fetchall()}
            if not cols:
                errors.append("state_variables table missing in atlas.db")
            else:
                has_status = "epistemic_status" in cols
                has_meta = "metadata" in cols
                sel = ["key"]
                if has_status:
                    sel.append("epistemic_status")
                if has_meta:
                    sel.append("metadata")
                for row in conn.execute(f"SELECT {', '.join(sel)} FROM state_variables"):
                    key = str(row[0] or "")
                    total_kv += 1
                    all_kv_keys.add(key)

                    matched_pref = False
                    for pref in KEY_PREFIX_BUCKETS:
                        if key.startswith(pref):
                            prefix_counts[pref] += 1
                            matched_pref = True
                            break
                    if not matched_pref:
                        prefix_counts["other"] += 1

                    idx = 1
                    ep_status = str(row[idx] or "active") if has_status else "active"
                    if has_status:
                        idx += 1
                    meta_dict: dict[str, Any] = {}
                    if has_meta and row[idx]:
                        try:
                            meta = json.loads(row[idx]) if isinstance(row[idx], str) else row[idx]
                            if isinstance(meta, dict):
                                meta_dict = meta
                        except (TypeError, ValueError) as exc:
                            errors.append(f"metadata json parse ({key}): {exc}")

                    status_counts[ep_status] = status_counts.get(ep_status, 0) + 1
                    if is_active_kv_record(key, ep_status, meta_dict):
                        active_kv_keys.add(key)
    except sqlite3.Error as exc:
        errors.append(f"atlas.db RO error: {type(exc).__name__}: {exc}")

    parity: dict[str, Any] = {
        "available": False,
        "kv_total": total_kv,
        "kv_active": len(active_kv_keys),
        "vector_count": 0,
        "missing_in_vector": len(active_kv_keys),
        "orphan_in_vector": 0,
        "parity_ratio": None,
    }
    if vec_db is not None and vec_db.is_file():
        try:
            with _open_sqlite_ro(vec_db) as vconn:
                resolved = resolve_vector_table(vconn)
                if resolved is not None:
                    tbl, key_col, _blob_col, _json_col = resolved
                    raw_vec_keys = {
                        str(r[0])
                        for r in vconn.execute(f'SELECT "{key_col}" FROM "{tbl}" WHERE "{key_col}" IS NOT NULL')
                    }
                    norm_vec_keys = {k[3:] if k.startswith("kv:") else k for k in raw_vec_keys}
                    norm_active = {k[3:] if k.startswith("kv:") else k for k in active_kv_keys}
                    norm_all = {k[3:] if k.startswith("kv:") else k for k in all_kv_keys}
                    matched = len(norm_active & norm_vec_keys)
                    missing_keys = norm_active - norm_vec_keys
                    missing = len(missing_keys)
                    orphans = len(norm_vec_keys - norm_all)
                    denom = max(1, len(norm_active))
                    raw_parity = round(matched / float(denom), 6) if norm_active else 1.0

                    system_active = {k for k in norm_active if k.startswith(SYSTEM_NON_VECTOR_PREFIXES)}
                    semantic_active = norm_active - system_active
                    sem_matched = len(semantic_active & norm_vec_keys)
                    sem_missing = len(semantic_active - norm_vec_keys)
                    sem_denom = max(1, len(semantic_active))
                    sem_parity = round(sem_matched / float(sem_denom), 6) if semantic_active else 1.0

                    missing_by_prefix: dict[str, int] = {}
                    for mk in missing_keys:
                        b = _key_prefix_bucket(mk)
                        missing_by_prefix[b] = missing_by_prefix.get(b, 0) + 1
                    missing_by_prefix = dict(
                        sorted(missing_by_prefix.items(), key=lambda kv: (-kv[1], kv[0]))
                    )

                    parity = {
                        "available": True,
                        "path": str(vec_db),
                        "table_name": tbl,
                        "kv_total": total_kv,
                        "kv_active": len(active_kv_keys),
                        "semantic_kv_active": len(semantic_active),
                        "system_non_vector_kv": len(system_active),
                        "vector_count": len(raw_vec_keys),
                        "matched_active": matched,
                        "semantic_matched_active": sem_matched,
                        "missing_in_vector": missing,
                        "semantic_missing_in_vector": sem_missing,
                        "orphan_in_vector": orphans,
                        "parity_ratio": sem_parity,
                        "semantic_parity_ratio": sem_parity,
                        "raw_parity_ratio": raw_parity,
                        "missing_in_vector_by_prefix": missing_by_prefix,
                    }
                else:
                    errors.append("no compatible vector table found in vec_db")
        except sqlite3.Error as exc:
            errors.append(f"vec_db RO error: {type(exc).__name__}: {exc}")

    return {
        "available": atlas_db.is_file() and not any("atlas.db RO error" in e for e in errors),
        "path": str(atlas_db),
        "total_kv": total_kv,
        "prefix_distribution": prefix_counts,
        "epistemic_status_distribution": status_counts,
        "kv_vector_parity": parity,
        "errors": errors,
    }


def audit_mnemosyne_ro(mnemosyne_db: Path | None) -> dict[str, Any]:
    """Read-only dynamic audit of `<HERMES_HOME>/mnemosyne/data/mnemosyne.db`."""
    if mnemosyne_db is None or not mnemosyne_db.is_file():
        return {
            "available": False,
            "path": str(mnemosyne_db) if mnemosyne_db else None,
            "reason": "missing_file",
            "table_counts": {},
            "canonical_counts": {"facts": 0, "gists": 0, "working_memory": 0, "episodes": 0},
            "skipped_virtual_tables": [],
            "errors": [],
        }

    table_counts: dict[str, int] = {}
    skipped_virtual: list[str] = []
    errors: list[str] = []

    try:
        with _open_sqlite_ro(mnemosyne_db) as conn:
            rows = conn.execute("SELECT name, sql FROM sqlite_master WHERE type='table' ORDER BY name").fetchall()
            for name, sql in rows:
                tname = str(name)
                sql_low = str(sql or "").lower()
                if "using vec0" in sql_low or tname.startswith("vec_"):
                    skipped_virtual.append(tname)
                    continue
                if tname.startswith("sqlite_"):
                    continue
                try:
                    cnt = int(conn.execute(f'SELECT COUNT(*) FROM "{tname}"').fetchone()[0])
                    table_counts[tname] = cnt
                except sqlite3.OperationalError as exc:
                    skipped_virtual.append(tname)
                    errors.append(f"table {tname}: {exc}")
    except sqlite3.Error as exc:
        errors.append(f"mnemosyne.db RO error: {type(exc).__name__}: {exc}")

    episodes_cnt = table_counts.get("episodes", table_counts.get("episodic_memory", 0))
    canonical = {
        "facts": table_counts.get("facts", 0),
        "gists": table_counts.get("gists", 0),
        "working_memory": table_counts.get("working_memory", 0),
        "episodes": episodes_cnt,
        "consolidated_facts": table_counts.get("consolidated_facts", 0),
        "canonical_facts": table_counts.get("canonical_facts", 0),
    }
    return {
        "available": bool(table_counts) or (mnemosyne_db.is_file() and not any("mnemosyne.db RO error" in e for e in errors)),
        "path": str(mnemosyne_db),
        "table_counts": table_counts,
        "canonical_counts": canonical,
        "total_records": sum(canonical.values()),
        "skipped_virtual_tables": skipped_virtual,
        "errors": errors,
    }


def _extract_mnemosyne_records_ro(mnemosyne_db: Path | None) -> tuple[list[tuple[str, str]], list[str]]:
    """Read `(key_or_id, content)` pairs from Mnemosyne core tables without modifying the DB."""
    if mnemosyne_db is None or not mnemosyne_db.is_file():
        return [], []
    records: list[tuple[str, str]] = []
    errors: list[str] = []
    candidate_tables = ("facts", "gists", "working_memory", "episodes", "episodic_memory", "consolidated_facts", "canonical_facts")
    try:
        with _open_sqlite_ro(mnemosyne_db) as conn:
            existing = {str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            for tname in candidate_tables:
                if tname not in existing:
                    continue
                cols = {str(r[1]) for r in conn.execute(f'PRAGMA table_info("{tname}")').fetchall()}
                id_col = "fact_id" if "fact_id" in cols else ("id" if "id" in cols else None)
                if {"subject", "predicate", "object"}.issubset(cols):
                    sel = f'{id_col + ", " if id_col else ""}subject, predicate, object'
                    for row in conn.execute(f'SELECT {sel} FROM "{tname}"'):
                        offset = 1 if id_col else 0
                        rid = str(row[0]) if id_col else f"{tname}:row"
                        txt = f"{row[offset]} {row[offset + 1]} {row[offset + 2]}"
                        records.append((f"mnemosyne:{tname}:{rid}", txt))
                elif "content" in cols:
                    sel = f'{id_col + ", " if id_col else ""}content'
                    for row in conn.execute(f'SELECT {sel} FROM "{tname}"'):
                        rid = str(row[0]) if id_col else f"{tname}:row"
                        txt = str(row[1] if id_col else row[0] or "")
                        records.append((f"mnemosyne:{tname}:{rid}", txt))
                elif "body" in cols:
                    sel = f'{id_col + ", " if id_col else ""}body'
                    for row in conn.execute(f'SELECT {sel} FROM "{tname}"'):
                        rid = str(row[0]) if id_col else f"{tname}:row"
                        txt = str(row[1] if id_col else row[0] or "")
                        records.append((f"mnemosyne:{tname}:{rid}", txt))
    except sqlite3.Error as exc:
        errors.append(f"extract mnemosyne records RO error: {type(exc).__name__}: {exc}")
    return records, errors


def audit_audit_db_ro(audit_db: Path | None, *, kv_total: int = 0) -> dict[str, Any]:
    """Read-only audit of `atlas_audit.db` (`state_audit_log` / `audit_log`)."""
    if audit_db is None or not Path(audit_db).is_file():
        return {
            "available": False,
            "path": str(audit_db) if audit_db else None,
            "reason": "missing_file",
            "table_name": None,
            "total_audit_rows": 0,
            "audit_kv_ratio": None,
            "top_overwritten_keys": [],
            "source_type_distribution": {},
            "hash_chain_rows": 0,
            "errors": [],
        }

    path_obj = Path(audit_db)
    errors: list[str] = []
    table_name: str | None = None
    total_rows = 0
    top_keys: list[dict[str, Any]] = []
    source_dist: dict[str, int] = {}
    hash_rows = 0

    try:
        with connect_sqlite_ro(path_obj) as conn:
            tables = {
                str(r[0])
                for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            }
            for cand in ("state_audit_log", "audit_log", "state_audit"):
                if cand in tables:
                    table_name = cand
                    break
            if table_name is None:
                errors.append("no audit table found in atlas_audit.db")
            else:
                cols = {str(r[1]) for r in conn.execute(f'PRAGMA table_info("{table_name}")').fetchall()}
                total_rows = int(conn.execute(f'SELECT COUNT(*) FROM "{table_name}"').fetchone()[0])
                if "key" in cols:
                    for key_raw, cnt_raw in conn.execute(
                        f'SELECT key, COUNT(*) AS cnt FROM "{table_name}" WHERE key IS NOT NULL '
                        "GROUP BY key ORDER BY cnt DESC, key ASC LIMIT 10"
                    ):
                        top_keys.append({"key": str(key_raw), "count": int(cnt_raw)})
                if "source_type" in cols:
                    for st_raw, cnt_raw in conn.execute(
                        f'SELECT COALESCE(source_type, "unknown"), COUNT(*) FROM "{table_name}" GROUP BY 1 ORDER BY 2 DESC'
                    ):
                        source_dist[str(st_raw)] = int(cnt_raw)
                hash_col = next((c for c in ("entry_hash", "hash", "sha256", "chain_hash") if c in cols), None)
                if hash_col:
                    hash_rows = int(
                        conn.execute(
                            f'SELECT COUNT(*) FROM "{table_name}" WHERE "{hash_col}" IS NOT NULL AND "{hash_col}" != ""'
                        ).fetchone()[0]
                    )
    except sqlite3.Error as exc:
        errors.append(f"atlas_audit.db RO error: {type(exc).__name__}: {exc}")

    ratio = round(total_rows / float(max(1, kv_total)), 6) if kv_total > 0 else None
    return {
        "available": path_obj.is_file() and table_name is not None and not errors,
        "path": str(path_obj),
        "table_name": table_name,
        "total_audit_rows": total_rows,
        "audit_kv_ratio": ratio,
        "top_overwritten_keys": top_keys,
        "source_type_distribution": source_dist,
        "hash_chain_rows": hash_rows,
        "errors": errors,
    }


def audit_trajectories_parquet_ro(atlas_dir: Path | None) -> dict[str, Any]:
    """Read-only inspection of `trajectories.parquet` including tensor geometry (`dead_dims`, eigenspectrum, condition number, sessions)."""
    if atlas_dir is None:
        return {
            "available": False,
            "path": None,
            "reason": "no_path",
            "row_count": 0,
            "fixed_shape_tensor_columns": [],
            "tensor_geometry": {},
            "errors": [],
        }
    base = Path(atlas_dir)
    candidates = (
        base / "trajectories.parquet",
        base / "telemetry" / "trajectories.parquet",
        base / "data" / "trajectories.parquet",
    )
    fp = next((c for c in candidates if c.is_file()), None)
    if fp is None:
        return {
            "available": False,
            "path": str(base / "trajectories.parquet"),
            "reason": "missing_file",
            "row_count": 0,
            "fixed_shape_tensor_columns": [],
            "tensor_geometry": {},
            "errors": [],
        }

    errors: list[str] = []
    row_count = 0
    num_cols = 0
    tensor_cols: list[dict[str, Any]] = []
    primary_geom: dict[str, Any] = {}
    try:
        pf = pq.ParquetFile(str(fp))
        row_count = int(pf.metadata.num_rows)
        schema = pf.schema_arrow
        num_cols = len(schema)
        schema_names = set(schema.names)
        tensor_fields = [f for f in schema if isinstance(f.type, pa.FixedShapeTensorType)]
        session_col = next((c for c in ("session_id", "cid") if c in schema_names), None)
        read_cols = [f.name for f in tensor_fields] + ([session_col] if session_col else [])
        tbl = pq.read_table(str(fp), columns=read_cols) if read_cols and row_count > 0 else None

        n_sessions: int | None = None
        if tbl is not None and session_col:
            sess_vals = {str(v) for v in tbl.column(session_col).to_pylist() if v is not None and str(v) != ""}
            n_sessions = len(sess_vals)

        for field in tensor_fields:
            col_info: dict[str, Any] = {
                "name": str(field.name),
                "value_type": str(field.type.value_type),
                "shape": [int(dim) for dim in field.type.shape],
            }
            if tbl is not None:
                col_arr = tbl.column(field.name)
                mats = [chunk.to_numpy_ndarray() for chunk in col_arr.chunks if len(chunk) > 0]
                if mats:
                    mat = np.concatenate(mats, axis=0).astype(np.float64, copy=False)
                    if mat.ndim == 1:
                        mat = mat[:, None]
                    elif mat.ndim > 2:
                        mat = mat.reshape(mat.shape[0], -1)
                    n_obs, n_dim = int(mat.shape[0]), int(mat.shape[1])
                    stds = np.std(mat, axis=0, ddof=0) if n_obs > 0 else np.zeros(n_dim)
                    dead_dims = int(np.sum(stds <= 1e-12))
                    top5_eigs: list[float] = []
                    cond_num: float | None = None
                    if n_obs >= 2 and n_dim >= 1:
                        xc = mat - np.mean(mat, axis=0, keepdims=True)
                        sv = np.linalg.svd(xc, full_matrices=False, compute_uv=False)
                        eigs = (sv ** 2) / float(n_obs - 1)
                        top5_eigs = [round(float(v), 8) for v in eigs[:5]]
                        if eigs.size > 0 and eigs[-1] > 1e-12 and dead_dims == 0:
                            cond_num = round(float(eigs[0] / eigs[-1]), 4)
                    geom = {
                        "column": str(field.name),
                        "shape": [n_obs, n_dim],
                        "dead_dims": dead_dims,
                        "top5_eigenvalues": top5_eigs,
                        "condition_number": cond_num,
                        "n_sessions": n_sessions,
                    }
                    col_info["tensor_shape"] = [n_obs, n_dim]
                    col_info["dead_dims"] = dead_dims
                    col_info["top5_eigenvalues"] = top5_eigs
                    col_info["condition_number"] = cond_num
                    col_info["n_sessions"] = n_sessions
                    if not primary_geom:
                        primary_geom = geom
            tensor_cols.append(col_info)
    except (pa.ArrowInvalid, OSError, ValueError, RuntimeError) as exc:
        errors.append(f"trajectories.parquet RO error: {type(exc).__name__}: {exc}")

    return {
        "available": not errors,
        "path": str(fp),
        "row_count": row_count,
        "num_columns": num_cols,
        "fixed_shape_tensor_columns": tensor_cols,
        "tensor_geometry": primary_geom,
        "errors": errors,
    }


def audit_cross_overlap_ro(atlas_db: Path, mnemosyne_db: Path | None) -> dict[str, Any]:
    """Compare normalized content hashes & IDs between `atlas.db` and `mnemosyne.db`."""
    errors: list[str] = []
    atlas_mnem_keys: set[str] = set()
    atlas_mnem_ids: set[str] = set()
    atlas_mnem_hashes: set[str] = set()
    atlas_hashes_count: dict[str, int] = {}

    if atlas_db.is_file():
        try:
            with connect_sqlite_ro(atlas_db) as conn:
                cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(state_variables)").fetchall()}
                if {"key", "value"}.issubset(cols):
                    sel = ["key", "value"]
                    if "metadata" in cols:
                        sel.append("metadata")
                    if "epistemic_status" in cols:
                        sel.append("epistemic_status")
                    for row in conn.execute(f"SELECT {', '.join(sel)} FROM state_variables"):
                        k_str = str(row[0] or "")
                        val = row[1]
                        meta_raw = row[2] if "metadata" in sel else None
                        meta_dict: dict[str, Any] = {}
                        if meta_raw:
                            try:
                                parsed = json.loads(meta_raw) if isinstance(meta_raw, str) else meta_raw
                                if isinstance(parsed, dict):
                                    meta_dict = parsed
                            except (TypeError, ValueError):
                                meta_dict = {}
                        txt = _decode_kv_text(val)
                        h = _normalize_text_hash(txt)
                        if h:
                            atlas_hashes_count[h] = atlas_hashes_count.get(h, 0) + 1
                        origin = str(meta_dict.get("origin") or "")
                        if k_str.startswith("mnemosyne:") or origin.startswith("mnemosyne"):
                            atlas_mnem_keys.add(k_str)
                            for id_fld in ("mnemosyne_id", "gist_id", "fact_id", "id"):
                                if meta_dict.get(id_fld):
                                    atlas_mnem_ids.add(str(meta_dict[id_fld]))
                            tail = k_str.rsplit(":", 1)[-1]
                            if tail:
                                atlas_mnem_ids.add(tail)
                            if h:
                                atlas_mnem_hashes.add(h)
        except sqlite3.Error as exc:
            errors.append(f"atlas overlap RO error: {type(exc).__name__}: {exc}")

    atlas_all_hashes = set(atlas_hashes_count.keys())
    mnem_records, m_errs = _extract_mnemosyne_records_ro(mnemosyne_db)
    errors.extend(m_errs)

    mnem_hashes: dict[str, int] = {}
    mnem_keys: set[str] = set()
    id_matched = 0
    for mk, mtxt in mnem_records:
        mnem_keys.add(mk)
        rid = mk.rsplit(":", 1)[-1]
        h = _normalize_text_hash(mtxt)
        if h:
            mnem_hashes[h] = mnem_hashes.get(h, 0) + 1
        if (mk in atlas_mnem_keys) or (rid and rid in atlas_mnem_ids) or (h and h in atlas_all_hashes):
            id_matched += 1

    mnem_unique_hashes = set(mnem_hashes.keys())
    exact_overlap_any = len(atlas_all_hashes & mnem_unique_hashes)
    exact_overlap_mnem_ns = len(atlas_mnem_hashes & mnem_unique_hashes)
    key_overlap = len(atlas_mnem_keys & mnem_keys)
    internal_mnem_dups = sum(max(0, c - 1) for c in mnem_hashes.values())
    atlas_internal_dups = sum(max(0, c - 1) for c in atlas_hashes_count.values())
    unsynced_in_atlas = max(0, len(mnem_records) - id_matched) if mnem_records else 0
    denom = max(1, len(mnem_records))

    return {
        "available": atlas_db.is_file() or (mnemosyne_db is not None and mnemosyne_db.is_file()),
        "atlas_mnemosyne_keys": len(atlas_mnem_keys),
        "mnemosyne_total_records": len(mnem_records),
        "mnemosyne_unique_content_hashes": len(mnem_unique_hashes),
        "exact_content_overlap": exact_overlap_any,
        "synced_content_matches": exact_overlap_any,
        "mnemosyne_namespace_content_overlap": exact_overlap_mnem_ns,
        "id_or_hash_matched_records": id_matched,
        "key_overlap": key_overlap,
        "unsynced_in_atlas": unsynced_in_atlas,
        "internal_mnemosyne_duplicates": internal_mnem_dups,
        "atlas_internal_duplicates": atlas_internal_dups,
        "redundant_duplicate_count": int(internal_mnem_dups + atlas_internal_dups),
        "cross_store_overlap_ratio": round(id_matched / float(denom), 6) if mnem_records else 0.0,
        "errors": errors,
    }


def _group_recall_stats(rows: list[tuple[float, float, float, float, float]]) -> dict[str, Any]:
    if not rows:
        return {
            "count": 0,
            "mean_top_score": None,
            "mean_span_gather_ms": None,
            "mean_span_bm25_ms": None,
            "mean_latency_ms": None,
            "success_rate": None,
        }
    arr = np.asarray(rows, dtype=np.float64)
    return {
        "count": int(arr.shape[0]),
        "mean_top_score": _sf(np.nanmean(arr[:, 0]), 6),
        "mean_span_gather_ms": _sf(np.nanmean(arr[:, 1]), 6),
        "mean_span_bm25_ms": _sf(np.nanmean(arr[:, 2]), 6),
        "mean_latency_ms": _sf(np.nanmean(arr[:, 3]), 6),
        "success_rate": _sf(np.nanmean(arr[:, 4]), 6),
    }


def compute_cross_attribution(tables: dict[str, pl.DataFrame]) -> dict[str, Any]:
    """Compute DuckDB-powered channel attribution and Mnemosyne vs ATLAS recall comparison."""
    rec = tables.get("ops_recall", pl.DataFrame())
    ops_rpc = tables.get("ops_rpc", pl.DataFrame())
    mod_ev = tables.get("module_events", pl.DataFrame())

    channel_totals = {"kv": 0, "vec": 0, "graph": 0, "hot": 0, "mnemosyne": 0}
    if rec.height == 0:
        return {
            "total_recalls": 0,
            "channel_candidate_totals": channel_totals,
            "channel_shares": {k: 0.0 for k in channel_totals},
            "mnemosyne_assisted": _group_recall_stats([]),
            "atlas_native": _group_recall_stats([]),
            "mnemosyne_recall_share": 0.0,
        }

    # Build DuckDB query over Arrow zero-copy tables for channel totals and Mnemosyne attribution.
    with contextlib.closing(duckdb.connect(":memory:")) as con:
        con.register("ops_recall_tbl", rec.to_arrow())
        cols = set(rec.columns)
        mnem_cids: set[str] = set()
        feedback_by_cid: dict[str, float] = {}

        if ops_rpc.height > 0 and "cid" in ops_rpc.columns:
            con.register("ops_rpc_tbl", ops_rpc.to_arrow())
            rpc_cols = set(ops_rpc.columns)
            if {"method", "subsystem"}.intersection(rpc_cols):
                m_expr = "lower(coalesce(cast(method as varchar), ''))" if "method" in rpc_cols else "''"
                s_expr = "lower(coalesce(cast(subsystem as varchar), ''))" if "subsystem" in rpc_cols else "''"
                for (cid_v,) in con.execute(
                    f"SELECT DISTINCT cast(cid as varchar) FROM ops_rpc_tbl WHERE {m_expr} LIKE '%mnemosyne%' OR {s_expr} LIKE '%mnemosyne%'"
                ).fetchall():
                    if cid_v:
                        mnem_cids.add(str(cid_v))
            if {"method", "outcome"}.issubset(rpc_cols):
                st_sel = "lower(coalesce(cast(status as varchar), ''))" if "status" in rpc_cols else "''"
                for cid_v, out_v, st_v in con.execute(
                    f"SELECT cast(cid as varchar), cast(outcome as double), {st_sel} FROM ops_rpc_tbl "
                    "WHERE lower(coalesce(cast(method as varchar), '')) IN ('task_feedback', 'record_action_outcome')"
                ).fetchall():
                    if cid_v and out_v is not None:
                        if str(st_v or "").strip().lower() == "error" or int(float(out_v)) == 8:
                            continue
                        feedback_by_cid[str(cid_v)] = 1.0 if float(out_v) in (1.0, 2.0) else 0.0

        if mod_ev.height > 0 and {"cid", "detail"}.issubset(set(mod_ev.columns)):
            con.register("mod_ev_tbl", mod_ev.to_arrow())
            for (cid_v,) in con.execute(
                "SELECT DISTINCT cast(cid as varchar) FROM mod_ev_tbl WHERE lower(coalesce(cast(detail as varchar), '')) LIKE '%mnemosyne%'"
            ).fetchall():
                if cid_v:
                    mnem_cids.add(str(cid_v))

        sum_sql = ", ".join(
            f"coalesce(sum(cast({c} as bigint)), 0)" if c in cols else "0"
            for c in ("ch_kv", "ch_vec", "ch_graph", "ch_hot", "ch_mnemosyne")
        )
        sums = con.execute(f"SELECT {sum_sql} FROM ops_recall_tbl").fetchone()
        channel_totals = {
            "kv": int(sums[0]),
            "vec": int(sums[1]),
            "graph": int(sums[2]),
            "hot": int(sums[3]),
            "mnemosyne": int(sums[4]),
        }
        total_cand = max(1, sum(channel_totals.values()))
        channel_shares = {k: round(v / float(total_cand), 6) for k, v in channel_totals.items()}

        text_hint_cols = [c for c in ("gate_reason", "winner_keys", "top_key", "winners", "winners_preview") if c in cols]
        mnem_pred_parts: list[str] = []
        if "ch_mnemosyne" in cols:
            mnem_pred_parts.append("coalesce(cast(ch_mnemosyne as double), 0) > 0")
        for hc in text_hint_cols:
            mnem_pred_parts.append(f"lower(coalesce(cast({hc} as varchar), '')) LIKE '%mnemosyne%'")
        mnem_sql_cond = " OR ".join(mnem_pred_parts) if mnem_pred_parts else "FALSE"

        cid_expr = "coalesce(cast(cid as varchar), '')" if "cid" in cols else "''"
        top_expr = "cast(gate_top_score as double)" if "gate_top_score" in cols else "NULL"
        gat_expr = "cast(span_gather_ms as double)" if "span_gather_ms" in cols else "NULL"
        bm_expr = "cast(span_bm25_ms as double)" if "span_bm25_ms" in cols else "NULL"
        lat_expr = "cast(latency_ms as double)" if "latency_ms" in cols else "NULL"
        out_expr = "cast(outcome as double)" if "outcome" in cols else "NULL"

        q = (
            f"SELECT {cid_expr}, ({mnem_sql_cond}) AS is_mnem_row, "
            f"{top_expr}, {gat_expr}, {bm_expr}, {lat_expr}, {out_expr} FROM ops_recall_tbl"
        )
        mnem_rows: list[tuple[float, float, float, float, float]] = []
        atlas_rows: list[tuple[float, float, float, float, float]] = []
        for cid_v, is_mnem_row, top_s, gat_ms, bm_ms, lat_ms, out_v in con.execute(q).fetchall():
            is_mnem = bool(is_mnem_row) or (cid_v in mnem_cids)
            if cid_v in feedback_by_cid:
                succ = feedback_by_cid[cid_v]
            elif out_v is not None:
                succ = 1.0 if int(out_v) == 2 else 0.0
            else:
                succ = float("nan")
            tup = (
                float(top_s) if top_s is not None else float("nan"),
                float(gat_ms) if gat_ms is not None else float("nan"),
                float(bm_ms) if bm_ms is not None else float("nan"),
                float(lat_ms) if lat_ms is not None else float("nan"),
                succ,
            )
            if is_mnem:
                mnem_rows.append(tup)
            else:
                atlas_rows.append(tup)

    total_rec = len(mnem_rows) + len(atlas_rows)
    return {
        "total_recalls": total_rec,
        "channel_candidate_totals": channel_totals,
        "channel_shares": channel_shares,
        "mnemosyne_assisted": _group_recall_stats(mnem_rows),
        "atlas_native": _group_recall_stats(atlas_rows),
        "mnemosyne_recall_share": round(len(mnem_rows) / float(max(1, total_rec)), 6) if total_rec else 0.0,
    }


def _bootstrap_quantiles(arr: np.ndarray, *, n_boot: int = 1000, seed: int = 42) -> dict[str, Any]:
    """Compute deterministic bootstrap 95% CIs (circular block bootstrap when autocorrelated rho1 > 0.3)."""
    clean = arr[np.isfinite(arr)]
    if clean.size == 0:
        return {
            "n": 0,
            "mean": None,
            "p50": None,
            "p90": None,
            "p95": None,
            "p99": None,
            "iqr": None,
            "bootstrap_mode": "empty",
            "block_len": 1,
            "lag1_acf": 0.0,
            "ci_95": {},
        }
    q25, q50, q75, q90, q95, q99 = np.percentile(clean, [25.0, 50.0, 75.0, 90.0, 95.0, 99.0])
    iqr_val = float(q75 - q25)

    rng = np.random.default_rng(seed)
    n = clean.size
    rho1 = float(_lag1_autocorr(clean)) if n >= 2 else 0.0
    use_block = n >= 20 and rho1 > 0.3
    b_len = _adaptive_block_len(n, rho1, None) if use_block else 1
    boot_mode = "block" if use_block and b_len > 1 else "iid"

    boot_p50 = np.empty(n_boot, dtype=np.float64)
    boot_p90 = np.empty(n_boot, dtype=np.float64)
    boot_p95 = np.empty(n_boot, dtype=np.float64)
    boot_p99 = np.empty(n_boot, dtype=np.float64)
    boot_iqr = np.empty(n_boot, dtype=np.float64)
    # Chunked vectorized sampling keeps memory bounded even on large series.
    chunk = 250
    for start in range(0, n_boot, chunk):
        m = min(chunk, n_boot - start)
        if boot_mode == "block":
            samp = _block_resample_matrix(clean, b_len=b_len, n_boot=m, rng=rng, circular=True)
        else:
            idx = rng.integers(0, n, size=(m, n))
            samp = clean[idx]
        pcts = np.percentile(samp, [25.0, 50.0, 75.0, 90.0, 95.0, 99.0], axis=1)
        boot_p50[start : start + m] = pcts[1]
        boot_p90[start : start + m] = pcts[3]
        boot_p95[start : start + m] = pcts[4]
        boot_p99[start : start + m] = pcts[5]
        boot_iqr[start : start + m] = pcts[2] - pcts[0]

    def _ci(b: np.ndarray) -> list[float]:
        lo, hi = np.percentile(b, [2.5, 97.5])
        return [round(float(lo), 6), round(float(hi), 6)]

    return {
        "n": int(n),
        "mean": round(float(np.mean(clean)), 6),
        "p50": round(float(q50), 6),
        "p90": round(float(q90), 6),
        "p95": round(float(q95), 6),
        "p99": round(float(q99), 6),
        "iqr": round(iqr_val, 6),
        "bootstrap_mode": boot_mode,
        "block_len": int(b_len),
        "lag1_acf": round(rho1, 6),
        "ci_95": {
            "p50": _ci(boot_p50),
            "p90": _ci(boot_p90),
            "p95": _ci(boot_p95),
            "p99": _ci(boot_p99),
            "iqr": _ci(boot_iqr),
        },
    }


def _col_np(df: pl.DataFrame, col: str) -> np.ndarray:
    if df.height == 0 or col not in df.columns:
        return np.empty(0, dtype=np.float64)
    arr = df.get_column(col).cast(pl.Float64, strict=False).to_numpy()
    return arr[np.isfinite(arr)]


def _extract_op_latencies(tables: dict[str, pl.DataFrame]) -> dict[str, np.ndarray]:
    rec = tables.get("ops_recall", pl.DataFrame())
    wr = tables.get("ops_write", pl.DataFrame())
    slp = tables.get("ops_sleep", pl.DataFrame())
    sys2 = tables.get("ops_system2", pl.DataFrame())

    recall_arr = _col_np(rec, "latency_ms")
    if wr.height > 0 and "event_kind" in wr.columns and "latency_ms" in wr.columns:
        rem_df = wr.filter(pl.col("event_kind") == 2)
        remember_arr = _col_np(rem_df if rem_df.height > 0 else wr, "latency_ms")
    else:
        remember_arr = _col_np(wr, "latency_ms")

    wi_sys2 = _col_np(sys2, "what_if_latency_ms")
    wi_sys2 = wi_sys2[wi_sys2 > 0]
    if wi_sys2.size == 0:
        wi_sys2 = _col_np(sys2, "latency_ms")
    if wi_sys2.size == 0:
        wi_rec = _col_np(rec, "what_if_latency_ms")
        wi_sys2 = wi_rec[wi_rec > 0]

    sleep_arr = _col_np(slp, "latency_ms")
    return {
        "recall": recall_arr,
        "remember": remember_arr,
        "what_if": wi_sys2,
        "sleep": sleep_arr,
    }


def compute_latency_bootstrap(tables: dict[str, pl.DataFrame], *, n_boot: int = 1000, seed: int = 42) -> dict[str, Any]:
    series = _extract_op_latencies(tables)
    return {op: _bootstrap_quantiles(arr, n_boot=n_boot, seed=seed + idx) for idx, (op, arr) in enumerate(series.items())}


def compute_span_breakdown(ops_recall: pl.DataFrame) -> dict[str, Any]:
    """Compute hot-path span distribution and automatically identify bottleneck_span."""
    spans: dict[str, Any] = {}
    mean_total = 0.0
    for name, col, scale in HOT_PATH_SPANS:
        arr = _col_np(ops_recall, col) * scale
        if arr.size == 0 and name == "mcts":
            arr = _col_np(ops_recall, "mcts_latency_us") / 1000.0
        if arr.size == 0:
            spans[name] = {"n": 0, "mean_ms": 0.0, "p95_ms": 0.0, "share_pct": 0.0}
        else:
            m = float(np.mean(arr))
            p95 = float(np.percentile(arr, 95.0))
            mean_total += m
            spans[name] = {"n": int(arr.size), "mean_ms": round(m, 6), "p95_ms": round(p95, 6), "share_pct": 0.0}

    bottleneck_span: str | None = None
    best_mean = -1.0
    for name, st in spans.items():
        if st["n"] > 0:
            st["share_pct"] = round(100.0 * float(st["mean_ms"]) / max(1e-9, mean_total), 2) if mean_total > 0 else 0.0
            if float(st["mean_ms"]) > best_mean:
                best_mean = float(st["mean_ms"])
                bottleneck_span = name

    return {
        "spans": spans,
        "mean_sum_ms": round(mean_total, 6),
        "bottleneck_span": bottleneck_span,
    }


def _series_trend(arr: np.ndarray) -> dict[str, Any]:
    clean = arr[np.isfinite(arr)]
    if clean.size == 0:
        return {"n": 0, "mean": None, "last": None, "slope": None}
    slope = 0.0
    if clean.size >= 2:
        x = np.arange(clean.size, dtype=np.float64)
        xc = x - np.mean(x)
        denom = float(np.dot(xc, xc))
        if denom > 0.0:
            slope = float(np.dot(xc, clean - np.mean(clean)) / denom)
    return {
        "n": int(clean.size),
        "mean": round(float(np.mean(clean)), 6),
        "last": round(float(clean[-1]), 6),
        "slope": round(slope, 8),
    }


def compute_calibration_and_homeostasis(tables: dict[str, pl.DataFrame]) -> dict[str, Any]:
    rec = tables.get("ops_recall", pl.DataFrame())
    st = tables.get("state_ticks", pl.DataFrame())
    slp = tables.get("ops_sleep", pl.DataFrame())

    brier: float | None = None
    ece: float | None = None
    rel_bins: list[dict[str, Any]] = []
    n_cal = 0
    adverse_rate: float | None = None

    if rec.height > 0 and "gate_top_score" in rec.columns and "outcome" in rec.columns:
        preds = rec.get_column("gate_top_score").cast(pl.Float64, strict=False).to_numpy()
        outs = rec.get_column("outcome").cast(pl.Int64, strict=False).to_numpy()
        mask = np.isfinite(preds) & np.isfinite(outs)
        preds = np.clip(preds[mask], 0.0, 1.0)
        outs = outs[mask]
        n_cal = int(preds.size)
        if n_cal > 0:
            y_bin = (outs == 2).astype(np.float64)
            brier = round(float(np.mean((preds - y_bin) ** 2)), 6)
            edges = np.linspace(0.0, 1.0, 11)
            ece_sum = 0.0
            for i in range(10):
                lo, hi = float(edges[i]), float(edges[i + 1])
                if i < 9:
                    in_bin = (preds >= lo) & (preds < hi)
                else:
                    in_bin = (preds >= lo) & (preds <= hi)
                cnt = int(np.sum(in_bin))
                if cnt > 0:
                    m_pred = float(np.mean(preds[in_bin]))
                    acc = float(np.mean(y_bin[in_bin]))
                    ece_sum += (cnt / float(n_cal)) * abs(acc - m_pred)
                    rel_bins.append(
                        {
                            "bin_lower": round(lo, 2),
                            "bin_upper": round(hi, 2),
                            "count": cnt,
                            "mean_pred": round(m_pred, 6),
                            "empirical_acc": round(acc, 6),
                        }
                    )
            ece = round(ece_sum, 6)
            adverse_rate = round(float(np.mean(outs == 3)), 6)

    if rec.height > 0 and "adverse" in rec.columns:
        adv_arr = _col_np(rec, "adverse")
        if adv_arr.size > 0:
            adverse_rate = round(float(np.mean(adv_arr > 0)), 6)

    f_arr = _col_np(st, "free_energy_nats")
    if f_arr.size == 0:
        f_arr = _col_np(st, "free_energy_F")
    jepa_arr = _col_np(st, "jepa_divergence")
    if jepa_arr.size == 0:
        jepa_arr = _col_np(st, "jepa_cosine_dist")
    ttt_arr = _col_np(st, "ttt_step_energy")
    gate_thr_arr = _col_np(rec, "gate_threshold")

    def _sum_int(df: pl.DataFrame, col: str) -> int:
        if df.height == 0 or col not in df.columns:
            return 0
        arr = _col_np(df, col)
        return int(np.sum(arr)) if arr.size > 0 else 0

    sleep_yield = {
        "cycles": int(slp.height),
        "records_analyzed": _sum_int(slp, "records_analyzed"),
        "records_consolidated": _sum_int(slp, "records_consolidated"),
        "sops_newly_baked": _sum_int(slp, "sops_newly_baked"),
        "notears_edges_discovered": _sum_int(slp, "notears_edges"),
    }

    return {
        "calibration": {
            "n": n_cal,
            "brier_score": brier,
            "ece": ece,
            "reliability_bins": rel_bins,
        },
        "homeostasis": {
            "free_energy_F": _series_trend(f_arr),
            "jepa_divergence": _series_trend(jepa_arr),
            "ttt_step_energy": _series_trend(ttt_arr),
            "gate_thr": _series_trend(gate_thr_arr),
            "adverse_rate": adverse_rate,
        },
        "sleep_yield": sleep_yield,
    }


def _downsample(arr: np.ndarray, limit: int = _MAX_RAW_SAMPLES) -> list[float]:
    clean = arr[np.isfinite(arr)]
    if clean.size == 0:
        return []
    if clean.size > limit:
        idx = np.linspace(0, clean.size - 1, limit, dtype=int)
        clean = clean[idx]
    return [round(float(x), 6) for x in clean]


def _cliff_magnitude(d: float) -> str:
    ad = abs(d)
    if ad < 0.147:
        return "negligible"
    if ad < 0.33:
        return "small"
    if ad < 0.474:
        return "medium"
    return "large"


def diff_cross_telemetry_reports(report_a: dict[str, Any], report_b: dict[str, Any]) -> dict[str, Any]:
    """Compare two reports/contracts via Mann-Whitney U, Cliff's delta, and Benjamini-Hochberg FDR."""
    ct_a = report_a.get("cross_telemetry") if "cross_telemetry" in report_a else report_a
    ct_b = report_b.get("cross_telemetry") if "cross_telemetry" in report_b else report_b
    raw_a = (ct_a or {}).get("raw_samples") or {}
    raw_b = (ct_b or {}).get("raw_samples") or {}

    metric_specs = (
        ("recall_latency_ms", "lower_better"),
        ("remember_latency_ms", "lower_better"),
        ("what_if_latency_ms", "lower_better"),
        ("sleep_latency_ms", "lower_better"),
        ("top_score", "higher_better"),
        ("free_energy_F", "lower_better"),
        ("jepa_divergence", "lower_better"),
        ("ttt_step_energy", "lower_better"),
        ("gate_thr", "neutral"),
    )

    prelim: list[tuple[str, str, np.ndarray, np.ndarray, float, float, float]] = []
    skipped: dict[str, dict[str, Any]] = {}
    for key, direction in metric_specs:
        arr_a = np.asarray(raw_a.get(key) or [], dtype=np.float64)
        arr_b = np.asarray(raw_b.get(key) or [], dtype=np.float64)
        arr_a = arr_a[np.isfinite(arr_a)]
        arr_b = arr_b[np.isfinite(arr_b)]
        if arr_a.size < 2 or arr_b.size < 2:
            skipped[key] = {
                "direction": direction,
                "n_a": int(arr_a.size),
                "n_b": int(arr_b.size),
                "status": "insufficient_samples",
            }
            continue
        u_res = scipy_stats.mannwhitneyu(arr_a, arr_b, alternative="two-sided")
        pval = float(u_res.pvalue)
        cd = float(cliffs_delta(arr_b, arr_a))
        prelim.append((key, direction, arr_a, arr_b, float(u_res.statistic), pval, cd))

    metrics_out: dict[str, Any] = dict(skipped)
    if prelim:
        pvals = [item[5] for item in prelim]
        rej, pvals_fdr, _, _ = multipletests(pvals, alpha=0.05, method="fdr_bh")
        for idx, (key, direction, arr_a, arr_b, u_stat, pval, cd) in enumerate(prelim):
            med_a = float(np.median(arr_a))
            med_b = float(np.median(arr_b))
            delta_med = med_b - med_a
            sig = bool(rej[idx])
            if sig and direction == "lower_better":
                verdict = "IMPROVED" if delta_med < 0 else "REGRESSION"
            elif sig and direction == "higher_better":
                verdict = "IMPROVED" if delta_med > 0 else "REGRESSION"
            else:
                verdict = "NEUTRAL"
            metrics_out[key] = {
                "direction": direction,
                "n_a": int(arr_a.size),
                "n_b": int(arr_b.size),
                "median_a": round(med_a, 6),
                "median_b": round(med_b, 6),
                "delta_median": round(delta_med, 6),
                "mannwhitney_u": round(u_stat, 4),
                "p_value": round(pval, 8),
                "p_value_fdr": round(float(pvals_fdr[idx]), 8),
                "significant_fdr": sig,
                "cliffs_delta": round(cd, 6),
                "effect_magnitude": _cliff_magnitude(cd),
                "verdict": verdict,
            }

    return _json_safe(
        {
            "fdr_method": "benjamini_hochberg",
            "alpha": 0.05,
            "tested_metrics": len(prelim),
            "metrics": metrics_out,
        }
    )


def build_cross_telemetry_report(
    bundle: Any,
    *,
    atlas_db: Path,
    vec_db: Path | None = None,
    mnemosyne_db: Path | None = None,
    audit_db: Path | None = None,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Assemble full Read-Only Cross-Telemetry ATLAS <-> Mnemosyne Data Science report."""
    tables: dict[str, pl.DataFrame] = {}
    for name in ("state_ticks", "ops_recall", "ops_write", "ops_sleep", "ops_system2", "ops_rpc", "module_events"):
        df = bundle.get(name) if isinstance(bundle, dict) else getattr(bundle, name, None)
        tables[name] = df if isinstance(df, pl.DataFrame) else pl.DataFrame()

    table_counts = {k: int(v.height) for k, v in tables.items()}
    total_rows = sum(table_counts.values())
    data_status = "empty_window" if total_rows == 0 else "populated"

    atlas_state = audit_atlas_state_ro(atlas_db, vec_db)
    resolved_audit_db = audit_db if audit_db is not None else (Path(atlas_db).parent / "atlas_audit.db")
    audit_state = audit_audit_db_ro(resolved_audit_db, kv_total=int(atlas_state.get("total_kv") or 0))
    trajectories_state = audit_trajectories_parquet_ro(Path(atlas_db).parent)
    mnemosyne_state = audit_mnemosyne_ro(mnemosyne_db)
    attribution = compute_cross_attribution(tables)
    overlap = audit_cross_overlap_ro(atlas_db, mnemosyne_db)
    latency_ci = compute_latency_bootstrap(tables, n_boot=n_boot, seed=seed)
    spans = compute_span_breakdown(tables["ops_recall"])
    cal_homeo = compute_calibration_and_homeostasis(tables)

    lat_map = _extract_op_latencies(tables)
    rec = tables["ops_recall"]
    st = tables["state_ticks"]
    f_arr = _col_np(st, "free_energy_nats")
    if f_arr.size == 0:
        f_arr = _col_np(st, "free_energy_F")
    jepa_arr = _col_np(st, "jepa_divergence")
    if jepa_arr.size == 0:
        jepa_arr = _col_np(st, "jepa_cosine_dist")

    raw_samples = {
        "recall_latency_ms": _downsample(lat_map["recall"]),
        "remember_latency_ms": _downsample(lat_map["remember"]),
        "what_if_latency_ms": _downsample(lat_map["what_if"]),
        "sleep_latency_ms": _downsample(lat_map["sleep"]),
        "top_score": _downsample(_col_np(rec, "gate_top_score")),
        "free_energy_F": _downsample(f_arr),
        "jepa_divergence": _downsample(jepa_arr),
        "ttt_step_energy": _downsample(_col_np(st, "ttt_step_energy")),
        "gate_thr": _downsample(_col_np(rec, "gate_threshold")),
    }

    diagnostics: list[str] = []
    if data_status == "empty_window":
        diagnostics.append("Cold start / empty telemetry window (0 rows in Parquet & WAL); DB audits executed safely.")
    if spans.get("bottleneck_span"):
        bn = spans["bottleneck_span"]
        bn_stats = spans["spans"][bn]
        diagnostics.append(f"Primary hot-path bottleneck span: `{bn}` (mean={bn_stats['mean_ms']} ms, share={bn_stats['share_pct']}%).")
    if overlap.get("unsynced_in_atlas", 0) > 0:
        diagnostics.append(
            f"Cross-store overlap: {overlap['unsynced_in_atlas']} Mnemosyne records have no normalized content match in ATLAS KV."
        )
    parity_ratio = (atlas_state.get("kv_vector_parity") or {}).get("parity_ratio")
    if parity_ratio is not None and parity_ratio < 0.99:
        diagnostics.append(
            f"KV <-> USearch vector parity below 0.99: {parity_ratio:.4f} "
            f"(missing={atlas_state['kv_vector_parity']['missing_in_vector']})."
        )
    if not diagnostics:
        diagnostics.append("Cross-telemetry & substrate audits nominal.")

    return _json_safe(
        {
            "status": "ok",
            "data_status": data_status,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "telemetry_tables": table_counts,
            "total_telemetry_rows": total_rows,
            "atlas_state": atlas_state,
            "audit_db": audit_state,
            "trajectories": trajectories_state,
            "mnemosyne_state": mnemosyne_state,
            "cross_attribution": attribution,
            "cross_overlap": overlap,
            "latency_bootstrap_ci": latency_ci,
            "hot_path_spans": spans,
            **cal_homeo,
            "raw_samples": raw_samples,
            "diagnostics": diagnostics,
        }
    )


def render_ds_report_markdown(report: dict[str, Any], diff_res: dict[str, Any] | None = None, contract: dict[str, Any] | None = None) -> str:
    """Render readable Evidence-First `ds_report.md` summarizing window, Scorecard, Evidence Cards, stats, overlap, Deep EDA & control loops."""
    rd = report.get("ring_diagnostics") or ((contract or {}).get("ring_diagnostics") or {})
    win = report.get("window") or rd.get("window") or ((contract or {}).get("meta") or {}).get("window") or {}
    sw_cnt = (rd.get("swallow_ledger") or {}).get("total_swallowed", "n/a")
    rpc_err_cnt = ((rd.get("rpc_summary") or {}).get("rpc_errors") or {}).get("total_errors", "n/a")
    rpc_rej_cnt = ((rd.get("rpc_summary") or {}).get("functional_rejects") or {}).get("total_rejects", "n/a")
    stief_err = (((rd.get("model_states") or {}).get("stiefel_projector") or {}).get("raw_p_512_64_stats") or {}).get("ortho_err")
    stief_str = f"{float(stief_err):.2e}" if isinstance(stief_err, (int, float)) else "n/a"
    dur_h = win.get("duration_hours")
    dur_str = f"{float(dur_h):.2f}h" if isinstance(dur_h, (int, float)) else "n/a"

    lines: list[str] = [
        "# ATLAS <-> Mnemosyne Cross-Telemetry Data Science Report (Evidence-First)",
        "",
        f"- **Status:** `{report.get('status', 'ok')}` (`data_status={report.get('data_status', 'unknown')}`) | **Generated:** `{report.get('generated_at', 'n/a')}`",
        f"- **Window:** `{win.get('window_start_utc', 'n/a')} -> {win.get('window_end_utc', 'n/a')}` (`duration_h={dur_str}`, `total_rows={report.get('total_telemetry_rows', 0)}`)",
        f"- **Operational Health:** `swallow_ledger={sw_cnt}` | `rpc_errors={rpc_err_cnt}` | `functional_rejects={rpc_rej_cnt}` | `stiefel_ortho={stief_str}`",
    ]
    rates = win.get("events_per_min_by_ring") or {}
    if rates:
        lines.append(f"- **Ring Rates (/min):** `{json.dumps(rates)}`")

    if contract is not None:
        from .report import build_evidence_cards

        sc = contract.get("scorecard") or {}
        axes = sc.get("axes") or []
        if axes:
            lines.extend([
                "",
                f"## Executive Scorecard (`{sc.get('overall_verdict', 'WARN')}`)",
                "",
                "| Axis | Verdict | Evidence |",
                "|---|---|---|",
            ])
            for ax in axes:
                lines.append(f"| {ax.get('axis')} | **{ax.get('status')}** | {str(ax.get('evidence') or '').replace('|', '\\|')} |")

        cards = build_evidence_cards(contract)
        if cards:
            lines.extend(["", "## Evidence Cards (FAIL & WARN Root Causes)", ""])
            for c in cards:
                lines.append(f"### `{c['status']}` {c['axis']}")
                for d in c.get("details") or []:
                    lines.append(f"- {d}")
                if c.get("top_offenders"):
                    lines.append(f"- **Top offenders:** {', '.join(f'`{o}`' for o in c['top_offenders'])}")
                if c.get("action"):
                    lines.append(f"- **Action:** {c['action']}")
                lines.append("")

    lines.extend([
        "",
        "## 1. Latency Quantiles & 95% Bootstrap CI (1000 resamples)",
        "",
        "| Operation | N | p50 (ms) | p50 95% CI | p90 (ms) | p95 (ms) | p99 (ms) | IQR (ms) |",
        "|---|---:|---:|---|---:|---:|---:|---:|",
    ])
    lat_ci = report.get("latency_bootstrap_ci") or {}
    for op in ("recall", "remember", "what_if", "sleep"):
        st = lat_ci.get(op) or {}
        ci50 = (st.get("ci_95") or {}).get("p50")
        ci_str = f"[{ci50[0]:.2f}, {ci50[1]:.2f}]" if isinstance(ci50, list) and len(ci50) == 2 else "n/a"
        lines.append(
            f"| `{op}` | {st.get('n', 0)} | {st.get('p50', 'n/a')} | {ci_str} | "
            f"{st.get('p90', 'n/a')} | {st.get('p95', 'n/a')} | {st.get('p99', 'n/a')} | {st.get('iqr', 'n/a')} |"
        )

    spans_info = report.get("hot_path_spans") or {}
    lines.extend(
        [
            "",
            f"## 2. Hot-Path Span Breakdown (bottleneck: `{spans_info.get('bottleneck_span') or 'n/a'}`)",
            "",
            "| Span | N | Mean (ms) | p95 (ms) | Share (%) |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for sp_name, sp_val in (spans_info.get("spans") or {}).items():
        lines.append(
            f"| `{sp_name}` | {sp_val.get('n', 0)} | {sp_val.get('mean_ms', 0.0)} | "
            f"{sp_val.get('p95_ms', 0.0)} | {sp_val.get('share_pct', 0.0)}% |"
        )

    attr = report.get("cross_attribution") or {}
    mnem_g = attr.get("mnemosyne_assisted") or {}
    at_g = attr.get("atlas_native") or {}
    lines.extend(
        [
            "",
            "## 3. Cross-System Retrieval Attribution (Mnemosyne vs ATLAS)",
            "",
            f"- **Channel Totals:** `{json.dumps(attr.get('channel_candidate_totals', {}))}`",
            f"- **Mnemosyne-Assisted Recall Share:** `{attr.get('mnemosyne_recall_share', 0.0)}`",
            "",
            "| Cohort | Count | Mean Top Score | Gather (ms) | BM25 (ms) | Latency (ms) | Success Rate |",
            "|---|---:|---:|---:|---:|---:|---:|",
            f"| `mnemosyne_assisted` | {mnem_g.get('count', 0)} | {mnem_g.get('mean_top_score', 'n/a')} | "
            f"{mnem_g.get('mean_span_gather_ms', 'n/a')} | {mnem_g.get('mean_span_bm25_ms', 'n/a')} | "
            f"{mnem_g.get('mean_latency_ms', 'n/a')} | {mnem_g.get('success_rate', 'n/a')} |",
            f"| `atlas_native` | {at_g.get('count', 0)} | {at_g.get('mean_top_score', 'n/a')} | "
            f"{at_g.get('mean_span_gather_ms', 'n/a')} | {at_g.get('mean_span_bm25_ms', 'n/a')} | "
            f"{at_g.get('mean_latency_ms', 'n/a')} | {at_g.get('success_rate', 'n/a')} |",
        ]
    )

    ov = report.get("cross_overlap") or {}
    at_st = report.get("atlas_state") or {}
    aud_st = report.get("audit_db") or {}
    traj_st = report.get("trajectories") or {}
    mn_st = report.get("mnemosyne_state") or {}
    cal = report.get("calibration") or {}
    slp = report.get("sleep_yield") or {}
    lines.extend(
        [
            "",
            "## 4. Storage, Overlap & Cognitive Calibration",
            "",
            f"- **ATLAS Prefixes:** `{json.dumps(at_st.get('prefix_distribution', {}))}`",
            f"- **ATLAS Epistemic Status:** `{json.dumps(at_st.get('epistemic_status_distribution', {}))}`",
            f"- **KV <-> USearch Parity:** `{json.dumps(at_st.get('kv_vector_parity', {}))}`",
            f"- **Audit DB (`atlas_audit.db`):** `rows={aud_st.get('total_audit_rows', 0)}`, `audit_kv_ratio={aud_st.get('audit_kv_ratio', 'n/a')}`",
            f"- **Trajectories Parquet:** `rows={traj_st.get('row_count', 0)}`, `tensor_cols={len(traj_st.get('fixed_shape_tensor_columns') or [])}`",
            f"- **Mnemosyne Counts:** `{json.dumps(mn_st.get('canonical_counts', {}))}`",
            f"- **Cross-Store Overlap:** `overlap={ov.get('exact_content_overlap', 0)}`, "
            f"`unsynced_in_atlas={ov.get('unsynced_in_atlas', 0)}`, "
            f"`redundant_dups={ov.get('redundant_duplicate_count', 0)}`",
            f"- **Calibration:** `brier={cal.get('brier_score', 'n/a')}`, `ece={cal.get('ece', 'n/a')}`",
            f"- **Sleep Yield:** `cycles={slp.get('cycles', 0)}`, `analyzed={slp.get('records_analyzed', 0)}`, "
            f"`consolidated={slp.get('records_consolidated', 0)}`, `sops_baked={slp.get('sops_newly_baked', 0)}`, "
            f"`notears_edges={slp.get('notears_edges_discovered', 0)}`",
        ]
    )

    if diff_res and diff_res.get("metrics"):
        lines.extend(
            [
                "",
                "## 5. Hypothesis Tests (Mann-Whitney U + Cliff's delta + BH FDR)",
                "",
                "| Metric | Median A | Median B | U | p-value | p-FDR | Cliff's delta | Verdict |",
                "|---|---:|---:|---:|---:|---:|---:|---|",
            ]
        )
        for mname, mval in diff_res["metrics"].items():
            if mval.get("status") == "insufficient_samples":
                continue
            lines.append(
                f"| `{mname}` | {mval.get('median_a')} | {mval.get('median_b')} | {mval.get('mannwhitney_u')} | "
                f"{mval.get('p_value')} | {mval.get('p_value_fdr')} | "
                f"{mval.get('cliffs_delta')} ({mval.get('effect_magnitude')}) | `{mval.get('verdict')}` |"
            )

    lines.extend(["", "## Diagnostics", ""])
    for diag in report.get("diagnostics") or []:
        lines.append(f"- {diag}")
    lines.append("")
    if contract is not None:
        eda = contract.get("eda") or {}
        es = eda.get("summary") or {}
        schema_v = eda.get("schema_version") or (eda.get("full") or {}).get("schema_version") or "n/a"
        drift = es.get("drift") or {}
        spec = es.get("spectral") or {}
        anom = es.get("anomalies") or {}
        pf = eda.get("pid_filter") or {}
        pdel = eda.get("pid_deltas") or {}
        conf = eda.get("confounders") or {}
        shifted = ", ".join(str(m) for m in (drift.get("shifted_metrics") or [])[:8]) or "none"
        kept_pids = ", ".join(str(p) for p in (pf.get("kept") or [])) or "n/a"
        dropped_n = len(pf.get("dropped") or []) if isinstance(pf.get("dropped"), list) else 0
        lines.extend([
            "",
            "## Deep EDA (L1-L5)",
            "",
            f"- **Status:** `{eda.get('status', 'not_run')}` | **Schema:** `{schema_v}` | **Rows:** `{es.get('runtime_rows', 'n/a')}` | **Frame:** `{eda.get('frame_source', 'n/a')}`",
            f"- **Snapshot SHA256:** `{eda.get('snapshot_sha256') or (contract.get('meta') or {}).get('snapshot_sha256', 'n/a')}`",
            f"- **Metrics:** `used={es.get('metric_cols_used', 'n/a')}/{es.get('metric_cols_total', 'n/a')}` | **dCor max:** `{es.get('dcor_max', 'n/a')}` | **max |partial|:** `{es.get('partial_max_abs', 'n/a')}` | **DAG edges:** `{es.get('dag_edges', 'n/a')}`",
            f"- **Drift:** `SHIFT={drift.get('shift', 0)}`, `MODERATE={drift.get('moderate', 0)}`, `max_psi={drift.get('max_psi', 'n/a')}` (shifted: {shifted})",
            f"- **Spectral & Anomalies:** `lambda2={spec.get('lambda2', 'n/a')}`, `tau_ticks={spec.get('tau_ticks', 'n/a')}`, `outliers={anom.get('count', 'n/a')}` (`ratio={anom.get('ratio', 'n/a')}`)",
            f"- **PID Hygiene:** `kept=[{kept_pids}]` (`dropped={dropped_n}`, `min_events={pf.get('min_events', 'n/a')}`)",
        ])
        per_pid = pdel.get("per_pid") if isinstance(pdel, dict) else None
        if isinstance(per_pid, list) and per_pid:
            lines.extend(["", "| PID | N | dt p50 (s) | dt p95 (s) |", "|---|---:|---:|---:|"])
            for row in per_pid[:8]:
                lines.append(f"| `{row.get('pid')}` | {row.get('n')} | {row.get('dt_p50')} | {row.get('dt_p95')} |")

        full_eda = eda.get("full") or {}
        drift_tbl = (full_eda.get("layer5") or {}).get("drift") or []
        if isinstance(drift_tbl, list) and drift_tbl:
            lines.extend([
                "",
                "### H1 vs H2 Drift & Effective Sample Size (N_eff)",
                "",
                "| Metric | p50 H1 | p50 H2 | delta p50 | Cliff's delta | PSI | N_eff H1 | N_eff H2 | Autocorr Warn | Status |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
            ])
            for dr in drift_tbl[:12]:
                lines.append(
                    f"| `{dr.get('metric')}` | {dr.get('p50_h1', dr.get('mean_a'))} | {dr.get('p50_h2', dr.get('mean_b'))} | "
                    f"{dr.get('delta_p50', 'n/a')} | {dr.get('cliffs_delta', dr.get('cliff_delta'))} | {dr.get('psi')} | "
                    f"{dr.get('n_eff_h1', 'n/a')} | {dr.get('n_eff_h2', 'n/a')} | {dr.get('autocorr_warning', 'n/a')} | `{dr.get('status')}` |"
                )

        incidents = (full_eda.get("layer4") or {}).get("incidents") or []
        if isinstance(incidents, list) and incidents:
            lines.extend([
                "",
                "### Top Anomaly Incidents",
                "",
                "| ID | Regime | Ticks | Peak D^2 | Trigger | RPC Methods | Sleep | Warns |",
                "|---:|---:|---:|---:|---|---|---:|---:|",
            ])
            for inc in incidents[:10]:
                rpcs = ", ".join(str(m) for m in (inc.get("correlated_rpc_methods") or [])[:4]) or "none"
                lines.append(
                    f"| #{inc.get('incident_id')} | {inc.get('regime_id')} | {inc.get('n_ticks')} | {inc.get('peak_d2')} | "
                    f"`{inc.get('trigger_metric')}` | {rpcs} | {inc.get('correlated_sleep_cycles', 0)} | {inc.get('correlated_warns', 0)} |"
                )

        tail_attr = rd.get("tail_attribution") or {}
        rtail = tail_attr.get("recall_tail") or {}
        if rtail.get("n_tail"):
            lines.extend([
                "",
                "### Tail Attribution (>p95)",
                "",
                f"- **Recall Tail:** `n_tail={rtail.get('n_tail')}/{rtail.get('n_total')}` | `p95_thr={rtail.get('p95_threshold_ms')} ms` | "
                f"`cache_miss={rtail.get('cache_miss_pct')}%` | `gather_share={rtail.get('gather_share_pct')}%` | "
                f"`concurrent_sleep_or_sync={rtail.get('concurrent_sleep_or_sync_pct')}%`",
            ])

        notes = conf.get("notes") if isinstance(conf, dict) else (conf if isinstance(conf, list) else [])
        if notes:
            lines.append("")
            lines.append("- **Confounders:**")
            for note in notes[:10]:
                if isinstance(note, dict):
                    metric_nm = note.get("metric") or "global"
                    lines.append(f"  - **{metric_nm}** (`{note.get('risk', 'note')}`): {note.get('detail', '')}")
                else:
                    lines.append(f"  - {note}")
        elif isinstance(conf, dict) and conf.get("verdict"):
            lines.append(f"- **Confounders Verdict:** {conf.get('verdict')}")

        lines.extend([
            "",
            "## Closed-Loop Control (L1-L6)",
            "",
        ])
        ctl = contract.get("control_loops") or {}
        if ctl:
            cc = ctl.get("counts") or {}
            lines.append(
                f"- **Verdicts:** `PASS={cc.get('PASS', 0)}`, `WARN={cc.get('WARN', 0)}`, `BROKEN={cc.get('BROKEN', 0)}`, `INSUFFICIENT={cc.get('INSUFFICIENT_DATA', 0)}` — {ctl.get('summary', 'n/a')}"
            )
            lines.extend(["", "| Loop | Status | Evidence |", "|---|---|---|"])
            for v in ctl.get("verdicts") or []:
                lines.append(f"| `{v.get('loop_id', 'n/a')}` | `{v.get('status', 'n/a')}` | {str(v.get('detail') or v.get('evidence') or '').replace('|', '\\|')} |")
        else:
            lines.append("- Control-loop audit not run.")

    return "\n".join(lines)


__all__ = [
    "audit_atlas_state_ro",
    "audit_audit_db_ro",
    "audit_cross_overlap_ro",
    "audit_mnemosyne_ro",
    "audit_trajectories_parquet_ro",
    "build_cross_telemetry_report",
    "compute_calibration_and_homeostasis",
    "compute_cross_attribution",
    "compute_latency_bootstrap",
    "compute_span_breakdown",
    "diff_cross_telemetry_reports",
    "render_ds_report_markdown",
]
