"""Deterministic Read-Only Vector & Graph Resolution for AGI Observability (ported from scripts/observatory/memory_map.py 2026-12-08, read-only invariant preserved)."""
from __future__ import annotations

import json
import re
import sqlite3
import sys
import zlib
from pathlib import Path
from typing import Any

import numpy as np

from .db_ro import connect_sqlite_ro, is_active_kv_record, snapshot_ladybug_ro
from .topology import _detect_vec_dim_ro, load_vectors_strict_ro


def _find_vector_sqlite(usearch_dir: Path | None) -> Path | None:
    if usearch_dir is None:
        return None
    candidates = (
        usearch_dir / "qdrant" / "metadata.sqlite",
        usearch_dir / "metadata.sqlite",
        usearch_dir / "usearch" / "metadata.sqlite",
    )
    return next((p for p in candidates if p.is_file()), None)


def load_us_vectors_or_fallback(
    rows: list[dict[str, Any]],
    usearch_dir: Path | None = None,
    *,
    allow_onnx: bool = True,
    return_indices: bool = False,
) -> tuple[np.ndarray, str] | tuple[np.ndarray, list[int], str]:
    """Loads stored USearch vectors strictly read-only without zero-padding missing rows, falling back to ONNX/trigram."""
    n = len(rows)
    if n == 0:
        empty = np.zeros((0, 64), dtype=np.float32)
        return (empty, [], "empty") if return_indices else (empty, "empty")

    meta_db = _find_vector_sqlite(usearch_dir)
    if meta_db is not None:
        sample_dim = _detect_vec_dim_ro(meta_db, default_dim=512)
        vecs, kept_indices, _excluded = load_vectors_strict_ro(rows, meta_db, dim=sample_dim)
        if vecs.shape[0] > 0:
            src = f"usearch_sqlite_{sample_dim}d"
            return (vecs, kept_indices, src) if return_indices else (vecs, src)

    all_idx = list(range(n))
    if allow_onnx:
        try:
            from atlas_memory.substrate.vector_index import get_shared_onnx_dense_encoder

            enc = get_shared_onnx_dense_encoder(dimension=512, lazy_init=False)
            if type(enc).__name__ == "OnnxDenseEncoder" and hasattr(enc, "encode_batch"):
                texts = [f"{r['key']} {r['text']}" for r in rows]
                x_onnx = np.asarray(enc.encode_batch(texts), dtype=np.float32)
                if x_onnx.ndim == 2 and x_onnx.shape[0] == n and x_onnx.shape[1] >= 32:
                    src = f"onnx_{x_onnx.shape[1]}d"
                    return (x_onnx, all_idx, src) if return_indices else (x_onnx, src)
        except (ImportError, AttributeError, OSError, RuntimeError, ValueError, TypeError):
            pass

    # Deterministic pure-NumPy hashed trigram embedding (only when real vectors unavailable)
    dim = 128
    x_hash = np.zeros((n, dim), dtype=np.float32)
    for i, r in enumerate(rows):
        txt = f"{r['key']} {r['text']}".lower()
        for tok in re.findall(r"[a-z0-9_ążźćęłóńś]+", txt):
            h = (zlib.crc32(tok.encode("utf-8")) & 0xFFFFFFFF) % dim
            x_hash[i, h] += 1.0
        norm = float(np.linalg.norm(x_hash[i]))
        if norm > 1e-8:
            x_hash[i] /= norm
    return (x_hash, all_idx, "hashed_trigram_fallback") if return_indices else (x_hash, "hashed_trigram_fallback")


def load_atlas_kv_rows_ro(atlas_db: Path | None, limit: int = 4000) -> list[dict[str, str]]:
    """Read-only KV rows [{key, text}] from `atlas.db` via a single SELECT (no N+1) with parsed JSON metadata."""
    if atlas_db is None or not Path(atlas_db).exists():
        return []
    rows: list[dict[str, str]] = []
    try:
        with connect_sqlite_ro(Path(atlas_db)) as con:
            cols = {str(r[1]) for r in con.execute("PRAGMA table_info(state_variables)").fetchall()}
            if "key" not in cols:
                return []
            sel_cols = ["key"]
            has_value = "value" in cols
            has_status = "epistemic_status" in cols
            has_meta = "metadata" in cols
            if has_value:
                sel_cols.append("value")
            if has_status:
                sel_cols.append("epistemic_status")
            if has_meta:
                sel_cols.append("metadata")
            idx_val = sel_cols.index("value") if has_value else None
            idx_status = sel_cols.index("epistemic_status") if has_status else None
            idx_meta = sel_cols.index("metadata") if has_meta else None

            for rec in con.execute(f"SELECT {', '.join(sel_cols)} FROM state_variables LIMIT ?", (int(limit),)):
                key = str(rec[0] or "")
                ep_status = str(rec[idx_status]) if idx_status is not None and rec[idx_status] is not None else None
                meta_dict: dict[str, Any] = {}
                if idx_meta is not None and rec[idx_meta]:
                    raw_m = rec[idx_meta]
                    try:
                        parsed = json.loads(raw_m) if isinstance(raw_m, str) else raw_m
                        if isinstance(parsed, dict):
                            meta_dict = parsed
                    except (TypeError, ValueError):
                        meta_dict = {}
                if not is_active_kv_record(key, ep_status, meta_dict):
                    continue
                text = str(rec[idx_val])[:400] if idx_val is not None and rec[idx_val] is not None else key
                rows.append({"key": key, "text": text})
    except sqlite3.Error as exc:
        print(f"atlas_ds.memory_map: KV RO load error ({atlas_db}): {exc}", file=sys.stderr)
    return rows


def load_ladybug_edges_readonly(ladybug_dir: Path | None, keys: set[str]) -> list[tuple[str, str, str]]:
    """Loads graph edges touching the given keys from an atomic LadybugDB RO snapshot."""
    if ladybug_dir is None or not keys or not ladybug_dir.exists():
        return []
    edges: list[tuple[str, str, str]] = []
    try:
        with snapshot_ladybug_ro(ladybug_dir) as (_db, conn, _snap):
            res = conn.execute("MATCH (a:Entity)-[r:RELATION]->(b:Entity) RETURN a.name, r.predicate, b.name LIMIT 1500")
            while res.has_next():
                row = res.get_next()
                s, pred, dst = str(row[0]), str(row[1]), str(row[2])
                if s in keys or dst in keys:
                    edges.append((s, pred, dst))
    except (ImportError, FileNotFoundError, OSError, RuntimeError, ValueError) as exc:
        print(f"atlas_ds.memory_map: ladybug RO snapshot error ({ladybug_dir}): {exc}", file=sys.stderr)
    return edges
