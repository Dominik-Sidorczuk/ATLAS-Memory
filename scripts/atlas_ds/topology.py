"""Read-Only Memory Topology, Strict Vector Loader & HDBSCAN/t-SNE/Graph Diagnostics (V364)."""
from __future__ import annotations

import html
import json
import math
import re
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import rustworkx as rx
from sklearn.cluster import HDBSCAN
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, trustworthiness
from sklearn.metrics import silhouette_score

from .db_ro import (
    connect_sqlite_ro,
    is_active_kv_record,
    snapshot_ladybug_ro,
)
from .db_ro import (
    resolve_vector_table as _resolve_vector_table,
)

_PALETTE = (
    "#58a6ff",
    "#3fb950",
    "#d29922",
    "#f85149",
    "#bc8cff",
    "#39d353",
    "#ff7b72",
    "#79c0ff",
    "#f778ba",
    "#a5d6ff",
    "#ffa657",
    "#7ee787",
)


def _json_clean(obj: Any) -> Any:
    """Recursively converts NaN/Inf and NumPy scalars into strict JSON-safe primitives."""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return None if not math.isfinite(val) else val
    if isinstance(obj, np.ndarray):
        return [_json_clean(x) for x in obj.tolist()]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _json_clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_clean(v) for v in obj]
    return str(obj)


def _parse_vec_entry(blob_val: Any, json_val: Any, dim: int) -> np.ndarray | None:
    """Parses a float32 vector of exact length `dim` from BLOB or JSON without centroid substitution."""
    arr: np.ndarray | None = None
    if blob_val is not None:
        raw_bytes = bytes(blob_val) if isinstance(blob_val, (bytes, bytearray, memoryview)) else None
        if raw_bytes is not None and len(raw_bytes) == dim * 4:
            arr = np.frombuffer(raw_bytes, dtype=np.float32).copy()
    if arr is None and json_val is not None:
        try:
            text = json_val.decode("utf-8") if isinstance(json_val, (bytes, bytearray, memoryview)) else str(json_val)
            parsed = json.loads(text)
            if isinstance(parsed, list) and len(parsed) == dim:
                arr = np.asarray(parsed, dtype=np.float32)
            elif isinstance(parsed, dict) and isinstance(parsed.get("vector"), list) and len(parsed["vector"]) == dim:
                arr = np.asarray(parsed["vector"], dtype=np.float32)
        except (ValueError, TypeError, UnicodeDecodeError):
            arr = None
    if arr is None or arr.shape != (dim,) or not np.all(np.isfinite(arr)):
        return None
    norm = float(np.linalg.norm(arr))
    if not math.isfinite(norm) or norm <= 1e-8:
        return None
    return (arr / norm).astype(np.float32)


def load_vectors_strict_ro(
    rows: list[dict[str, Any]],
    vec_db_path: Path | None,
    dim: int = 512,
) -> tuple[np.ndarray, list[int], int]:
    """Loads stored float32 vectors strictly read-only (`mode=ro`); missing/malformed records are strictly excluded."""
    n = len(rows)
    if n == 0 or vec_db_path is None:
        return np.zeros((0, dim), dtype=np.float32), [], n

    db_file = Path(vec_db_path)
    if not db_file.is_file():
        return np.zeros((0, dim), dtype=np.float32), [], n

    by_key: dict[str, np.ndarray] = {}
    try:
        with connect_sqlite_ro(db_file) as con:
            resolved = _resolve_vector_table(con)
            if resolved is None:
                return np.zeros((0, dim), dtype=np.float32), [], n
            tbl, key_col, blob_col, json_col = resolved
            sel_cols = [f'"{key_col}"']
            sel_cols.append(f'"{blob_col}"' if blob_col else "NULL")
            sel_cols.append(f'"{json_col}"' if json_col else "NULL")
            sql = f'SELECT {", ".join(sel_cols)} FROM "{tbl}"'
            for k_raw, blob_val, json_val in con.execute(sql):
                if k_raw is None:
                    continue
                vec = _parse_vec_entry(blob_val, json_val, dim)
                if vec is None:
                    continue
                k_str = str(k_raw)
                by_key[k_str] = vec
                if k_str.startswith("kv:") and k_str[3:] not in by_key:
                    by_key[k_str[3:]] = vec
    except sqlite3.Error as exc:
        print(f"atlas_ds.topology: vector RO error ({db_file}): {exc}", file=sys.stderr)
        return np.zeros((0, dim), dtype=np.float32), [], n

    kept_vecs: list[np.ndarray] = []
    kept_indices: list[int] = []
    missing_excluded = 0

    for idx, row in enumerate(rows):
        fk = str(row.get("full_key") or row.get("key") or "")
        k = str(row.get("key") or "")
        vec = by_key.get(fk)
        if vec is None and fk:
            vec = by_key.get(f"kv:{fk}")
        if vec is None and k:
            vec = by_key.get(k)
        if vec is None and k:
            vec = by_key.get(f"kv:{k}")
        if vec is not None:
            kept_vecs.append(vec)
            kept_indices.append(idx)
        else:
            missing_excluded += 1

    if not kept_vecs:
        return np.zeros((0, dim), dtype=np.float32), [], missing_excluded
    return np.vstack(kept_vecs).astype(np.float32), kept_indices, missing_excluded


def _detect_vec_dim_ro(vec_db_path: Path | None, default_dim: int = 512) -> int:
    if vec_db_path is None or not Path(vec_db_path).is_file():
        return default_dim
    try:
        with connect_sqlite_ro(Path(vec_db_path)) as con:
            resolved = _resolve_vector_table(con)
            if resolved is None:
                return default_dim
            tbl, _key_col, blob_col, json_col = resolved
            if blob_col:
                row = con.execute(
                    f'SELECT length("{blob_col}") FROM "{tbl}" WHERE "{blob_col}" IS NOT NULL LIMIT 1'
                ).fetchone()
                if row and row[0] and int(row[0]) >= 16 and int(row[0]) % 4 == 0:
                    return int(row[0]) // 4
            if json_col:
                row = con.execute(
                    f'SELECT "{json_col}" FROM "{tbl}" WHERE "{json_col}" IS NOT NULL LIMIT 1'
                ).fetchone()
                if row and row[0]:
                    parsed = json.loads(str(row[0]))
                    if isinstance(parsed, list) and len(parsed) >= 4:
                        return len(parsed)
                    if isinstance(parsed, dict) and isinstance(parsed.get("vector"), list) and len(parsed["vector"]) >= 4:
                        return len(parsed["vector"])
    except (sqlite3.Error, ValueError, TypeError) as exc:
        print(f"atlas_ds.topology: vec dim fallback ({vec_db_path}): {exc}", file=sys.stderr)
        return default_dim
    return default_dim


def _clean_text_value(raw: Any) -> str:
    if raw is None:
        return ""
    text = str(raw).strip()
    if text.startswith("{") or text.startswith("["):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                return " ".join(f"{k}: {v}" for k, v in parsed.items() if not str(k).startswith("_"))
            if isinstance(parsed, list):
                return " ".join(str(x) for x in parsed[:16])
            return str(parsed)
        except (ValueError, TypeError):
            pass
    return re.sub(r"\s+", " ", text)


def _load_active_nodes_ro(atlas_db: Path | None, *, max_nodes: int) -> list[dict[str, Any]]:
    if atlas_db is None or not Path(atlas_db).is_file():
        return []
    now = time.time()
    try:
        with connect_sqlite_ro(Path(atlas_db)) as con:
            con.row_factory = sqlite3.Row
            cols_info = con.execute("PRAGMA table_info(state_variables)").fetchall()
            col_names = {str(c["name"]) for c in cols_info}
            if "key" not in col_names:
                return []
            sel = [c for c in ("key", "value", "confidence", "timestamp", "metadata", "epistemic_status") if c in col_names]
            rows_raw = con.execute(f"SELECT {', '.join(sel)} FROM state_variables").fetchall()
    except sqlite3.Error as exc:
        print(f"atlas_ds.topology: atlas.db RO error ({atlas_db}): {exc}", file=sys.stderr)
        return []

    out: list[dict[str, Any]] = []
    for r in rows_raw:
        full_key = str(r["key"] or "")
        meta: dict[str, Any] = {}
        if "metadata" in sel and r["metadata"]:
            try:
                parsed = json.loads(str(r["metadata"]))
                if isinstance(parsed, dict):
                    meta = parsed
            except (ValueError, TypeError):
                meta = {}
        status = str(
            r["epistemic_status"] if "epistemic_status" in sel and r["epistemic_status"] else meta.get("epistemic_status") or "active"
        ).lower()
        if not is_active_kv_record(full_key, status, meta):
            continue
        ts_val = float(r["timestamp"]) if "timestamp" in sel and r["timestamp"] is not None else now
        conf_val = float(r["confidence"]) if "confidence" in sel and r["confidence"] is not None else 1.0
        text = _clean_text_value(r["value"] if "value" in sel else "")
        domain = full_key.split(":", 1)[0] if ":" in full_key else "general"
        source = str(meta.get("claim_source") or meta.get("origin") or meta.get("source_type") or domain or "unknown")
        out.append({
            "key": full_key[:150],
            "full_key": full_key,
            "domain": domain,
            "source": source,
            "conf": round(conf_val, 4),
            "ts": ts_val,
            "age_hours": round(max(0.0, (now - ts_val) / 3600.0), 2),
            "text": text[:600],
        })

    if len(out) > max_nodes:
        out.sort(key=lambda r: float(r["ts"]), reverse=True)
        out = out[:max_nodes]
    return out


def _build_edges_ro(
    rows: list[dict[str, Any]],
    vectors: np.ndarray,
    ladybug_dir: Path | None,
    *,
    k_knn: int = 4,
    sim_threshold: float = 0.40,
) -> tuple[list[dict[str, Any]], int, int]:
    """Combines cosine k-NN edges and read-only LadybugDB RELATION edges."""
    n = len(rows)
    if n < 2:
        return [], 0, 0

    edge_map: dict[tuple[int, int], tuple[float, str]] = {}
    knn_count = 0
    if len(vectors) == n and k_knn > 0:
        sim = vectors @ vectors.T
        np.fill_diagonal(sim, -1.0)
        top_k = min(k_knn, n - 1)
        for i in range(n):
            nbrs = np.argpartition(-sim[i], top_k - 1)[:top_k]
            for j_raw in nbrs:
                j = int(j_raw)
                w = float(sim[i, j])
                if w >= sim_threshold and i != j:
                    u, v = (i, j) if i < j else (j, i)
                    cur = edge_map.get((u, v))
                    if cur is None or w > cur[0]:
                        edge_map[(u, v)] = (round(w, 4), "knn")
        max_knn = 3 * n
        if len(edge_map) > max_knn:
            top_items = sorted(edge_map.items(), key=lambda kv: kv[1][0], reverse=True)[:max_knn]
            edge_map = dict(top_items)
        knn_count = len(edge_map)

    ldb_count = 0
    if ladybug_dir is not None and Path(ladybug_dir).exists():
        key_to_idx: dict[str, int] = {}
        for idx, r in enumerate(rows):
            key_to_idx[str(r["key"])] = idx
            key_to_idx[str(r["full_key"])] = idx
        try:
            with snapshot_ladybug_ro(Path(ladybug_dir)) as (_db, conn, _snap):
                res = conn.execute(
                    "MATCH (a:Entity)-[r:RELATION]->(b:Entity) "
                    "RETURN a.name AS src, b.name AS dst, r.confidence AS conf LIMIT 5000;"
                )
                by_entity: dict[str, list[int]] = defaultdict(list)
                while res.has_next():
                    rec = res.get_next()
                    src_s = str(rec[0] or "")
                    dst_s = str(rec[1] or "")
                    conf_raw = rec[2]
                    w = round(float(conf_raw) if conf_raw is not None and math.isfinite(float(conf_raw)) else 0.75, 4)
                    i_s = key_to_idx.get(src_s)
                    i_d = key_to_idx.get(dst_s)
                    if i_s is not None and i_d is not None and i_s != i_d:
                        u, v = (i_s, i_d) if i_s < i_d else (i_d, i_s)
                        cur = edge_map.get((u, v))
                        if cur is None or w > cur[0] or cur[1] != "ladybug":
                            edge_map[(u, v)] = (max(w, cur[0] if cur else 0.0), "ladybug")
                            ldb_count += 1
                    elif i_d is not None and src_s:
                        by_entity[src_s].append(i_d)
                    elif i_s is not None and dst_s:
                        by_entity[dst_s].append(i_s)

                for idxs in by_entity.values():
                    if ldb_count >= n:
                        break
                    uniq = list(dict.fromkeys(idxs))
                    for pos in range(min(len(uniq) - 1, 2)):
                        u_r, v_r = uniq[pos], uniq[pos + 1]
                        u, v = (u_r, v_r) if u_r < v_r else (v_r, u_r)
                        if (u, v) not in edge_map:
                            edge_map[(u, v)] = (0.7, "ladybug")
                            ldb_count += 1
        except (ImportError, FileNotFoundError, RuntimeError, OSError, ValueError, KeyError) as exc:
            print(f"atlas_ds.topology: ladybug RO snapshot skipped ({ladybug_dir}): {exc}", file=sys.stderr)

    edges = [{"s": int(u), "t": int(v), "w": float(w), "kind": kind} for (u, v), (w, kind) in sorted(edge_map.items())]
    return edges, knn_count, ldb_count


def _compute_continuity(X: np.ndarray, Y: np.ndarray, n_neighbors: int) -> float | None:
    """Venna & Kaski continuity metric in [0, 1] measuring preservation of original neighborhoods in 2D."""
    n = X.shape[0]
    k = int(n_neighbors)
    if n < 5 or k < 1 or (2 * n - 3 * k - 1) <= 0:
        return None
    sim_x = X @ X.T
    dist_x = 1.0 - np.clip(sim_x, -1.0, 1.0)
    np.fill_diagonal(dist_x, np.inf)

    diff_y = Y[:, None, :] - Y[None, :, :]
    dist_y = np.sum(diff_y * diff_y, axis=-1)
    np.fill_diagonal(dist_y, np.inf)

    orig_order = np.argsort(dist_x, axis=1, kind="mergesort")
    emb_order = np.argsort(dist_y, axis=1, kind="mergesort")

    penalty = 0.0
    for i in range(n):
        ranks_y = np.empty(n, dtype=np.int64)
        ranks_y[emb_order[i]] = np.arange(1, n + 1)
        orig_knn = orig_order[i, :k]
        emb_knn_set = set(emb_order[i, :k].tolist())
        for j in orig_knn:
            if int(j) not in emb_knn_set:
                penalty += max(0, int(ranks_y[int(j)]) - k)

    denom = float(n * k * (2 * n - 3 * k - 1))
    if denom <= 0.0:
        return None
    return float(max(0.0, min(1.0, 1.0 - (2.0 / denom) * penalty)))


def _compute_modularity_q(n_nodes: int, edges: list[dict[str, Any]], labels: np.ndarray) -> float | None:
    """Computes Newman-Girvan weighted modularity Q over rustworkx graph."""
    if n_nodes < 2 or not edges:
        return None
    g = rx.PyGraph()
    g.add_nodes_from(range(n_nodes))
    for e in edges:
        g.add_edge(int(e["s"]), int(e["t"]), max(0.0, float(e["w"])))

    # Map noise (-1) nodes to unique singleton communities so partition is well-defined
    comm = np.empty(n_nodes, dtype=np.int64)
    next_singleton = int(np.max(labels)) + 1 if labels.size else 0
    for i, lbl in enumerate(labels):
        if int(lbl) >= 0:
            comm[i] = int(lbl)
        else:
            comm[i] = next_singleton
            next_singleton += 1

    deg = np.zeros(n_nodes, dtype=np.float64)
    two_m = 0.0
    weighted_edges: list[tuple[int, int, float]] = []
    for u, v, w in g.edge_index_map().values():
        wf = float(w)
        if wf <= 0.0:
            continue
        deg[u] += wf
        deg[v] += wf
        two_m += 2.0 * wf
        weighted_edges.append((u, v, wf))
    if two_m <= 1e-12:
        return None

    comm_deg: dict[int, float] = defaultdict(float)
    for i in range(n_nodes):
        comm_deg[int(comm[i])] += deg[i]

    e_within = 0.0
    for u, v, wf in weighted_edges:
        if comm[u] == comm[v]:
            e_within += 2.0 * wf

    expected_within = sum((d * d) / two_m for d in comm_deg.values())
    q = (e_within - expected_within) / two_m
    return float(max(-1.0, min(1.0, q)))


def _compute_domain_purity(rows: list[dict[str, Any]], labels: np.ndarray) -> float | None:
    if not rows or labels.size != len(rows):
        return None
    clustered_idx = [i for i, lbl in enumerate(labels) if int(lbl) >= 0]
    if not clustered_idx:
        return None
    by_cluster: dict[int, Counter[str]] = defaultdict(Counter)
    for i in clustered_idx:
        by_cluster[int(labels[i])][str(rows[i].get("domain", "general"))] += 1
    majority_sum = sum(max(cnt.values()) for cnt in by_cluster.values())
    return float(majority_sum / len(clustered_idx))


def _render_topology_html(
    out_html: Path,
    rows: list[dict[str, Any]],
    coords: np.ndarray,
    labels: np.ndarray,
    edges: list[dict[str, Any]],
    summary: dict[str, Any],
) -> None:
    cluster_ids = sorted({int(c) for c in labels})
    color_map = {cid: ("#8b949e" if cid == -1 else _PALETTE[idx % len(_PALETTE)]) for idx, cid in enumerate(cluster_ids)}
    points = []
    for i, r in enumerate(rows):
        cid = int(labels[i])
        points.append({
            "id": i,
            "x": round(float(coords[i, 0]), 4),
            "y": round(float(coords[i, 1]), 4),
            "c": cid,
            "color": color_map[cid],
            "k": str(r["key"]),
            "domain": str(r["domain"]),
            "source": str(r["source"]),
            "conf": float(r["conf"]),
            "age_h": float(r["age_hours"]),
            "text": str(r["text"]),
        })

    payload_json = json.dumps(_json_clean({"points": points, "edges": edges, "summary": summary}), ensure_ascii=False, allow_nan=False)
    domains = sorted({p["domain"] for p in points})
    sources = sorted({p["source"] for p in points})
    cluster_opts = "".join(
        f'<option value="{cid}">{"Noise (-1)" if cid == -1 else f"Cluster {cid}"}</option>'
        for cid in cluster_ids
    )
    source_opts = "".join(f'<option value="{html.escape(s)}">{html.escape(s)}</option>' for s in sources)
    domain_opts = "".join(f'<option value="{html.escape(d)}">{html.escape(d)}</option>' for d in domains)

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>ATLAS Memory Topology (V364)</title>
<style>
  body {{ margin:0; background:#0d1117; color:#e6edf3; font-family:Inter,system-ui,sans-serif; display:flex; flex-direction:column; height:100vh; }}
  header {{ padding:10px 16px; background:#161b22; border-bottom:1px solid #30363d; display:flex; flex-wrap:wrap; gap:10px; align-items:center; font-size:12px; }}
  select, input, button {{ background:#0d1117; color:#e6edf3; border:1px solid #30363d; border-radius:6px; padding:4px 8px; font-size:12px; }}
  button.active {{ border-color:#58a6ff; background:#1f6feb33; }}
  #main {{ flex:1; display:flex; min-height:0; }}
  #canvas-wrap {{ flex:1; position:relative; }}
  canvas {{ width:100%; height:100%; display:block; }}
  #sidebar {{ width:320px; background:#161b22; border-left:1px solid #30363d; padding:12px; overflow:auto; font-size:12px; }}
  .kpi {{ color:#8b949e; }}
  .kpi b {{ color:#e6edf3; }}
  pre {{ white-space:pre-wrap; word-break:break-word; background:#0d1117; padding:8px; border-radius:6px; border:1px solid #30363d; }}
</style>
</head>
<body>
<header>
  <b>ATLAS Memory Topology (HDBSCAN + Cosine k-NN + LadybugDB)</b>
  <span class="kpi">Nodes: <b>{summary.get("n_nodes", 0)}</b> | Excluded(no vec): <b>{summary.get("missing_vectors_excluded", 0)}</b> | Clusters: <b>{summary.get("n_clusters", 0)}</b> | Silhouette: <b>{summary.get("silhouette")}</b> | Trust: <b>{summary.get("trustworthiness")}</b> | Q: <b>{summary.get("modularity_q")}</b></span>
  <label>Cluster <select id="f-cluster"><option value="ALL">ALL</option>{cluster_opts}</select></label>
  <label>Source <select id="f-source"><option value="ALL">ALL</option>{source_opts}</select></label>
  <label>Domain <select id="f-domain"><option value="ALL">ALL</option>{domain_opts}</select></label>
  <label>Min Conf <input id="f-conf" type="range" min="0" max="1" step="0.05" value="0"> <span id="f-conf-val">0.00</span></label>
  <label>Max Age(h) <input id="f-age" type="number" min="0" placeholder="any" style="width:70px"></label>
  <button id="btn-edges" class="active">Toggle Edges ({len(edges)})</button>
</header>
<div id="main">
  <div id="canvas-wrap"><canvas id="cv"></canvas></div>
  <div id="sidebar">
    <b>Node Inspector</b>
    <p class="kpi">Hover or click a node to inspect metadata and text.</p>
    <div id="inspector"></div>
  </div>
</div>
<script>
const DATA = {payload_json};
const cv = document.getElementById("cv"), ctx = cv.getContext("2d");
const fCluster = document.getElementById("f-cluster"), fSource = document.getElementById("f-source"), fDomain = document.getElementById("f-domain");
const fConf = document.getElementById("f-conf"), fConfVal = document.getElementById("f-conf-val"), fAge = document.getElementById("f-age");
const btnEdges = document.getElementById("btn-edges"), inspector = document.getElementById("inspector");
let showEdges = true, selectedId = null;

const xs = DATA.points.map(p => p.x), ys = DATA.points.map(p => p.y);
const minX = xs.length ? Math.min(...xs) : -1, maxX = xs.length ? Math.max(...xs) : 1;
const minY = ys.length ? Math.min(...ys) : -1, maxY = ys.length ? Math.max(...ys) : 1;
function sx(x) {{ return 36 + ((x - minX) / Math.max(1e-6, maxX - minX)) * (cv.width - 72); }}
function sy(y) {{ return 36 + ((y - minY) / Math.max(1e-6, maxY - minY)) * (cv.height - 72); }}

function isVisible(p) {{
  if (fCluster.value !== "ALL" && String(p.c) !== fCluster.value) return false;
  if (fSource.value !== "ALL" && p.source !== fSource.value) return false;
  if (fDomain.value !== "ALL" && p.domain !== fDomain.value) return false;
  if (p.conf < parseFloat(fConf.value || "0")) return false;
  const maxAge = parseFloat(fAge.value);
  if (!Number.isNaN(maxAge) && p.age_h > maxAge) return false;
  return true;
}}

function draw() {{
  cv.width = cv.clientWidth; cv.height = cv.clientHeight;
  ctx.fillStyle = "#0d1117"; ctx.fillRect(0, 0, cv.width, cv.height);
  const visSet = new Set();
  for (const p of DATA.points) if (isVisible(p)) visSet.add(p.id);
  if (showEdges) {{
    ctx.lineWidth = 1;
    for (const e of DATA.edges) {{
      if (!visSet.has(e.s) || !visSet.has(e.t)) continue;
      const a = DATA.points[e.s], b = DATA.points[e.t];
      ctx.strokeStyle = e.kind === "ladybug" ? "rgba(247,120,186,0.42)" : "rgba(139,148,158,0.22)";
      ctx.beginPath(); ctx.moveTo(sx(a.x), sy(a.y)); ctx.lineTo(sx(b.x), sy(b.y)); ctx.stroke();
    }}
  }}
  for (const p of DATA.points) {{
    ctx.globalAlpha = visSet.has(p.id) ? 0.92 : 0.08;
    ctx.fillStyle = p.color;
    ctx.beginPath(); ctx.arc(sx(p.x), sy(p.y), p.id === selectedId ? 7 : 4.5, 0, Math.PI * 2); ctx.fill();
    if (p.id === selectedId) {{ ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 1.6; ctx.stroke(); }}
  }}
  ctx.globalAlpha = 1;
}}

function escHtml(s) {{
  return String(s == null ? "" : s)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}}

cv.addEventListener("click", ev => {{
  const r = cv.getBoundingClientRect(), mx = ev.clientX - r.left, my = ev.clientY - r.top;
  let best = 14, hit = null;
  for (const p of DATA.points) {{
    if (!isVisible(p)) continue;
    const d = Math.hypot(sx(p.x) - mx, sy(p.y) - my);
    if (d < best) {{ best = d; hit = p; }}
  }}
  selectedId = hit ? hit.id : null;
  if (hit) {{
    inspector.innerHTML = `<p><b>Key:</b> ${{escHtml(hit.k)}}</p><p><b>Cluster:</b> ${{escHtml(hit.c)}} | <b>Domain:</b> ${{escHtml(hit.domain)}} | <b>Source:</b> ${{escHtml(hit.source)}}</p><p><b>Conf:</b> ${{escHtml(hit.conf)}} | <b>Age(h):</b> ${{escHtml(hit.age_h)}}</p><pre>${{escHtml(hit.text)}}</pre>`;
  }}
  draw();
}});

[fCluster, fSource, fDomain, fAge].forEach(el => el.addEventListener("input", draw));
fConf.addEventListener("input", () => {{ fConfVal.textContent = parseFloat(fConf.value).toFixed(2); draw(); }});
btnEdges.addEventListener("click", () => {{ showEdges = !showEdges; btnEdges.classList.toggle("active", showEdges); draw(); }});
window.addEventListener("resize", draw);
draw();
</script>
</body>
</html>"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(doc, encoding="utf-8")


def build_memory_topology(
    atlas_db: Path | None,
    vec_db: Path | None,
    ladybug_dir: Path | None,
    out_html: Path | None = None,
    *,
    max_nodes: int = 1500,
) -> dict[str, Any]:
    """Builds read-only memory topology using strict stored vectors (zero centroid faking), HDBSCAN & t-SNE."""
    rows = _load_active_nodes_ro(atlas_db, max_nodes=max_nodes)
    resolved_vec_db = vec_db
    if resolved_vec_db is None and atlas_db is not None:
        for cand in (atlas_db.parent / "qdrant" / "metadata.sqlite", atlas_db.parent / "usearch_meta.db"):
            if cand.is_file():
                resolved_vec_db = cand
                break

    dim = _detect_vec_dim_ro(resolved_vec_db, default_dim=512)
    vectors, kept_idx, missing_excluded = load_vectors_strict_ro(rows, resolved_vec_db, dim=dim)
    kept_rows = [rows[i] for i in kept_idx]
    n = len(kept_rows)

    if n < 2:
        summary = _json_clean({
            "status": "insufficient_vectors" if rows else "empty",
            "n_raw_rows": len(rows),
            "n_nodes": n,
            "n_edges": 0,
            "knn_edges": 0,
            "ladybug_edges": 0,
            "missing_vectors_excluded": missing_excluded,
            "n_clusters": 0,
            "noise_points": n,
            "silhouette": None,
            "trustworthiness": None,
            "continuity": None,
            "modularity_q": None,
            "domain_purity": None,
            "out_html": str(out_html) if out_html is not None else None,
        })
        if out_html is not None:
            _render_topology_html(out_html, kept_rows, np.zeros((n, 2), dtype=np.float64), np.full(n, -1, dtype=int), [], summary)
        return summary

    edges, knn_edges, ladybug_edges = _build_edges_ro(kept_rows, vectors, ladybug_dir)

    if n >= 10:
        min_cs = max(5, min(15, n // 20))
        try:
            labels = HDBSCAN(metric="cosine", min_cluster_size=min_cs, copy=True).fit_predict(vectors)
        except TypeError:
            labels = HDBSCAN(metric="cosine", min_cluster_size=min_cs).fit_predict(vectors)
    else:
        labels = np.zeros(n, dtype=int)

    if n >= 10:
        perp = min(30, max(5, (n - 1) // 3))
        coords = TSNE(
            n_components=2,
            init="pca" if vectors.shape[1] >= 2 else "random",
            metric="cosine" if n >= 15 else "euclidean",
            random_state=42,
            perplexity=perp,
        ).fit_transform(vectors)
    elif n >= 3 and vectors.shape[1] >= 2:
        coords = PCA(n_components=2, random_state=42).fit_transform(vectors)
    else:
        coords = np.column_stack([np.arange(n, dtype=np.float64), np.zeros(n, dtype=np.float64)])

    non_noise = labels >= 0
    unique_clusters = sorted({int(c) for c in labels if int(c) >= 0})
    sil: float | None = None
    if len(unique_clusters) >= 2 and 3 <= int(np.sum(non_noise)) < n + 1 and len(unique_clusters) < int(np.sum(non_noise)):
        try:
            sil = float(silhouette_score(vectors[non_noise], labels[non_noise], metric="cosine"))
        except ValueError:
            sil = None

    k_nb = min(10, max(1, (n - 1) // 2))
    tw: float | None = None
    cont: float | None = None
    if n >= 4 and 2 * k_nb < n:
        try:
            tw = float(trustworthiness(vectors, coords, n_neighbors=k_nb, metric="cosine"))
        except ValueError:
            tw = None
        cont = _compute_continuity(vectors, coords, n_neighbors=k_nb)

    mod_q = _compute_modularity_q(n, edges, labels)
    purity = _compute_domain_purity(kept_rows, labels)

    summary = _json_clean({
        "status": "ok",
        "n_raw_rows": len(rows),
        "n_nodes": n,
        "vector_dim": dim,
        "n_edges": len(edges),
        "knn_edges": knn_edges,
        "ladybug_edges": ladybug_edges,
        "missing_vectors_excluded": missing_excluded,
        "n_clusters": len(unique_clusters),
        "noise_points": int(np.sum(labels == -1)),
        "silhouette": round(sil, 4) if sil is not None else None,
        "trustworthiness": round(tw, 4) if tw is not None else None,
        "continuity": round(cont, 4) if cont is not None else None,
        "modularity_q": round(mod_q, 4) if mod_q is not None else None,
        "domain_purity": round(purity, 4) if purity is not None else None,
        "out_html": str(out_html) if out_html is not None else None,
    })

    if out_html is not None:
        _render_topology_html(out_html, kept_rows, coords, labels, edges, summary)

    return summary


__all__ = ["build_memory_topology", "load_vectors_strict_ro"]
