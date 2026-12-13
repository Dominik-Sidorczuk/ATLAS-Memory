"""Ring 2 (substrate): the Arrow layer of the typed bus (SOTA 2028).

Ring 0 (``atlas_memory.spec.bus``) owns the contracts only (``CausalEdge``, the predicate
vocabulary, the polarity sign); this module owns the columnar projection of those contracts:

* Arrow schemas               -- ``CAUSAL_EDGE_ARROW_SCHEMA`` and ``KV_SNAPSHOT_ARROW_SCHEMA``
  for bulk/columnar traffic (``pa.Table`` end to end; zero row-tuple unpacking);
* ``causal_edges_to_arrow`` / ``causal_edge_columns`` -- the ONE producers of the edge table;
  loose rows (tuple/dict) are rejected with ``TypeError``;
* ``causal_edges_from_graph`` -- canonical graph-to-Arrow adapter (graph edge objects to
  columns; an empty graph yields ``schema.empty_table()``; no invented weight, no ``c or 0.5``).

Substrate may import Ring 0; Ring 0 stays free of Arrow.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import Any, Final

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from atlas_memory.spec import text as native_json
from atlas_memory.spec.bus import (
    INHIBITING_PREDICATES,
    POSITIVE_PREDICATES,
    CausalEdge,
    EpistemicStatus,
    causal_polarity,
)
from atlas_memory.spec.protocols import bind_causal_edge_arrow_codec as _bind_causal_edge_arrow_codec

CAUSAL_EDGE_ARROW_SCHEMA: Final[pa.Schema] = pa.schema(
    [
        pa.field("source", pa.string(), nullable=False),
        pa.field("target", pa.string(), nullable=False),
        pa.field("weight", pa.float32(), nullable=False),
        pa.field("predicate", pa.string(), nullable=False),
        pa.field("polarity", pa.int8(), nullable=False),
    ]
)

KV_SNAPSHOT_ARROW_SCHEMA: Final[pa.Schema] = pa.schema(
    [
        pa.field("key", pa.string(), nullable=False),
        pa.field("value_json", pa.string(), nullable=False),
        pa.field("confidence", pa.float32(), nullable=False),
        pa.field("epistemic_status", pa.string(), nullable=False),
        pa.field("claim_source", pa.string(), nullable=False),
        pa.field("session_id", pa.string(), nullable=False),
        pa.field("timestamp", pa.float64(), nullable=False),
    ]
)

CANDIDATE_SOA_ARROW_SCHEMA: Final[pa.Schema] = pa.schema(
    [
        pa.field("key", pa.string(), nullable=False),
        pa.field("subject", pa.string(), nullable=False),
        pa.field("predicate", pa.string(), nullable=False),
        pa.field("object", pa.string(), nullable=False),
        pa.field("source", pa.string(), nullable=False),
        pa.field("source_type", pa.string(), nullable=False),
        pa.field("epistemic_status", pa.string(), nullable=False),
        pa.field("raw_dense", pa.float32(), nullable=False),
        pa.field("raw_bm25", pa.float32(), nullable=False),
        pa.field("raw_ppr", pa.float32(), nullable=False),
        pa.field("fused_score", pa.float32(), nullable=False),
        pa.field("confidence", pa.float32(), nullable=False),
        pa.field("timestamp", pa.float64(), nullable=False),
        pa.field("cpof_severity", pa.float32(), nullable=False),
        pa.field("token_count", pa.int32(), nullable=False),
        pa.field("channel_mask", pa.uint8(), nullable=False),
    ]
)


def causal_edges_to_arrow(edges: Iterable[CausalEdge] | pa.Table) -> pa.Table:
    """Build the canonical edge table from typed structs or pass through a conforming table.

    Loose rows (tuple/dict) are rejected on purpose: producers must carry the predicate
    or the sign is lost -- exactly the regression that made INHIBITS behave like CAUSES.
    """
    if isinstance(edges, pa.Table):
        missing = [name for name in CAUSAL_EDGE_ARROW_SCHEMA.names if name not in edges.column_names]
        if missing:
            raise ValueError(f"causal edge table missing columns: {missing}")
        return edges.cast(CAUSAL_EDGE_ARROW_SCHEMA, safe=False)
    sources: list[str] = []
    targets: list[str] = []
    weights: list[float] = []
    predicates: list[str] = []
    polarities: list[int] = []
    for edge in edges:
        if not isinstance(edge, CausalEdge):
            raise TypeError(f"loose causal row not allowed on the typed bus: {type(edge).__name__}")
        source, target, weight, predicate = edge.source, edge.target, edge.weight, edge.predicate
        if not source or not target or source == target:
            continue
        sources.append(source)
        targets.append(target)
        weights.append(max(0.0, min(1.0, float(weight))))
        predicates.append(predicate or "CAUSES")
        polarities.append(int(edge.polarity if edge.polarity is not None else causal_polarity(predicate)))
    return pa.table(
        {
            "source": pa.array(sources, pa.string()),
            "target": pa.array(targets, pa.string()),
            "weight": pa.array(weights, pa.float32()),
            "predicate": pa.array(predicates, pa.string()),
            "polarity": pa.array(polarities, pa.int8()),
        },
        schema=CAUSAL_EDGE_ARROW_SCHEMA,
    )


def causal_edge_columns(
    sources: Sequence[str] | np.ndarray,
    targets: Sequence[str] | np.ndarray,
    weights: Sequence[float] | np.ndarray,
    predicates: Sequence[str] | np.ndarray,
) -> pa.Table:
    """Build the canonical edge table from parallel COLUMNS (never from row tuples).

    One producer, one cast: the polarity column is derived from the predicate vocabulary in
    Arrow, so ``INHIBITS``/``MITIGATES`` can never arrive as a positive Noisy-OR parent, and an
    unknown predicate raises instead of silently becoming a ``+1`` activator.
    """
    src_arr = pa.array([str(v or "") for v in sources], pa.string())
    dst_arr = pa.array([str(v or "") for v in targets], pa.string())
    pred_arr = pa.array([str(v or "").strip().upper() for v in predicates], pa.string())
    weight_arr = pa.array([float(v) for v in weights], pa.float64())
    if not (len(src_arr) == len(dst_arr) == len(pred_arr) == len(weight_arr)):
        raise ValueError("causal edge columns must share one length")
    keep = pc.and_(
        pc.and_(pc.greater(pc.utf8_length(src_arr), 0), pc.greater(pc.utf8_length(dst_arr), 0)),
        pc.not_equal(src_arr, dst_arr),
    )
    src_arr, dst_arr, pred_arr, weight_arr = (
        arr.filter(keep) for arr in (src_arr, dst_arr, pred_arr, weight_arr)
    )
    known = pa.array(sorted(POSITIVE_PREDICATES | INHIBITING_PREDICATES), pa.string())
    known_mask = pc.is_in(pred_arr, value_set=known)
    if len(pred_arr) and not pc.all(known_mask).as_py():
        offender = pc.filter(pred_arr, pc.invert(known_mask))[0].as_py()
        raise ValueError(f"unknown causal predicate: {offender!r}")
    polarity = pc.cast(
        pc.if_else(
            pc.is_in(pred_arr, value_set=pa.array(sorted(INHIBITING_PREDICATES), pa.string())),
            pa.scalar(-1, pa.int8()),
            pa.scalar(1, pa.int8()),
        ),
        pa.int8(),
    )
    return pa.table(
        {
            "source": src_arr,
            "target": dst_arr,
            "weight": pc.cast(
                pc.min_element_wise(pc.max_element_wise(weight_arr, pa.scalar(0.0)), pa.scalar(1.0)),
                pa.float32(),
            ),
            "predicate": pred_arr,
            "polarity": polarity,
        },
        schema=CAUSAL_EDGE_ARROW_SCHEMA,
    )


def causal_edges_from_graph(
    graph_store: Any,
    focus_nodes: Sequence[str] = (),
    limit: int = 0,
    *,
    excluded_prefixes: Sequence[str] = (),
) -> pa.Table:
    """Canonical graph-to-Arrow adapter: graph edge objects directly to typed table columns.

    Ring 3 may supply focus/boundary logic, but it may not publish row tuples. ``limit`` is
    applied after predicate and endpoint filtering to preserve the strongest traversal results.
    """
    graph = getattr(graph_store, "nx_graph", None) if graph_store is not None else None
    if graph is None or not hasattr(graph, "edges"):
        return CAUSAL_EDGE_ARROW_SCHEMA.empty_table()
    allowed = POSITIVE_PREDICATES | INHIBITING_PREDICATES
    blockers = tuple(str(prefix) for prefix in excluded_prefixes if str(prefix))
    sources: list[str] = []
    targets: list[str] = []
    weights: list[float] = []
    predicates: list[str] = []
    seen: set[tuple[str, str]] = set()

    def collect(source: Any, target: Any, data: Any) -> bool:
        if not hasattr(data, "get"):
            return False
        source_name, target_name = str(source or "").strip(), str(target or "").strip()
        predicate = str(data.get("predicate") or data.get("relation") or "").strip().upper()
        if (
            not source_name
            or not target_name
            or source_name == target_name
            or predicate not in allowed
            or source_name.startswith(blockers)
            or target_name.startswith(blockers)
            or (source_name, target_name) in seen
        ):
            return False
        seen.add((source_name, target_name))
        raw_weight = data.get("confidence")
        if raw_weight is None:
            raw_weight = data.get("weight")
        if raw_weight is None:
            weight = 0.60
        else:
            try:
                weight = float(raw_weight)
            except (TypeError, ValueError):
                weight = 0.60
        if not math.isfinite(weight):
            weight = 0.60
        sources.append(source_name)
        targets.append(target_name)
        weights.append(max(0.0, min(1.0, weight)))
        predicates.append(predicate)
        return limit > 0 and len(sources) >= limit

    def traverse(node: Any, edge_type: str) -> bool:
        if node not in graph:
            return False
        edge_method = getattr(graph, f"{edge_type}_edges", None)
        if edge_method is None:
            return False
        for item in edge_method(node, data=True):
            source, target, data = item
            if collect(source, target, data):
                return True
        return False

    seeds = [str(node).strip() for node in focus_nodes if str(node).strip()]
    if seeds:
        visited = set(seeds)
        frontier = [node for node in seeds if node in graph]
        for _hop in range(2):
            next_frontier: set[str] = set()
            for node in frontier:
                stop = traverse(node, "in") or traverse(node, "out")
                if stop:
                    return causal_edge_columns(sources, targets, weights, predicates)
                if node in graph:
                    next_frontier.update(str(peer) for peer in graph.predecessors(node))
                    next_frontier.update(str(peer) for peer in graph.successors(node))
            frontier = sorted(next_frontier - visited)
            visited.update(frontier)
    else:
        for source, target, data in graph.edges(data=True):
            if collect(source, target, data):
                break
    return causal_edge_columns(sources, targets, weights, predicates)


def causal_edges_from_arrow(table: pa.Table) -> tuple[CausalEdge, ...]:
    """Decode a canonical ``CAUSAL_EDGE_ARROW_SCHEMA`` table into frozen ``CausalEdge`` structs."""
    if not isinstance(table, pa.Table) or table.num_rows == 0:
        return ()
    src_col = table.column("source")
    dst_col = table.column("target")
    w_col = table.column("weight")
    pred_col = table.column("predicate")
    pol_col = table.column("polarity") if "polarity" in table.column_names else None
    out: list[CausalEdge] = []
    for i in range(table.num_rows):
        pol_val = pol_col[i].as_py() if pol_col is not None else None
        out.append(
            CausalEdge(
                source=str(src_col[i].as_py()),
                target=str(dst_col[i].as_py()),
                weight=max(0.0, min(1.0, float(w_col[i].as_py()))),
                predicate=str(pred_col[i].as_py()),
                polarity=int(pol_val) if pol_val is not None else None,
            )
        )
    return tuple(out)


def candidate_soa_to_arrow(batch: Any) -> pa.Table:
    """Zero-copy projection of ``CandidateSoABatch`` columns into ``CANDIDATE_SOA_ARROW_SCHEMA``."""
    n = len(batch) if batch is not None else 0
    if n == 0:
        return CANDIDATE_SOA_ARROW_SCHEMA.empty_table()
    fused_src = getattr(batch, "fused_scores", None)
    fused_arr = (
        np.asarray(fused_src, dtype=np.float32)
        if fused_src is not None and len(fused_src) == n
        else np.zeros(n, dtype=np.float32)
    )
    return pa.table(
        {
            "key": pa.array([str(x or "") for x in batch.keys], type=pa.string()),
            "subject": pa.array([str(x or "") for x in (batch.subjects or batch.keys)], type=pa.string()),
            "predicate": pa.array([str(x or "stated_memory") for x in (batch.predicates or ["stated_memory"] * n)], type=pa.string()),
            "object": pa.array([str(x or "") for x in (batch.objects or [""] * n)], type=pa.string()),
            "source": pa.array([str(x or "retrieval") for x in (batch.sources or ["retrieval"] * n)], type=pa.string()),
            "source_type": pa.array([str(x or "user_explicit") for x in (batch.source_types or ["user_explicit"] * n)], type=pa.string()),
            "epistemic_status": pa.array([str(x or "active") for x in (batch.epistemic_statuses or ["active"] * n)], type=pa.string()),
            "raw_dense": pa.array(np.asarray(batch.raw_dense, dtype=np.float32), type=pa.float32()),
            "raw_bm25": pa.array(np.asarray(batch.raw_bm25, dtype=np.float32), type=pa.float32()),
            "raw_ppr": pa.array(np.asarray(batch.raw_ppr, dtype=np.float32), type=pa.float32()),
            "fused_score": pa.array(fused_arr, type=pa.float32()),
            "confidence": pa.array(np.asarray(batch.confidences, dtype=np.float32), type=pa.float32()),
            "timestamp": pa.array(np.asarray(batch.timestamps, dtype=np.float64), type=pa.float64()),
            "cpof_severity": pa.array(np.asarray(batch.cpof_severities, dtype=np.float32), type=pa.float32()),
            "token_count": pa.array(np.asarray(batch.token_counts, dtype=np.int32), type=pa.int32()),
            "channel_mask": pa.array(np.asarray(batch.channel_mask, dtype=np.uint8), type=pa.uint8()),
        },
        schema=CANDIDATE_SOA_ARROW_SCHEMA,
    )


_bind_causal_edge_arrow_codec(
    builder=causal_edges_to_arrow,
    decoder=causal_edges_from_arrow,
)


def decode_kv_snapshot_value(raw_val: Any) -> str:
    """Decodes JSON-quoted string values stored in ``KV_SNAPSHOT_ARROW_SCHEMA``."""
    s = str(raw_val or "").strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        try:
            parsed = native_json.loads(s)
            if isinstance(parsed, str):
                return parsed.strip()
        except (ValueError, TypeError):
            return s
    return s


def kv_rows_to_arrow(rows: Sequence[dict[str, Any]]) -> pa.Table:  # Boundary I/O: KV row dict -> Arrow snapshot
    """Projects KV candidate mappings into canonical ``KV_SNAPSHOT_ARROW_SCHEMA``."""
    keys, vals, confs, statuses, srcs, sids, tss = [], [], [], [], [], [], []
    for r in rows:
        if r is None or not r.get("key"):
            continue
        keys.append(str(r["key"]))
        raw_v = r.get("value", "")
        vals.append(raw_v if isinstance(raw_v, str) else native_json.dumps_str(raw_v, default=str, ensure_ascii=False))
        raw_c = r.get("confidence")
        confs.append(float(raw_c) if raw_c is not None else 0.7)
        statuses.append(str(r.get("epistemic_status") or EpistemicStatus.ACTIVE.value))
        srcs.append(str(r.get("source_type") or r.get("source") or "agent_inference"))
        sids.append(str(r.get("session_id") or "default"))
        tss.append(float(r.get("timestamp") or 0.0))
    if not keys:
        return KV_SNAPSHOT_ARROW_SCHEMA.empty_table()
    return pa.table(
        {
            "key": pa.array(keys, pa.string()), "value_json": pa.array(vals, pa.string()),
            "confidence": pa.array(confs, pa.float32()), "epistemic_status": pa.array(statuses, pa.string()),
            "claim_source": pa.array(srcs, pa.string()), "session_id": pa.array(sids, pa.string()),
            "timestamp": pa.array(tss, pa.float64()),
        },
        schema=KV_SNAPSHOT_ARROW_SCHEMA,
    )


def filter_kv_snapshot_arrow(
    table: pa.Table,
    *,
    min_ts: float | None = None,
    excluded_prefixes: tuple[str, ...] = ("atlas:", "module:", "sop:", "sleep-", "watermark:", "schema:mdl:"),
    key_predicate: Any | None = None,
) -> pa.Table:
    """Filters ``KV_SNAPSHOT_ARROW_SCHEMA`` table by prefix, timestamp, and optional key predicate."""
    if table.num_rows == 0:
        return table
    key_col, ts_col = table.column("key"), table.column("timestamp")
    keep_idx = [
        i for i in range(table.num_rows)
        if (k := str(key_col[i].as_py() or ""))
        and not k.startswith(excluded_prefixes)
        and (min_ts is None or float(ts_col[i].as_py() or 0.0) > float(min_ts))
        and (key_predicate is None or key_predicate(k))
    ]
    return table.take(keep_idx) if keep_idx else KV_SNAPSHOT_ARROW_SCHEMA.empty_table()


__all__ = [
    "CANDIDATE_SOA_ARROW_SCHEMA",
    "CAUSAL_EDGE_ARROW_SCHEMA",
    "KV_SNAPSHOT_ARROW_SCHEMA",
    "candidate_soa_to_arrow",
    "causal_edge_columns",
    "causal_edges_from_arrow",
    "causal_edges_from_graph",
    "causal_edges_to_arrow",
    "decode_kv_snapshot_value",
    "filter_kv_snapshot_arrow",
    "kv_rows_to_arrow",
]
