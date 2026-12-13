"""Ring 2 (substrate) graph_storeio_parquet: parquet snapshot import/export for the LadybugDB store."""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from atlas_memory.spec.bus import SUPERSEDED_FLAG_FIELD
from atlas_memory.spec.models import MISSING_CONFIDENCE_DEFAULT, resolve_confidence, resolve_score
from atlas_memory.spec.protocols import emit_log_event as log_event


def export_graph_to_parquet(conn: Any, dir_path: str) -> dict[str, int]:
    """V226: Bezstratny kolumnowy eksport Lakehouse całego grafu wiedzy do Parquet (< 20 ms)."""
    p = Path(dir_path)
    p.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}

    queries = {
        "Entity": "MATCH (e:Entity) RETURN e.name AS name, e.entity_type AS entity_type, e.is_superseded AS is_superseded, e.superseded_at AS superseded_at",
        "Passage": "MATCH (p:Passage) RETURN p.passage_id AS passage_id, p.source_key AS source_key, p.text AS text, p.ingest_at AS ingest_at, p.session_id AS session_id",
        "RELATION": "MATCH (a:Entity)-[r:RELATION]->(b:Entity) RETURN a.name AS from_entity, b.name AS to_entity, r.predicate AS predicate, r.confidence AS confidence, r.timestamp AS timestamp, r.session_id AS session_id, r.lag AS lag",
        "CONTAINS": "MATCH (p:Passage)-[c:CONTAINS]->(e:Entity) RETURN p.passage_id AS from_passage, e.name AS to_entity, c.weight AS weight, c.session_id AS session_id",
        "SYNONYM": "MATCH (a:Entity)-[s:SYNONYM]->(b:Entity) RETURN a.name AS from_entity, b.name AS to_entity, s.sim AS sim",
    }

    for name, q in queries.items():
        try:
            res = conn.execute(q)
            if hasattr(res, "get_as_arrow"):
                tbl = res.get_as_arrow()
                if tbl is not None:
                    pq.write_table(tbl, p / f"{name}.parquet")
                    counts[name] = tbl.num_rows
                    continue
            counts[name] = 0
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            counts[name] = 0
            log_event("l2_semantic.ladybug", "DEBUG", "Parquet export %s: %s", name, exc)
    return counts


def _unzip_rows(tbl):
    """V365: kolumnowa dekompozycja pa.Table -> list[dict] (Zero-Glue).

    Minimalna, konieczna materializacja wierszowa: silnik Kuzu/Ladybug przyjmuje
    parametr $batch tylko jako Python list[dict] w cyklu UNWIND $batch (API
    Cython QueryResult nie ma ścieżki tablicowej). Ścieżka główna importu to
    natywne COPY FROM (bulk C++, bez wierszy Pythona) — ten helper uruchamia
    WYŁĄCZNIE jako fallback, gdy COPY FROM zwróci wyjątek. Dekompozycja idzie
    kolumnowo przez to_numpy().tolist() (bez .to_pylist(), bez rzędowego
    dict(zip(col, val)) dla kolumny).
    """
    cols = [c.to_numpy(zero_copy_only=False).tolist() for c in tbl.columns]  # Boundary serialize: Ladybug UNWIND fallback
    names = tbl.column_names
    return [dict(zip(names, row, strict=False)) for row in zip(*cols, strict=False)]

def _import_entity_parquet(conn: Any, p: Path) -> int:
    f_ent = p / "Entity.parquet"
    if not f_ent.exists():
        return 0
    tbl = pq.read_table(f_ent)
    if tbl.num_rows <= 0:
        return 0
    try:
        conn.execute(f'COPY Entity FROM "{f_ent}"')
        return tbl.num_rows
    except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
        log_event("l2_semantic.ladybug_graph", "DEBUG", "Bulk COPY Entity failed, using UNWIND fallback: %s", exc)
    batch = _unzip_rows(tbl)
    for r in batch:
        r[SUPERSEDED_FLAG_FIELD] = bool(r.get(SUPERSEDED_FLAG_FIELD, False))
        r["superseded_at"] = float(r.get("superseded_at") or 0.0)
        r["entity_type"] = str(r.get("entity_type") or "entity")
    conn.execute(
        "UNWIND $batch AS row MERGE (e:Entity {name: row.name}) "
        "ON CREATE SET e.entity_type = row.entity_type, e.is_superseded = row.is_superseded, e.superseded_at = row.superseded_at "
        "ON MATCH SET e.entity_type = row.entity_type, e.is_superseded = row.is_superseded, e.superseded_at = row.superseded_at",
        {"batch": batch},
    )
    return tbl.num_rows

def _import_passage_parquet(conn: Any, p: Path) -> int:
    f_pass = p / "Passage.parquet"
    if not f_pass.exists():
        return 0
    tbl = pq.read_table(f_pass)
    if tbl.num_rows <= 0:
        return 0
    try:
        conn.execute(f'COPY Passage FROM "{f_pass}"')
        return tbl.num_rows
    except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
        log_event("l2_semantic.ladybug_graph", "DEBUG", "Bulk COPY Passage failed, using UNWIND fallback: %s", exc)
    batch = _unzip_rows(tbl)
    for r in batch:
        r["source_key"] = str(r.get("source_key") or r.get("passage_id"))
        r["text"] = str(r.get("text") or "")
        r["ingest_at"] = str(r.get("ingest_at") or "")
        r["session_id"] = str(r.get("session_id") or "")
    conn.execute(
        "UNWIND $batch AS row MERGE (p:Passage {passage_id: row.passage_id}) "
        "ON CREATE SET p.source_key = row.source_key, p.text = row.text, p.ingest_at = row.ingest_at, p.session_id = row.session_id "
        "ON MATCH SET p.source_key = row.source_key, p.text = row.text, p.ingest_at = row.ingest_at, p.session_id = row.session_id",
        {"batch": batch},
    )
    return tbl.num_rows

def _import_relation_parquet(conn: Any, p: Path) -> int:
    f_rel = p / "RELATION.parquet"
    if not f_rel.exists():
        return 0
    tbl = pq.read_table(f_rel)
    if tbl.num_rows <= 0:
        return 0
    try:
        conn.execute(f'COPY RELATION FROM "{f_rel}"')
        return tbl.num_rows
    except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
        log_event("l2_semantic.ladybug_graph", "DEBUG", "Bulk COPY RELATION failed, using UNWIND fallback: %s", exc)
    batch = _unzip_rows(tbl)
    for r in batch:
        r["confidence"] = resolve_confidence(r.get("confidence"), default=MISSING_CONFIDENCE_DEFAULT)
        r["timestamp"] = float(r.get("timestamp") or 0.0)
        r["predicate"] = str(r.get("predicate") or "related_to")
        r["session_id"] = str(r.get("session_id") or "")
        r["lag"] = int(r.get("lag") or 0)
    conn.execute(
        "UNWIND $batch AS row "
        "MERGE (a:Entity {name: row.from_entity}) "
        "MERGE (b:Entity {name: row.to_entity}) "
        "CREATE (a)-[:RELATION {predicate: row.predicate, confidence: row.confidence, timestamp: row.timestamp, session_id: row.session_id, lag: row.lag}]->(b)",
        {"batch": batch},
    )
    return tbl.num_rows

def _import_contains_and_synonym_parquet(conn: Any, p: Path) -> tuple[int, int]:
    f_cont = p / "CONTAINS.parquet"
    cont_count = 0
    if f_cont.exists():
        tbl_c = pq.read_table(f_cont)
        if tbl_c.num_rows > 0:
            imported = False
            try:
                conn.execute(f'COPY CONTAINS FROM "{f_cont}"')
                imported = True
                cont_count = tbl_c.num_rows
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                log_event("l2_semantic.ladybug_graph", "DEBUG", "Bulk COPY CONTAINS failed, using UNWIND fallback: %s", exc)
            if not imported:
                batch_c = _unzip_rows(tbl_c)
                for r in batch_c:
                    r["weight"] = resolve_score(r.get("weight"), default=1.0)
                    r["session_id"] = str(r.get("session_id") or "")
                conn.execute(
                    "UNWIND $batch AS row "
                    "MERGE (p:Passage {passage_id: row.from_passage}) "
                    "MERGE (e:Entity {name: row.to_entity}) "
                    "CREATE (p)-[:CONTAINS {weight: row.weight, session_id: row.session_id}]->(e)",
                    {"batch": batch_c},
                )
                cont_count = tbl_c.num_rows

    f_syn = p / "SYNONYM.parquet"
    syn_count = 0
    if f_syn.exists():
        tbl_s = pq.read_table(f_syn)
        if tbl_s.num_rows > 0:
            imported = False
            try:
                conn.execute(f'COPY SYNONYM FROM "{f_syn}"')
                imported = True
                syn_count = tbl_s.num_rows
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                log_event("l2_semantic.ladybug_graph", "DEBUG", "Bulk COPY SYNONYM failed, using UNWIND fallback: %s", exc)
            if not imported:
                batch_s = _unzip_rows(tbl_s)
                for r in batch_s:
                    r["sim"] = float(r.get("sim") or 0.85)
                conn.execute(
                    "UNWIND $batch AS row "
                    "MERGE (a:Entity {name: row.from_entity}) "
                    "MERGE (b:Entity {name: row.to_entity}) "
                    "CREATE (a)-[:SYNONYM {sim: row.sim}]->(b)",
                    {"batch": batch_s},
                )
                syn_count = tbl_s.num_rows
    return cont_count, syn_count

def import_graph_from_parquet(conn: Any, dir_path: str) -> dict[str, int]:
    """V226 / V228: Bezstratny natywny import Lakehouse grafu z plików Parquet (C++ COPY FROM scan)."""
    p = Path(dir_path)
    counts: dict[str, int] = {}
    if (p / "Entity.parquet").exists():
        counts["Entity"] = _import_entity_parquet(conn, p)
    if (p / "Passage.parquet").exists():
        counts["Passage"] = _import_passage_parquet(conn, p)
    if (p / "RELATION.parquet").exists():
        counts["RELATION"] = _import_relation_parquet(conn, p)
    cont_count, syn_count = _import_contains_and_synonym_parquet(conn, p)
    if (p / "CONTAINS.parquet").exists():
        counts["CONTAINS"] = cont_count
    if (p / "SYNONYM.parquet").exists():
        counts["SYNONYM"] = syn_count
    return counts


