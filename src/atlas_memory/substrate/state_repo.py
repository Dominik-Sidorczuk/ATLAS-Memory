"""Ring 2 (substrate): SQLite WAL Connection Manager, State Repository, FTS5 & Saga Intents."""
from __future__ import annotations

import contextlib
import hashlib
import re
import sqlite3
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pyarrow as pa

from atlas_memory.math.inference import beta_source_trust_stats, update_source_trust_beta
from atlas_memory.spec import text as native_json
from atlas_memory.spec.bus import EpistemicStatus, resolve_epistemic_status
from atlas_memory.spec.constants import CONTROL_PLANE_PREFIXES, SOURCE_TRUST_PRIOR_ALPHA, SOURCE_TRUST_PRIOR_BETA
from atlas_memory.spec.contracts import SourceTrustRecord
from atlas_memory.spec.models import MemoryRecord, contradiction_falsifier, normalize_eav_key
from atlas_memory.spec.protocols import emit_log_event as log_event
from atlas_memory.spec.protocols import get_telemetry_sink
from atlas_memory.spec.text import QUERY_META_STOPWORDS, normalize_stored_text, validate_sql_identifier
from atlas_memory.substrate.arrow_causal import KV_SNAPSHOT_ARROW_SCHEMA

_CONTROL_PLANE_KEY_EXCLUSION_SQL = " AND ".join(f"key NOT LIKE '{p}%'" for p in CONTROL_PLANE_PREFIXES)
_CONTROL_PLANE_S_KEY_EXCLUSION_SQL = " AND ".join(f"s.key NOT LIKE '{p}%'" for p in CONTROL_PLANE_PREFIXES)


def init_state_variables_schema(conn: sqlite3.Connection) -> None:
    """Initializes tables, indexes, FTS5 virtual table, and sync triggers for state variables."""
    conn.execute("""
        CREATE TABLE IF NOT EXISTS state_variables (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL,
            confidence REAL NOT NULL,
            timestamp REAL NOT NULL,
            metadata TEXT,
            value_hash TEXT,
            falsifier TEXT,
            reach TEXT,
            derivation_envelope TEXT,
            epistemic_status TEXT DEFAULT 'active',
            subject TEXT,
            predicate TEXT
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_state_variables_timestamp ON state_variables (timestamp DESC);")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_state_variables_lower_key ON state_variables (LOWER(key));")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_state_variables_status_ts ON state_variables (epistemic_status, timestamp DESC);")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS source_trust (
            source_id TEXT PRIMARY KEY,
            alpha REAL NOT NULL,
            beta REAL NOT NULL,
            corroborations INTEGER NOT NULL DEFAULT 0,
            falsifications INTEGER NOT NULL DEFAULT 0,
            updated_at REAL NOT NULL
        )
    """)
    conn.execute("""
        CREATE VIRTUAL TABLE IF NOT EXISTS state_variables_fts USING fts5(
            key,
            value,
            tokenize='unicode61'
        )
    """)
    conn.execute("""
        CREATE TRIGGER IF NOT EXISTS state_variables_ai AFTER INSERT ON state_variables BEGIN
            INSERT INTO state_variables_fts(key, value) VALUES (new.key, new.value);
        END;
    """)
    conn.execute("""
        CREATE TRIGGER IF NOT EXISTS state_variables_ad AFTER DELETE ON state_variables BEGIN
            DELETE FROM state_variables_fts WHERE key = old.key;
        END;
    """)
    conn.execute("""
        CREATE TRIGGER IF NOT EXISTS state_variables_au AFTER UPDATE ON state_variables BEGIN
            DELETE FROM state_variables_fts WHERE key = old.key;
            INSERT INTO state_variables_fts(key, value) VALUES (new.key, new.value);
        END;
    """)

    _init_fts_and_triggers(conn)
    with contextlib.closing(conn.cursor()) as cursor:
        _migrate_columns_and_hashes(cursor)
        _backfill_epistemic_envelopes(cursor)

def _init_fts_and_triggers(conn: sqlite3.Connection) -> None:
    try:
        with contextlib.closing(conn.cursor()) as cur_fts:
            cur_fts.execute("SELECT count(*) AS c FROM state_variables_fts")
            if cur_fts.fetchone()["c"] == 0:
                cur_fts.execute("SELECT count(*) AS c FROM state_variables")
                if cur_fts.fetchone()["c"] > 0:
                    conn.execute("INSERT INTO state_variables_fts(key, value) SELECT key, value FROM state_variables")
    except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as fts_init_err:
        log_event("l2_semantic.repositories", "DEBUG", "FTS5 sync check error: %s", fts_init_err)

def _migrate_columns_and_hashes(cursor: sqlite3.Cursor) -> None:
    cursor.execute("PRAGMA table_info(state_variables)")
    sv_cols = {row["name"] for row in cursor.fetchall()}
    for col_name, col_type in (
        ("value_hash", "TEXT"),
        ("falsifier", "TEXT"),
        ("reach", "TEXT"),
        ("derivation_envelope", "TEXT"),
        ("epistemic_status", "TEXT DEFAULT 'active'"),
        ("subject", "TEXT"),
        ("predicate", "TEXT"),
    ):
        if col_name not in sv_cols:
            try:
                clean_col = validate_sql_identifier(col_name)
                cursor.execute(f"ALTER TABLE state_variables ADD COLUMN {clean_col} {col_type}")
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as col_err:
                log_event("l2_semantic.repositories", "DEBUG", "Failed adding %s to state_variables: %s", col_name, col_err)
    cursor.execute("SELECT key, value FROM state_variables WHERE value_hash IS NULL")
    for r in cursor.fetchall():
        v_raw = str(r["value"]) if r["value"] is not None else ""
        vh = hashlib.sha256(v_raw.encode("utf-8")).hexdigest()
        cursor.execute("UPDATE state_variables SET value_hash = ? WHERE key = ?", (vh, r["key"]))
    # V330-B (F-03): fizyczne kolumny EAV (subject, predicate) — regeneracja z metadata/key
    cursor.execute("SELECT key, metadata FROM state_variables WHERE subject IS NULL OR predicate IS NULL")
    for r in cursor.fetchall():
        k_str = str(r["key"] or "")
        raw_m = r["metadata"]
        meta_d: dict[str, Any] = {}
        # SQLite metadata TEXT parse boundary: tolerate legacy/malformed JSON rows.
        if isinstance(raw_m, str) and raw_m.strip():
            try:
                parsed_m = native_json.loads(raw_m)
                if isinstance(parsed_m, dict):
                    meta_d = parsed_m
            except (ValueError, TypeError, KeyError, AttributeError):
                meta_d = {}
        sub_s = str(meta_d.get("subject") or k_str)
        pred_s = str(meta_d.get("predicate") or (k_str.split(":", 1)[1] if ":" in k_str else "state_value"))
        cursor.execute(
            "UPDATE state_variables SET subject = ?, predicate = ? WHERE key = ?",
            (sub_s, pred_s, k_str),
        )

def _backfill_epistemic_envelopes(cursor: sqlite3.Cursor) -> None:
    cursor.execute(
        "SELECT key, confidence, timestamp, metadata, falsifier, reach, derivation_envelope "
        "FROM state_variables WHERE falsifier IS NULL OR reach IS NULL OR derivation_envelope IS NULL "
        "OR derivation_envelope NOT LIKE '%jepa_divergence%' "
        "OR derivation_envelope NOT LIKE '%telemetry_provenance%'"
    )
    for r in cursor.fetchall():
        k_str = str(r["key"] or "")
        conf_f = float(r["confidence"] if r["confidence"] is not None else 1.0)
        ts_f = float(r["timestamp"] if r["timestamp"] is not None else time.time())
        raw_m = r["metadata"]
        meta_d: dict[str, Any] = {}
        # SQLite metadata TEXT parse boundary: tolerate legacy/malformed JSON rows.
        if isinstance(raw_m, str) and raw_m.strip():
            try:
                parsed_m = native_json.loads(raw_m)
                if isinstance(parsed_m, dict):
                    meta_d = parsed_m
            except (ValueError, TypeError, KeyError, AttributeError) as exc:
                log_event("l2_semantic.repositories", "DEBUG", "Metadata JSON parse skipped for %s: %s", k_str, exc)
        sub_s = str(meta_d.get("subject") or (k_str.split(":", 1)[0] if ":" in k_str else k_str))
        pred_s = str(meta_d.get("predicate") or (k_str.split(":", 1)[1] if ":" in k_str else "state_value"))
        fals_val = r["falsifier"] or meta_d.get("falsifier") or contradiction_falsifier(sub_s, pred_s, conf_f)
        sess_s = str(meta_d.get("session_id") or "").strip()
        # R5-2: neutralna sesja (w tym hermes_persistent) => global_domain; ta sama
        # doktryna co kv_wal._set_state_internal oraz write_pipeline reach assignment.
        is_neutral_sess = sess_s.lower() in ("", "default", "hermes_default", "global", "hermes_persistent")
        is_global_k = k_str.startswith(("rule:", "concept:", "hermes:", "axiom:", "sop:", "domain:")) or bool(meta_d.get("durable"))
        reach_val = r["reach"] or meta_d.get("reach") or (
            f"session:{sess_s}" if (sess_s and not is_neutral_sess and not is_global_k) else "global_domain"
        )
        deriv_val = r["derivation_envelope"]
        env_obj: dict[str, Any] = {}
        if deriv_val:
            try:
                parsed_env = native_json.loads(deriv_val) if isinstance(deriv_val, str) else deriv_val
                if hasattr(parsed_env, "items"):
                    env_obj = parsed_env
            except (ValueError, TypeError, KeyError, AttributeError) as exc:
                log_event("l2_semantic.repositories", "DEBUG", "Derivation envelope parse skipped for %s: %s", k_str, exc)
        if not env_obj:
            meta_env = meta_d.get("derivation_envelope")
            if hasattr(meta_env, "items"):
                env_obj = dict(meta_env)
            elif isinstance(meta_env, str):
                try:
                    env_obj = native_json.loads(meta_env)
                except (ValueError, TypeError, KeyError, AttributeError) as exc:
                    log_event("l2_semantic.repositories", "DEBUG", "Meta derivation envelope parse skipped for %s: %s", k_str, exc)
        if not env_obj:
            env_obj = {
                "ttt_step": 0,
                "ttt_step_energy": 0.0,
                "ttt_lifetime_energy": 0.0,
                "jepa_energy": 0.0,
                "jepa_divergence": 0.0,
                "source": str(meta_d.get("source_type") or "user_explicit"),
                "ts": ts_f,
                "telemetry_provenance": "uninitialized",
            }
        elif "telemetry_provenance" not in env_obj:
            is_meas = (float(env_obj.get("jepa_energy", 0.0) or 0.0) > 0.0 or int(env_obj.get("ttt_step", 0) or 0) > 0)
            env_obj["telemetry_provenance"] = "measured" if is_meas else "uninitialized"
        deriv_val = native_json.dumps_str(env_obj, default=str, ensure_ascii=False)
        cursor.execute(
            "UPDATE state_variables SET falsifier = ?, reach = ?, derivation_envelope = ? WHERE key = ?",
            (str(fals_val), str(reach_val), str(deriv_val), k_str),
        )

class ControlPlaneRepository:
    """Zarządza derywacjami epistemicznymi płaszczyzny sterowania i higieną bazy KV."""

    def __init__(self, row_to_dict_fn: Callable[[Any], dict[str, Any]] | None = None) -> None:
        self._row_to_dict_fn = row_to_dict_fn

    def _row_to_state_dict(self, row: Any) -> dict[str, Any]:
        if self._row_to_dict_fn is not None:
            return self._row_to_dict_fn(row)
        return {
            "key": row["key"],
            "value": row["value"],
            "confidence": float(row["confidence"]) if row["confidence"] is not None else 1.0,
            "timestamp": float(row["timestamp"]) if row["timestamp"] is not None else 0.0,
            "metadata": {},
        }

    def purge_stale_probe_keys(self, conn: sqlite3.Connection, prefixes: list[str]) -> int:
        """Purges test and probe keys matching given prefix patterns."""
        if not prefixes:
            raise ValueError("prefixes list must be explicitly provided to purge_stale_probe_keys")
        total_deleted = 0
        with contextlib.closing(conn.cursor()) as cursor:
            for prefix in prefixes:
                if "%" in prefix:
                    cursor.execute("DELETE FROM state_variables WHERE key LIKE ?", (prefix,))
                else:
                    cursor.execute("DELETE FROM state_variables WHERE key = ?", (prefix,))
                total_deleted += cursor.rowcount
        return total_deleted

    def batch_flag_stale_derivations(
        self,
        conn: sqlite3.Connection,
        current_ttt_step: int,
        step_delta_threshold: int = 50,
    ) -> list[str]:
        """Atomically flags active domain records with stale derivation epoch drift in control plane (O(1) I/O)."""
        curr_step = int(current_ttt_step)
        delta_thresh = int(step_delta_threshold)
        flagged_keys: list[str] = []
        with contextlib.closing(conn.cursor()) as cursor:
            cursor.execute(f"""
                SELECT key FROM state_variables
                WHERE COALESCE(epistemic_status, 'active') IN ('active', 'NEEDS_REVERIFICATION')
                  AND COALESCE(json_extract(metadata, '$.is_superseded'), 0) = 0
                  AND key NOT LIKE 'module:%'
                  AND key NOT LIKE 'sop:%'
                  AND {_CONTROL_PLANE_KEY_EXCLUSION_SQL}
                  AND derivation_envelope IS NOT NULL
                  AND derivation_envelope != ''
                  AND json_extract(derivation_envelope, '$.ttt_step') IS NOT NULL
                  AND (? - CAST(json_extract(derivation_envelope, '$.ttt_step') AS INTEGER)) >= ?
                  AND (metadata IS NULL
                       OR json_extract(metadata, '$.needs_revalidation') IS NULL
                       OR json_extract(metadata, '$.needs_revalidation') != 1)
            """, (curr_step, delta_thresh))
            rows = cursor.fetchall()
            flagged_keys = [str(r["key"] if hasattr(r, "keys") else r[0]) for r in rows]

            if flagged_keys:
                placeholders = ",".join("?" for _ in flagged_keys)
                cursor.execute(f"""
                    UPDATE state_variables
                    SET metadata = json_set(COALESCE(NULLIF(metadata, ''), '{{}}'), '$.needs_revalidation', json('true'))
                    WHERE key IN ({placeholders})
                """, flagged_keys)
        return flagged_keys

    def get_records_needing_revalidation(  # Boundary I/O: SQLite revalidation reader
        self,
        conn: sqlite3.Connection,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        """Retrieves top-K active domain records marked needs_revalidation=True sorted by importance * access."""
        eff_limit = max(1, min(int(limit), 50))
        with contextlib.closing(conn.cursor()) as cursor:
            cursor.execute(f"""
                SELECT key, value, confidence, timestamp, metadata, value_hash, falsifier, reach, derivation_envelope, epistemic_status
                FROM state_variables
                WHERE json_extract(metadata, '$.needs_revalidation') = 1
                  AND COALESCE(epistemic_status, 'active') IN ('active', 'NEEDS_REVERIFICATION')
                  AND COALESCE(json_extract(metadata, '$.is_superseded'), 0) = 0
                  AND key NOT LIKE 'module:%'
                  AND key NOT LIKE 'sop:%'
                  AND {_CONTROL_PLANE_KEY_EXCLUSION_SQL}
                ORDER BY (
                    COALESCE(CAST(json_extract(metadata, '$.importance_score') AS REAL), 0.5) *
                    COALESCE(CAST(json_extract(metadata, '$.access_count') AS REAL), 1.0)
                ) DESC
                LIMIT ?
            """, (eff_limit,))
            rows = cursor.fetchall()
            return [self._row_to_state_dict(r) for r in rows]

    def update_control_plane_derivation(  # Boundary I/O: SQLite JSON column updater
        self,
        conn: sqlite3.Connection,
        key: str,
        derivation_envelope: dict[str, Any],
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Updates derivation_envelope and metadata in control plane without touching ONNX or graph."""
        env_json = native_json.dumps_sorted_str(derivation_envelope)
        with contextlib.closing(conn.cursor()) as cursor:
            if metadata is not None:
                meta_json = native_json.dumps_sorted_str(metadata)
                cursor.execute("""
                    UPDATE state_variables
                    SET derivation_envelope = ?,
                        metadata = ?
                    WHERE key = ?
                """, (env_json, meta_json, key))
            else:
                cursor.execute("""
                    UPDATE state_variables
                    SET derivation_envelope = ?
                    WHERE key = ?
                """, (env_json, key))

class FtsSearchRepository:
    """Obsługuje zapytania pełnotekstowe SQLite FTS5, salience oraz arbitraż konfliktów."""

    def __init__(self, row_to_dict_fn: Callable[[Any], dict[str, Any]] | None = None) -> None:
        self._row_to_dict_fn = row_to_dict_fn

    def _row_to_state_dict(self, row: Any) -> dict[str, Any]:
        if self._row_to_dict_fn is not None:
            return self._row_to_dict_fn(row)
        return {
            "key": row["key"],
            "value": row["value"],
            "confidence": float(row["confidence"]) if row["confidence"] is not None else 1.0,
            "timestamp": float(row["timestamp"]) if row["timestamp"] is not None else 0.0,
            "metadata": {},
        }

    def get_salience_candidates(  # Boundary I/O: SQLite salience reader
        self,
        conn: sqlite3.Connection,
        touched_keys: list[str] | None = None,
        since_timestamp: float | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Zwraca kandydatów salience bezpośrednio z silnika SQLite C-Core bez deserializacji pełnego stanu (V210)."""
        try:
            sql = """
                SELECT
                    key,
                    value,
                    confidence,
                    timestamp,
                    COALESCE(CAST(json_extract(metadata, '$.importance_score') AS REAL), CAST(json_extract(metadata, '$.importance') AS REAL), 0.5) as importance_score,
                    COALESCE(CAST(json_extract(metadata, '$.access_count') AS INTEGER), 0) as access_count,
                    COALESCE(CAST(json_extract(metadata, '$.last_accessed') AS REAL), timestamp) as last_accessed,
                    COALESCE(json_extract(metadata, '$.source_type'), json_extract(metadata, '$.source'), 'agent_inference') as source_type,
                    COALESCE(json_extract(metadata, '$.predicate'), 'state_value') as predicate
                FROM state_variables
                WHERE epistemic_status = 'active'
            """
            params: list[Any] = []
            if touched_keys is not None:
                if not touched_keys:
                    return []
                placeholders = ",".join("?" for _ in touched_keys)
                sql += f" AND key IN ({placeholders})"
                params.extend(touched_keys)
            elif since_timestamp is not None:
                sql += " AND timestamp > ?"
                params.append(float(since_timestamp))
            sql += " ORDER BY timestamp ASC"
            if limit is not None and int(limit) > 0:
                sql += " LIMIT ?"
                params.append(int(limit))

            with contextlib.closing(conn.cursor()) as cursor:
                cursor.execute(sql, params)
                rows = cursor.fetchall()
                candidates = []
                for r in rows:
                    candidates.append({
                        "key": r["key"],
                        "value": r["value"],
                        "confidence": float(r["confidence"]),
                        "timestamp": float(r["timestamp"]),
                        "importance_score": float(r["importance_score"]),
                        "access_count": int(r["access_count"]),
                        "last_accessed": float(r["last_accessed"]),
                        "source_type": str(r["source_type"]),
                        "predicate": str(r["predicate"]),
                    })
                return candidates
        except (sqlite3.Error, OSError, KeyError, TypeError, RuntimeError) as exc:
            log_event("l2_semantic.repositories", "WARNING", "get_salience_candidates failed: %s", exc)
            return []

    def search_candidates(  # Boundary I/O: SQLite FTS5/PK candidate reader
        self,
        conn: sqlite3.Connection,
        query: str = "",
        limit: int = 100,
        words: list[str] | None = None,
        stems: list[str] | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Searches candidates using PK, prefix, and FTS5 full-text indexing."""
        if not query and not words and not stems:
            return {}

        cap = max(1, min(int(limit), 500))
        results: dict[str, dict[str, Any]] = {}
        with contextlib.closing(conn.cursor()) as cursor:
            q_clean = query.strip()
            if q_clean:
                # 1. Exact key match
                cursor.execute(
                    "SELECT key, value, confidence, timestamp, metadata, value_hash, falsifier, reach, derivation_envelope, epistemic_status "
                    "FROM state_variables WHERE key = ? AND epistemic_status IN ('active', 'NEEDS_REVERIFICATION') AND json_extract(metadata, '$.is_superseded') IS NOT true",
                    (q_clean,),
                )
                row = cursor.fetchone()
                if row:
                    results[row["key"]] = self._row_to_state_dict(row)

                # 2. Prefix or namespace match
                if len(q_clean) >= 3 and ":" in q_clean:
                    cursor.execute(
                        "SELECT key, value, confidence, timestamp, metadata, value_hash, falsifier, reach, derivation_envelope, epistemic_status "
                        "FROM state_variables WHERE key LIKE ? AND epistemic_status IN ('active', 'NEEDS_REVERIFICATION') AND json_extract(metadata, '$.is_superseded') IS NOT true LIMIT ?",
                        (f"{q_clean}%", cap),
                    )
                    for r in cursor.fetchall():
                        if r["key"] not in results:
                            results[r["key"]] = self._row_to_state_dict(r)

            # 3. FTS5 full-text search
            seen_tok: set[str] = set()
            word_terms: list[str] = []
            stem_terms: list[str] = []
            if words:
                for w in words:
                    w_l = w.lower()
                    if len(w_l) >= 3 and w_l not in QUERY_META_STOPWORDS and w_l not in seen_tok and not any(c in w_l for c in '":*^()'):
                        seen_tok.add(w_l)
                        word_terms.append(w_l)
            if stems:
                for s in stems:
                    s_l = s.lower()
                    if len(s_l) >= 3 and s_l not in QUERY_META_STOPWORDS and s_l not in seen_tok and not any(c in s_l for c in '":*^()'):
                        seen_tok.add(s_l)
                        stem_terms.append(s_l)
            if not word_terms and not stem_terms and q_clean:
                for w in re.findall(r"\w+", q_clean):
                    w_l = w.lower()
                    if len(w_l) >= 3 and w_l not in QUERY_META_STOPWORDS and w_l not in seen_tok and not any(c in w_l for c in '":*^()'):
                        seen_tok.add(w_l)
                        word_terms.append(w_l)

            fts_parts = [f'"{w}"' for w in word_terms[:12]] + [f'"{s}"*' for s in stem_terms[:8]]
            if fts_parts and len(results) < cap:
                fts_query = " OR ".join(fts_parts)
                try:
                    cursor.execute(
                        f"""
                        SELECT s.key, s.value, s.confidence, s.timestamp, s.metadata, s.value_hash,
                               s.falsifier, s.reach, s.derivation_envelope, s.epistemic_status
                        FROM state_variables s
                        JOIN state_variables_fts f ON s.key = f.key
                        WHERE state_variables_fts MATCH ?
                          AND s.epistemic_status IN ('active', 'NEEDS_REVERIFICATION')
                          AND json_extract(s.metadata, '$.is_superseded') IS NOT true
                          AND {_CONTROL_PLANE_S_KEY_EXCLUSION_SQL}
                          AND s.key NOT LIKE 'module:%'
                          AND s.key NOT LIKE 'probe:%'
                          AND s.key NOT LIKE 'bench:%'
                        ORDER BY bm25(state_variables_fts), s.timestamp DESC
                        LIMIT ?
                        """,
                        (fts_query, cap),
                    )
                    for r in cursor.fetchall():
                        if r["key"] not in results and len(results) < cap:
                            results[r["key"]] = self._row_to_state_dict(r)
                except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as fts_err:
                    log_event('l2_semantic.repositories', 'DEBUG', "FTS5 query '%s' error: %s", fts_query, fts_err)

            return results

    def get_arbitration_candidates(  # Boundary I/O: SQLite arbiter candidate reader
        self,
        conn: sqlite3.Connection,
        key: str,
        value: Any = None,
        limit: int = 100,
    ) -> dict[str, dict[str, Any]]:
        """Filters candidates for ConflictArbiter via exact, entity root prefix, and FTS5 search."""
        cap = max(1, min(int(limit), 200))
        results: dict[str, dict[str, Any]] = {}
        with contextlib.closing(conn.cursor()) as cursor:
            # 1. Exact key
            cursor.execute(
                "SELECT key, value, confidence, timestamp, metadata, value_hash, falsifier, reach, derivation_envelope, epistemic_status FROM state_variables WHERE key = ?",
                (key,),
            )
            row = cursor.fetchone()
            if row:
                results[row["key"]] = self._row_to_state_dict(row)

            # 2. Namespace / entity root (range seek on PRIMARY KEY — immune to '_' wildcard & faster than LIKE)
            root = key.split(":")[0] if ":" in key else key
            if root and len(root) >= 2:
                pfx = f"{root}:"
                hi = pfx[:-1] + chr(ord(pfx[-1]) + 1)
                cursor.execute(
                    "SELECT key, value, confidence, timestamp, metadata, value_hash, falsifier, reach, derivation_envelope, epistemic_status FROM state_variables WHERE key >= ? AND key < ? LIMIT ?",
                    (pfx, hi, cap),
                )
                for r in cursor.fetchall():
                    if r["key"] not in results:
                        results[r["key"]] = self._row_to_state_dict(r)

            # 3. FTS5 search on value and key tokens
            combined_text = f"{key} {value or ''}"
            tokens = [t for t in re.findall(r"\w+", combined_text) if len(t) >= 4 and not any(c in t for c in '":*^()')]
            if tokens and len(results) < cap:
                fts_q = " OR ".join(f'"{t}"*' for t in tokens[:6])
                try:
                    cursor.execute(
                        """
                        SELECT s.key, s.value, s.confidence, s.timestamp, s.metadata, s.value_hash,
                               s.falsifier, s.reach, s.derivation_envelope, s.epistemic_status
                        FROM state_variables s
                        JOIN state_variables_fts f ON s.key = f.key
                        WHERE state_variables_fts MATCH ?
                        LIMIT ?
                        """,
                        (fts_q, cap),
                    )
                    for r in cursor.fetchall():
                        if r["key"] not in results and len(results) < cap:
                            results[r["key"]] = self._row_to_state_dict(r)
                except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as fts_err:
                    log_event('l2_semantic.repositories', 'WARNING', 'FTS5 arbitration query error: %s', fts_err)

            return results

    def get_constraint_candidates(  # Boundary I/O: SQLite Z3 constraint candidate reader
        self,
        conn: sqlite3.Connection,
        limit: int = 64,
    ) -> dict[str, dict[str, Any]]:
        """Fetches active rule/constraint/plan/config records for Z3 cross-key arbitration via PK range seeks."""
        cap = max(1, min(int(limit), 200))
        results: dict[str, dict[str, Any]] = {}
        prefixes = ("rule:", "constraint:", "policy:", "limit:", "plan:", "cfg:", "config:")
        clauses = " OR ".join("(key >= ? AND key < ?)" for _ in prefixes)
        params: list[Any] = []
        for pfx in prefixes:
            params.extend((pfx, pfx[:-1] + chr(ord(pfx[-1]) + 1)))
        params.append(cap)
        sql = (
            "SELECT key, value, confidence, timestamp, metadata, value_hash, falsifier, reach, derivation_envelope, epistemic_status "
            "FROM state_variables "
            f"WHERE ({clauses} OR metadata LIKE '%\"smt_var\"%' OR metadata LIKE '%\"has_smt_constraint\"%') "
            "AND COALESCE(LOWER(epistemic_status), '') NOT IN ('superseded', 'retracted', 'suspended', 'falsified') "
            "LIMIT ?"
        )
        with contextlib.closing(conn.cursor()) as cursor:
            try:
                cursor.execute(sql, tuple(params))
                for r in cursor.fetchall():
                    if r["key"] not in results:
                        results[r["key"]] = self._row_to_state_dict(r)
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                log_event("l2_semantic.repositories", "WARNING", "get_constraint_candidates error: %s", exc)
        return results

class SqliteConnectionManager:
    """Manages SQLite connection lifecycle, WAL pragmas, cross-db attachment, and backup."""

    @staticmethod
    def connect(
        db_path: str,
        audit_db_path_override: str | None = None,
    ) -> tuple[sqlite3.Connection, str | None, str]:
        """Creates and configures the SQLite connection with WAL pragmas and optional attached audit DB."""
        conn = sqlite3.connect(db_path, check_same_thread=False, autocommit=True)
        conn.row_factory = sqlite3.Row

        conn.execute("PRAGMA main.journal_mode=WAL;")
        conn.execute("PRAGMA main.busy_timeout=5000;")
        conn.execute("PRAGMA main.synchronous=NORMAL;")
        conn.execute("PRAGMA main.temp_store=MEMORY;")
        conn.execute("PRAGMA main.cache_size=-64000;")
        conn.execute("PRAGMA main.mmap_size=268435456;")

        if db_path != ":memory:":
            if audit_db_path_override:
                audit_db_path = str(audit_db_path_override)
            else:
                base_stem = Path(db_path).stem
                audit_db_path = str(Path(db_path).parent / f"{base_stem}_audit.db")

            safe_audit_path = str(audit_db_path).replace("'", "''")
            conn.execute(f"ATTACH DATABASE '{safe_audit_path}' AS audit;")
            conn.execute("PRAGMA audit.journal_mode=WAL;")
            conn.execute("PRAGMA audit.synchronous=NORMAL;")
            conn.execute("PRAGMA audit.busy_timeout=5000;")
            conn.execute("PRAGMA audit.temp_store=MEMORY;")
            conn.execute("PRAGMA audit.mmap_size=268435456;")
            conn.execute("PRAGMA main.synchronous=NORMAL;")
            target_audit = "audit."
        else:
            audit_db_path = ":memory:"
            target_audit = ""

        return conn, audit_db_path, target_audit

    @staticmethod
    def checkpoint_wal(  # Boundary I/O: SQLite WAL checkpoint stats
        conn: sqlite3.Connection | None,
        db_path: str,
        audit_db_path: str | None,
        truncate: bool = True,
    ) -> dict[str, Any]:
        """Performs a WAL checkpoint on main and attached audit databases with PASSIVE fallback on lock."""
        mode = "TRUNCATE" if truncate else "PASSIVE"
        res: dict[str, Any] = {}
        if conn is not None and db_path != ":memory:":
            try:
                conn.commit()
                conn.execute("PRAGMA busy_timeout=5000;")
                cur = conn.cursor()
                try:
                    r_main = cur.execute(f"PRAGMA main.wal_checkpoint({mode});").fetchone()
                except sqlite3.OperationalError:
                    conn.commit()
                    r_main = cur.execute("PRAGMA main.wal_checkpoint(PASSIVE);").fetchone()
                res["main"] = tuple(r_main) if r_main else ()
                if audit_db_path and audit_db_path != ":memory:":
                    try:
                        r_audit = cur.execute(f"PRAGMA audit.wal_checkpoint({mode});").fetchone()
                    except sqlite3.OperationalError:
                        conn.commit()
                        r_audit = cur.execute("PRAGMA audit.wal_checkpoint(PASSIVE);").fetchone()
                    res["audit"] = tuple(r_audit) if r_audit else ()
                cur.close()
            except (sqlite3.Error, OSError) as exc:
                log_event('l2_semantic.repositories', 'WARNING', 'wal_checkpoint failed: %s', exc)
                res["error"] = str(exc)
        return res

    # API:reserved (V330-C S2 / F-11 uzasadnienie): backup_audit_db — warstwa repozytorium stanu: API backupu logu audytu (surface biblioteczny)
    @staticmethod
    def backup_audit_db(
        conn: sqlite3.Connection | None,
        audit_db_path: str | None,
        dest_path: Path | str,
        checkpoint_fn: Any,
    ) -> Path:
        """Executes a live consistent snapshot of the audit database using SQLite Online Backup API."""
        dest = Path(dest_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        checkpoint_fn(truncate=True)

        if audit_db_path == ":memory:":
            if conn is not None:
                dest_conn = sqlite3.connect(str(dest))
                try:
                    conn.backup(dest_conn)
                finally:
                    dest_conn.close()
        else:
            if audit_db_path is not None:
                src_conn = sqlite3.connect(audit_db_path)
                dest_conn = sqlite3.connect(str(dest))
                try:
                    src_conn.backup(dest_conn)
                finally:
                    dest_conn.close()
                    src_conn.close()
        return dest

    @staticmethod
    def close(
        conn: sqlite3.Connection | None,
        db_path: str,
        audit_db_path: str | None,
        checkpoint_fn: Any,
    ) -> None:
        """Closes the connection after performing a TRUNCATE checkpoint."""
        if conn is not None:
            try:
                if db_path != ":memory:":
                    checkpoint_fn(truncate=True)
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                log_event('l2_semantic.repositories', 'WARNING', 'Error during WAL checkpoint on close: %s', exc)
            conn.close()

class SleepCheckpointRepository:
    """Repository managing sleep consolidation checkpoints."""

    @staticmethod
    def init_schema(conn: sqlite3.Connection) -> None:
        """Initializes the sleep consolidation checkpoints table."""
        conn.execute("""
            CREATE TABLE IF NOT EXISTS sleep_consolidation_checkpoints (
                checkpoint_id TEXT PRIMARY KEY,
                timestamp REAL NOT NULL,
                last_processed_step_id INTEGER NOT NULL,
                sessions_consolidated INTEGER NOT NULL,
                sops_baked INTEGER NOT NULL,
                facts_superseded INTEGER NOT NULL,
                duration_ms REAL NOT NULL
            )
        """)

    def record_checkpoint(
        self,
        conn: sqlite3.Connection,
        checkpoint_id: str,
        last_processed_step_id: int,
        sessions_consolidated: int = 0,
        sops_baked: int = 0,
        facts_superseded: int = 0,
        duration_ms: float = 0.0,
        timestamp: float | None = None,
    ) -> bool:
        """Records a single sleep consolidation cycle checkpoint. Returns True if created, False if existing."""
        if not checkpoint_id:
            raise ValueError("checkpoint_id is required for sleep checkpoint record")

        now = timestamp if timestamp is not None else time.time()
        with contextlib.closing(conn.cursor()) as cursor:
            cursor.execute(
                "SELECT 1 FROM sleep_consolidation_checkpoints WHERE checkpoint_id = ?",
                (checkpoint_id,),
            )
            exists = cursor.fetchone() is not None
            if exists:
                return False

            cursor.execute("""
                INSERT INTO sleep_consolidation_checkpoints (
                    checkpoint_id, timestamp, last_processed_step_id,
                    sessions_consolidated, sops_baked, facts_superseded, duration_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (
                checkpoint_id,
                now,
                int(last_processed_step_id),
                int(sessions_consolidated),
                int(sops_baked),
                int(facts_superseded),
                float(duration_ms),
            ))
            return True




L0_STEP_COUNTER_TABLE = "l0_step_counters"
L0_TTT_COUNTER_NAME = "ttt"

class L0StepCounterRepository:
    """Repository managing monotonic step counters for L0 test-time training (TTT)."""

    @staticmethod
    def init_schema(conn: sqlite3.Connection) -> None:
        """Initializes the L0 step counter table."""
        conn.execute(f"""
            CREATE TABLE IF NOT EXISTS {L0_STEP_COUNTER_TABLE} (
                name TEXT PRIMARY KEY,
                step_count INTEGER NOT NULL,
                total_energy REAL NOT NULL,
                updated_at REAL NOT NULL
            )
        """)

    def save_step_counter(
        self,
        conn: sqlite3.Connection,
        step_count: int,
        total_energy: float = 0.0,
        timestamp: float | None = None,
    ) -> None:
        """Monotonically saves L0-TTT step counter via MAX in SQLite UPSERT."""
        now = timestamp if timestamp is not None else time.time()
        with contextlib.closing(conn.cursor()) as cursor:
            cursor.execute(
                f"INSERT INTO {L0_STEP_COUNTER_TABLE} (name, step_count, total_energy, updated_at) VALUES (?, ?, ?, ?) "
                f"ON CONFLICT(name) DO UPDATE SET "
                f"step_count = MAX({L0_STEP_COUNTER_TABLE}.step_count, excluded.step_count), "
                f"total_energy = MAX({L0_STEP_COUNTER_TABLE}.total_energy, excluded.total_energy), "
                f"updated_at = excluded.updated_at",
                (L0_TTT_COUNTER_NAME, int(step_count), float(total_energy), now),
            )

    def load_step_counter(self, conn: sqlite3.Connection) -> dict[str, int | float] | None:
        """Loads the current L0-TTT step counter state or returns None if absent."""
        try:
            with contextlib.closing(conn.cursor()) as cursor:
                cursor.execute(
                    f"SELECT step_count, total_energy, updated_at FROM {L0_STEP_COUNTER_TABLE} WHERE name = ?",
                    (L0_TTT_COUNTER_NAME,),
                )
                row = cursor.fetchone()
        except sqlite3.Error as counter_err:
            log_event('l2_semantic.repositories', 'DEBUG', 'L0-TTT step counter read failed: %s', counter_err)
            return None
        if row is None:
            return None
        return {
            "step_count": int(row["step_count"]),
            "total_energy": float(row["total_energy"]),
            "updated_at": float(row["updated_at"]),
        }

class TransactionIntentRepository:
    """Repository managing distributed transaction intent logs (Saga / 2PC pattern)."""

    @staticmethod
    def init_schema(conn: sqlite3.Connection) -> None:
        """Initializes the transaction intent log table."""
        conn.execute("""
            CREATE TABLE IF NOT EXISTS transaction_intent_log (
                tx_id TEXT PRIMARY KEY,
                subject TEXT NOT NULL,
                predicate TEXT NOT NULL,
                object TEXT NOT NULL,
                status TEXT NOT NULL, -- PENDING, COMMITTED, COMPENSATING, FAILED
                timestamp REAL NOT NULL,
                error TEXT
            )
        """)

    def create_intent(self, conn: sqlite3.Connection, tx_id: str, record: MemoryRecord) -> int:
        """Records a transaction intent in PENDING state prior to external sync.

        V330-B (F-18): zwraca rowcount INSERT-u (1 = fizyczny ślad PENDING).
        """
        with contextlib.closing(conn.cursor()) as cursor:
            cursor.execute("""
                INSERT INTO transaction_intent_log (tx_id, subject, predicate, object, status, timestamp, error)
                VALUES (?, ?, ?, ?, 'PENDING', ?, NULL)
            """, (tx_id, record.effective_subject, record.predicate, str(record.object), time.time()))
            return int(cursor.rowcount)

    def mark_committed(self, conn: sqlite3.Connection, tx_id: str) -> int:
        """Confirms successful transaction completion. V330-B (F-18): zwraca rowcount (prawda w bajtach)."""
        with contextlib.closing(conn.cursor()) as cursor:
            cursor.execute("UPDATE transaction_intent_log SET status = 'COMMITTED' WHERE tx_id = ?", (tx_id,))
            return int(cursor.rowcount)

    def mark_failed(self, conn: sqlite3.Connection, tx_id: str, error: str) -> int:
        """Marks a transaction as failed with error details."""
        with contextlib.closing(conn.cursor()) as cursor:
            cursor.execute("UPDATE transaction_intent_log SET status = 'FAILED', error = ? WHERE tx_id = ?", (error, tx_id))
            return int(cursor.rowcount)

    @staticmethod
    def count_pending(conn: sqlite3.Connection) -> int:
        """V160 (F-IV): kw-protokół — liczba NIEROZWIĄZANYCH transakcji (PENDING).

        V330-B (F-18): realna tabela to ``transaction_intent_log`` (init_schema);
        poprzedni SELECT wskazywał nieistniejącą tabelę ``transaction_intents``.
        V330-B bramka: bez cichego swallow — awaria bazy NIE może udawać '0 pending'
        (doktryna filaru III: deklaracja Musi równać się fizyce; nieznany stan != brak).
        """
        row = conn.execute(
            "SELECT COUNT(*) FROM transaction_intent_log WHERE status = ?", ("PENDING",)
        ).fetchone()
        return int(row[0]) if row else 0

    def get_dangling_intents(self, conn: sqlite3.Connection) -> list[dict[str, Any]]:  # Boundary I/O: SQLite intent log reader
        """Returns transactions still in PENDING state."""
        with contextlib.closing(conn.cursor()) as cursor:
            cursor.execute(
                "SELECT tx_id, subject, predicate, object, status, timestamp FROM transaction_intent_log WHERE status = 'PENDING'"
            )
            rows = cursor.fetchall()
            return [dict(row) for row in rows]

def query_legacy_sqlite(  # Boundary I/O: SQLite row dict reader
    db_path: str | Path,
    sql: str,
    params: Sequence[Any] = (),
) -> list[dict[str, Any]]:
    """Executes a read query against a legacy SQLite database and returns rows as dicts."""
    p = Path(db_path)
    if not p.is_file():
        return []
    conn = sqlite3.connect(f"file:{p}?mode=ro", uri=True, check_same_thread=False, timeout=30.0)
    conn.row_factory = sqlite3.Row
    try:
        cur = conn.cursor()
        cur.execute(sql, params)
        rows = cur.fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()

class SqliteStateRepository:
    """Repository handling state variables, full-text search (FTS5), and state queries."""

    def __init__(self) -> None:
        self._fts_repo = FtsSearchRepository(row_to_dict_fn=self.row_to_state_dict)
        self._cp_repo = ControlPlaneRepository(row_to_dict_fn=self.row_to_state_dict)

    @staticmethod
    def init_schema(conn: sqlite3.Connection) -> None:
        """Initializes tables, indexes, FTS5 virtual table, and sync triggers for state variables."""
        init_state_variables_schema(conn)

    @staticmethod
    def row_to_state_dict(row: sqlite3.Row, json_loads: Any | None = None) -> dict[str, Any]:  # Boundary I/O: sqlite3.Row -> dict decoder
        """Converts a state_variables sqlite3.Row to a unified dictionary with tamper detection."""
        val_raw = row["value"]
        val_raw_str = str(val_raw) if val_raw is not None else ""
        row_keys = row.keys() if hasattr(row, "keys") else []
        stored_hash = row["value_hash"] if "value_hash" in row_keys else None

        tampered = False
        if stored_hash:
            computed_h = hashlib.sha256(val_raw_str.encode("utf-8")).hexdigest()
            if computed_h != stored_hash:
                tampered = True
                log_event('l2_semantic.repositories', 'WARNING', "Tamper detected for key '%s': stored_hash=%s != computed_hash=%s", row['key'], stored_hash, computed_h)

        _loads = native_json.loads if json_loads is None else json_loads
        val = val_raw
        if isinstance(val, str):
            v_raw_strip = val.lstrip()
            if json_loads is not None or (v_raw_strip and v_raw_strip[0] in "{["):
                try:
                    val = _loads(val)
                except ValueError:
                    val = normalize_stored_text(val)
                    v_strip = val.lstrip() if isinstance(val, str) else ""
                    if v_strip and v_strip[0] in '"{[-0123456789tfn':
                        try:
                            val = _loads(val)
                        except ValueError as exc:
                            log_event("l2_semantic.repositories", "DEBUG", "JSON value decode skipped for %s: %s", row["key"], exc)
                except (sqlite3.Error, OSError, KeyError, TypeError, RuntimeError) as exc:
                    get_telemetry_sink().record_swallow("l2_semantic.kv_store._row_to_state_dict", str(row["key"]), exc)
            else:
                val = normalize_stored_text(val)
                v_strip = val.lstrip()
                if v_strip and v_strip[0] in '"{[-0123456789tfn':
                    try:
                        val = _loads(val)
                    except ValueError as exc:
                        log_event("l2_semantic.repositories", "DEBUG", "JSON value decode skipped for %s: %s", row["key"], exc)
                    except (sqlite3.Error, OSError, KeyError, TypeError, RuntimeError) as exc:
                        get_telemetry_sink().record_swallow("l2_semantic.kv_store._row_to_state_dict", str(row["key"]), exc)
        if isinstance(val, str):
            val = normalize_stored_text(val)

        meta = row["metadata"]
        if isinstance(meta, str):
            try:
                # Parse-at-boundary: metadata is JSON text read from the SQLite column.
                parsed_meta = _loads(meta if json_loads is None else normalize_stored_text(meta)) if meta else {}
                meta = parsed_meta if hasattr(parsed_meta, "items") else {}
            except ValueError:
                try:
                    parsed_meta = _loads(normalize_stored_text(meta)) if meta else {}
                    meta = parsed_meta if hasattr(parsed_meta, "items") else {}
                except ValueError:
                    meta = {}
            except (sqlite3.Error, OSError, KeyError, TypeError, RuntimeError) as exc:
                get_telemetry_sink().record_swallow("l2_semantic.kv_store._row_to_state_dict.meta", str(row["key"]), exc)
                meta = {}
        elif not hasattr(meta, "items"):
            meta = {}

        state_dict: dict[str, Any] = {
            "key": row["key"],
            "value": val,
            "confidence": row["confidence"],
            "timestamp": row["timestamp"],
            "metadata": meta,
        }
        if stored_hash is not None:
            state_dict["value_hash"] = stored_hash
        if tampered:
            state_dict["tampered"] = True
            meta["tampered"] = True

        # V190 (H03 / OL-5) & V197: Bezstratne odzyskanie wszystkich pól MemoryRecord z metadata i kolumn
        for col in ("falsifier", "reach", "derivation_envelope", "epistemic_status"):
            if col in row.keys() and row[col] is not None:
                val_col = row[col]
                if col == "derivation_envelope" and isinstance(val_col, str):
                    try:
                        val_col = native_json.loads(val_col)
                    except (ValueError, TypeError) as exc:
                        log_event("l2_semantic.repositories", "DEBUG", "Row derivation_envelope parse skipped: %s", exc)
                state_dict[col] = val_col
            elif col in meta:
                state_dict[col] = meta[col]
        reach_val = state_dict.get("reach")
        if isinstance(reach_val, str) and reach_val.lower().startswith("session:"):
            r_sess = reach_val.split(":", 1)[1].strip()
            if r_sess and r_sess.lower() not in ("default", "hermes_default", "global", "hermes_persistent"):
                meta.setdefault("reach", reach_val)
                if not meta.get("session_id"):
                    meta["session_id"] = r_sess
        if state_dict.get("epistemic_status") is None:
            state_dict["epistemic_status"] = meta.get("epistemic_status") or "active"
        if state_dict.get("epistemic_status") == "superseded":
            state_dict["is_superseded"] = True
            meta["is_superseded"] = True
            meta["epistemic_status"] = "superseded"
        elif meta.get("is_superseded") or state_dict.get("is_superseded"):
            state_dict["epistemic_status"] = "superseded"
            state_dict["is_superseded"] = True
            meta["is_superseded"] = True
            meta["epistemic_status"] = "superseded"

        for fld in (
            "importance_score", "access_count", "last_accessed",
            "speech_act", "canonical_entity_id", "source_type",
            "is_state_variable", "source_session_id", "subject", "predicate", "object",
            "claim_source", "raw_confidence", "calibrated_confidence", "provenance_status",
        ):
            if fld in meta and fld not in state_dict:
                state_dict[fld] = meta[fld]
        return state_dict

    def update_epistemic_status(self, conn: sqlite3.Connection, key: str, status: str) -> bool:
        """V243 (F-101) & V253: Aktualizuje epistemic_status oraz metadata w SQL."""
        is_sup = 1 if status == "superseded" else 0
        sql = """
            UPDATE state_variables SET
                epistemic_status = ?,
                metadata = json_set(
                    COALESCE(NULLIF(metadata, ''), '{}'),
                    '$.is_superseded', json(?),
                    '$.epistemic_status', ?
                )
            WHERE key = ?
        """
        sup_json = "true" if is_sup else "false"
        with contextlib.closing(conn.cursor()) as cursor:
            cursor.execute(sql, (status, sup_json, status, key))
            if cursor.rowcount > 0:
                return True
            sql_lower = sql.replace("WHERE key = ?", "WHERE LOWER(key) = LOWER(?)")
            cursor.execute(sql_lower, (status, sup_json, status, key))
            return cursor.rowcount > 0

    def touch_access(self, conn: sqlite3.Connection, key: str) -> None:
        """Inkrementuje access_count i odświeża last_accessed atomowo w silniku SQLite (V210 JSON-pushdown)."""
        try:
            now = time.time()
            sql = """
                UPDATE state_variables SET metadata = json_set(
                    COALESCE(NULLIF(metadata, ''), '{}'),
                    '$.access_count', COALESCE(CAST(json_extract(metadata, '$.access_count') AS INTEGER), 0) + 1,
                    '$.last_accessed', ?
                ) WHERE key = ?
            """
            conn.execute(sql, (now, key))
        except (sqlite3.Error, OSError, KeyError, TypeError, RuntimeError) as exc:
            log_event("l2_semantic.repositories", "WARNING", "touch_access failed for key=%s: %s", key, exc)

    def get_salience_candidates(  # Boundary I/O: SQLite salience reader
        self,
        conn: sqlite3.Connection,
        touched_keys: list[str] | None = None,
        since_timestamp: float | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Zwraca kandydatów salience bezpośrednio z silnika SQLite C-Core (delegowane do FtsSearchRepository)."""
        return self._fts_repo.get_salience_candidates(
            conn,
            touched_keys=touched_keys,
            since_timestamp=since_timestamp,
            limit=limit,
        )

    def set_state(
        self,
        conn: sqlite3.Connection,
        key: str,
        val_json: str,
        confidence: float,
        timestamp: float,
        meta_json: str,
        val_hash: str,
        falsifier: str | None = None,
        reach: str | None = None,
        derivation_envelope: str | None = None,
        epistemic_status: str = "active",
    ) -> None:
        """Upserts a variable into state_variables with synchronized epistemic status."""
        m_obj: dict[str, Any] = {}
        try:
            m_obj = native_json.loads(meta_json) if isinstance(meta_json, str) else dict(meta_json or {})
            if epistemic_status == "superseded" or m_obj.get("is_superseded"):
                epistemic_status = "superseded"
                m_obj["is_superseded"] = True
                m_obj["epistemic_status"] = "superseded"
                meta_json = native_json.dumps_str(m_obj, default=str, ensure_ascii=False)
        except (ValueError, TypeError, KeyError) as exc:
            log_event("l2_semantic.repositories", "DEBUG", "Metadata epistemic_status sync skipped for %s: %s", key, exc)
        # V330-B (F-03): fizyczna oś EAV — kolumny subject/predicate w bajtach (readback t1)
        try:
            sub_col = str(m_obj.get("subject") or key)
            pred_col = str(m_obj.get("predicate") or (key.split(":", 1)[1] if ":" in key else "state_value"))
        except (ValueError, TypeError, KeyError, AttributeError):
            sub_col, pred_col = str(key), "state_value"
        with contextlib.closing(conn.cursor()) as cursor:
            cursor.execute("""
                INSERT INTO state_variables (key, value, confidence, timestamp, metadata, value_hash, falsifier, reach, derivation_envelope, epistemic_status, subject, predicate)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    confidence = excluded.confidence,
                    timestamp = excluded.timestamp,
                    metadata = excluded.metadata,
                    value_hash = excluded.value_hash,
                    falsifier = excluded.falsifier,
                    reach = excluded.reach,
                    derivation_envelope = excluded.derivation_envelope,
                    epistemic_status = excluded.epistemic_status,
                    subject = excluded.subject,
                    predicate = excluded.predicate
            """, (key, val_json, confidence, timestamp, meta_json, val_hash, falsifier, reach, derivation_envelope, epistemic_status, sub_col, pred_col))

    def get_state(self, conn: sqlite3.Connection, key: str) -> dict[str, Any] | None:  # Boundary I/O: SQLite KV reader
        """Retrieves a state variable by exact key with case-insensitive fallback."""
        with contextlib.closing(conn.cursor()) as cursor:
            cursor.execute(
                "SELECT key, value, confidence, timestamp, metadata, value_hash, falsifier, reach, derivation_envelope, epistemic_status FROM state_variables WHERE key = ?",
                (key,),
            )
            row = cursor.fetchone()
            if not row:
                cursor.execute(
                    "SELECT key, value, confidence, timestamp, metadata, value_hash, falsifier, reach, derivation_envelope, epistemic_status FROM state_variables WHERE LOWER(key) = LOWER(?) LIMIT 1",
                    (key,),
                )
                row = cursor.fetchone()
            if not row and ":" in key:
                try:
                    norm_key = normalize_eav_key(key)
                except ValueError as exc:
                    log_event("l2_semantic.repositories", "DEBUG", "get_state skipped malformed EAV key %r: %s", key, exc)
                    return None
                if norm_key != key:
                    cursor.execute(
                        "SELECT key, value, confidence, timestamp, metadata, value_hash, falsifier, reach, derivation_envelope, epistemic_status FROM state_variables WHERE key = ?",
                        (norm_key,),
                    )
                    row = cursor.fetchone()
            if not row:
                return None
            return self.row_to_state_dict(row)

    def get_states(self, conn: sqlite3.Connection, keys: list[str]) -> dict[str, Any]:  # Boundary I/O: SQLite KV batch reader
        """Retrieves multiple state variables by keys with case-insensitive fallback."""
        if not keys:
            return {}

        placeholders = ",".join("?" for _ in keys)
        with contextlib.closing(conn.cursor()) as cursor:
            cursor.execute(
                f"SELECT key, value, confidence, timestamp, metadata, value_hash, falsifier, reach, derivation_envelope, epistemic_status FROM state_variables WHERE key IN ({placeholders})",
                keys,
            )
            rows = cursor.fetchall()

            result: dict[str, Any] = {}
            found_keys: set[str] = set()
            for row in rows:
                k = row["key"]
                found_keys.add(k)
                found_keys.add(k.lower())
                result[k] = self.row_to_state_dict(row)

            # Case-insensitive fallback for missing keys
            missing = [k for k in keys if k not in found_keys and k.lower() not in found_keys]
            if missing:
                missing_placeholders = ",".join("?" for _ in missing)
                cursor.execute(
                    f"SELECT key, value, confidence, timestamp, metadata, value_hash, falsifier, reach, derivation_envelope, epistemic_status FROM state_variables WHERE LOWER(key) IN ({missing_placeholders})",
                    [m.lower() for m in missing],
                )
                for row in cursor.fetchall():
                    result[row["key"]] = self.row_to_state_dict(row)
            return result

    def find_premise_dependents(  # Boundary I/O: SQLite JTMS query
        self,
        conn: sqlite3.Connection,
        premise_key: str,
        limit: int = 256,
    ) -> dict[str, dict[str, Any]]:
        """JTMS read-only lookup: ACTIVE records referencing ``premise_key``.

        Replaces the O(N) ``get_all_sync`` scan of the whole KV on every belief
        revision: the LIKE predicate is pushed down to SQLite over the metadata
        and derivation-envelope columns. Wildcards in ``premise_key`` are escaped
        so a key such as ``fact:a_b`` never degenerates into a wildcard match.
        """
        pk = str(premise_key or "").strip()
        if not pk:
            return {}
        escaped = pk.replace("!", "!!").replace("%", "!%").replace("_", "!_")
        pattern = f"%{escaped}%"
        eff_limit = max(1, min(int(limit), 4096))
        sql = (
            "SELECT key, value, confidence, timestamp, metadata, value_hash, falsifier, reach, "
            "derivation_envelope, epistemic_status FROM state_variables "
            "WHERE (metadata LIKE ? ESCAPE '!' OR derivation_envelope LIKE ? ESCAPE '!') "
            "AND COALESCE(epistemic_status, 'active') = 'active' "
            "AND COALESCE(json_extract(metadata, '$.is_superseded'), 0) = 0 "
            "ORDER BY timestamp DESC LIMIT ?"
        )
        with contextlib.closing(conn.cursor()) as cursor:
            cursor.execute(sql, (pattern, pattern, eff_limit))
            rows = cursor.fetchall()
        result: dict[str, dict[str, Any]] = {}
        for row in rows:
            try:
                result[str(row["key"])] = self.row_to_state_dict(row)
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                log_event("l2_semantic.repositories", "DEBUG", "find_premise_dependents fallback for %s: %s", row["key"], exc)
                result[str(row["key"])] = {
                    "key": str(row["key"]),
                    "value": str(row["value"]) if row["value"] is not None else "",
                    "confidence": float(row["confidence"]) if row["confidence"] is not None else 1.0,
                    "timestamp": float(row["timestamp"]) if row["timestamp"] is not None else 0.0,
                    "metadata": {},
                }
        return result

    def delete_state(self, conn: sqlite3.Connection, key: str) -> bool:
        """Deletes a state variable from state_variables (exact, EAV-normalized, or case-insensitive). Returns True if deleted."""
        with contextlib.closing(conn.cursor()) as cursor:
            cursor.execute("DELETE FROM state_variables WHERE key = ?", (key,))
            if cursor.rowcount > 0:
                return True
            if ":" in key:
                try:
                    norm_key = normalize_eav_key(key)
                except ValueError as exc:
                    log_event("l2_semantic.repositories", "DEBUG", "delete_state skipped malformed EAV key %r: %s", key, exc)
                    return False
                if norm_key != key:
                    cursor.execute("DELETE FROM state_variables WHERE key = ?", (norm_key,))
                    if cursor.rowcount > 0:
                        return True
            cursor.execute("DELETE FROM state_variables WHERE LOWER(key) = LOWER(?)", (key,))
            return cursor.rowcount > 0

    def count(self, conn: sqlite3.Connection) -> int:
        """Returns the total number of records in state_variables (O(1))."""
        with contextlib.closing(conn.cursor()) as cursor:
            cursor.execute("SELECT count(*) FROM state_variables")
            row = cursor.fetchone()
            return int(row[0]) if row else 0

    def list_active_keys(self, conn: sqlite3.Connection) -> list[str]:
        """Returns active non-watermark keys using Ring-2 epistemic state predicate."""
        with contextlib.closing(conn.cursor()) as cursor:
            cursor.execute(
                "SELECT key FROM state_variables "
                "WHERE COALESCE(epistemic_status, 'active') IN ('active', 'NEEDS_REVERIFICATION') "
                "AND COALESCE(json_extract(metadata, '$.is_superseded'), 0) = 0 "
                "AND key NOT LIKE 'atlas:%watermark%'"
            )
            return [str(r[0]) for r in cursor.fetchall()]

    def get_journal_mode(self, conn: sqlite3.Connection) -> str:
        """Returns SQLite journal_mode PRAGMA string."""
        with contextlib.closing(conn.cursor()) as cursor:
            row = cursor.execute("PRAGMA journal_mode").fetchone()
            return str(row[0]).lower() if row and row[0] else ""

    def count_by_prefix(self, conn: sqlite3.Connection, prefix: str) -> int:
        """V160/V340 [Filar IV]: licznik kluczy po prefiksie (exact range seek on PRIMARY KEY)."""
        with contextlib.closing(conn.cursor()) as cursor:
            if prefix:
                hi = prefix[:-1] + chr(ord(prefix[-1]) + 1)
                cursor.execute(
                    "SELECT count(*) FROM state_variables WHERE key >= ? AND key < ?",
                    (prefix, hi),
                )
            else:
                cursor.execute("SELECT count(*) FROM state_variables")
            row = cursor.fetchone()
            return int(row[0]) if row else 0

    def list_keys_by_prefix(self, conn: sqlite3.Connection, prefix: str, limit: int = 50) -> list[str]:
        """V160/V340 [Filar IV]: pobranie ≤limit kluczy po prefiksie (exact range seek on PRIMARY KEY)."""
        with contextlib.closing(conn.cursor()) as cursor:
            if prefix:
                hi = prefix[:-1] + chr(ord(prefix[-1]) + 1)
                cursor.execute(
                    "SELECT key FROM state_variables WHERE key >= ? AND key < ? LIMIT ?",
                    (prefix, hi, int(limit)),
                )
            else:
                cursor.execute("SELECT key FROM state_variables LIMIT ?", (int(limit),))
            return [r[0] for r in cursor.fetchall()]

    def filter_existing_keys(self, conn: sqlite3.Connection, keys: Sequence[str]) -> set[str]:
        """Returns the subset of keys that exist in state_variables."""
        if not keys:
            return set()
        clean_keys = [str(k) for k in keys if k]
        if not clean_keys:
            return set()

        found: set[str] = set()
        for i in range(0, len(clean_keys), 500):
            chunk = clean_keys[i : i + 500]
            placeholders = ",".join("?" for _ in chunk)
            with contextlib.closing(conn.cursor()) as cursor:
                cursor.execute(f"SELECT key FROM state_variables WHERE key IN ({placeholders})", chunk)
                for row in cursor.fetchall():
                    found.add(row["key"] if isinstance(row, sqlite3.Row) else row[0])
            missing = [k for k in chunk if k not in found and k.lower() not in {x.lower() for x in found}]
            if missing:
                missing_placeholders = ",".join("?" for _ in missing)
                with contextlib.closing(conn.cursor()) as cursor:
                    cursor.execute(
                        f"SELECT key FROM state_variables WHERE LOWER(key) IN ({missing_placeholders})",
                        [m.lower() for m in missing],
                    )
                    for row in cursor.fetchall():
                        found.add(row["key"] if isinstance(row, sqlite3.Row) else row[0])
        return found

    def search_candidates(  # Boundary I/O: SQLite FTS5/PK candidate reader
        self,
        conn: sqlite3.Connection,
        query: str = "",
        limit: int = 100,
        words: list[str] | None = None,
        stems: list[str] | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Searches candidates using PK, prefix, and FTS5 full-text indexing (delegated to FtsSearchRepository)."""
        return self._fts_repo.search_candidates(conn, query=query, limit=limit, words=words, stems=stems)

    def get_arbitration_candidates(  # Boundary I/O: SQLite arbiter candidate reader
        self,
        conn: sqlite3.Connection,
        key: str,
        value: Any = None,
        limit: int = 100,
    ) -> dict[str, dict[str, Any]]:
        """Filters candidates for ConflictArbiter (delegated to FtsSearchRepository)."""
        return self._fts_repo.get_arbitration_candidates(conn, key=key, value=value, limit=limit)

    def get_constraint_candidates(  # Boundary I/O: SQLite Z3 constraint candidate reader
        self,
        conn: sqlite3.Connection,
        limit: int = 64,
    ) -> dict[str, dict[str, Any]]:
        """Fetches active rule/constraint/config records for Z3 SMT consistency checks."""
        return self._fts_repo.get_constraint_candidates(conn, limit=limit)

    def get_all(  # Boundary I/O: SQLite paginated KV reader
        self,
        conn: sqlite3.Connection,
        limit: int = 1000,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Paginated retrieval of all state variables."""
        eff_limit = max(1, min(int(limit), 5000))
        eff_offset = max(0, int(offset))
        with contextlib.closing(conn.cursor()) as cursor:
            cursor.execute(
                "SELECT key, value, confidence, timestamp, metadata, value_hash, falsifier, reach, derivation_envelope, epistemic_status FROM state_variables ORDER BY key LIMIT ? OFFSET ?",
                (eff_limit, eff_offset),
            )
            rows = cursor.fetchall()
            result: dict[str, Any] = {}
            for row in rows:
                try:
                    result[row["key"]] = self.row_to_state_dict(row)
                except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                    log_event("l2_semantic.repositories", "DEBUG", "row_to_state_dict fallback for %s: %s", row["key"], exc)
                    result[row["key"]] = {
                        "key": row["key"],
                        "value": str(row["value"]) if row["value"] is not None else "",
                        "confidence": float(row["confidence"]) if row["confidence"] is not None else 1.0,
                        "timestamp": float(row["timestamp"]) if row["timestamp"] is not None else 0.0,
                        "metadata": {},
                    }
            return result

    def get_recent(  # Boundary I/O: SQLite recent KV reader
        self,
        conn: sqlite3.Connection,
        max_age_seconds: float = 900.0,
        limit: int = 25,
    ) -> list[dict[str, Any]]:
        """Retrieves recent state variables sorted chronologically."""
        cutoff_ts = time.time() - max_age_seconds
        with contextlib.closing(conn.cursor()) as cursor:
            cursor.execute(
                "SELECT key, value, confidence, timestamp, metadata, value_hash, falsifier, reach, derivation_envelope, epistemic_status FROM state_variables WHERE timestamp >= ? ORDER BY timestamp DESC LIMIT ?",
                (cutoff_ts, limit),
            )
            rows = cursor.fetchall()
            results: list[dict[str, Any]] = []
            for row in rows:
                try:
                    results.append(self.row_to_state_dict(row))
                except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                    log_event("l2_semantic.repositories", "DEBUG", "get_recent row_to_state_dict fallback for %s: %s", row["key"], exc)
                    results.append({
                        "key": row["key"],
                        "value": str(row["value"]) if row["value"] is not None else "",
                        "confidence": float(row["confidence"]) if row["confidence"] is not None else 1.0,
                        "timestamp": float(row["timestamp"]) if row["timestamp"] is not None else 0.0,
                        "metadata": {},
                    })
            results.reverse()
            return results

    def _get_cp_repo(self) -> ControlPlaneRepository:
        return self._cp_repo

    def purge_stale_probe_keys(self, conn: sqlite3.Connection, prefixes: list[str]) -> int:
        """Purges test and probe keys matching given prefix patterns (delegated)."""
        return self._get_cp_repo().purge_stale_probe_keys(conn, prefixes)

    def batch_flag_stale_derivations(
        self,
        conn: sqlite3.Connection,
        current_ttt_step: int,
        step_delta_threshold: int = 50,
    ) -> list[str]:
        """Atomically flags active domain records with stale derivation epoch drift in control plane (delegated)."""
        return self._get_cp_repo().batch_flag_stale_derivations(
            conn, current_ttt_step, step_delta_threshold
        )

    def get_records_needing_revalidation(  # Boundary I/O: SQLite revalidation reader
        self,
        conn: sqlite3.Connection,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        """Retrieves top-K records marked needs_revalidation=True (delegated)."""
        return self._get_cp_repo().get_records_needing_revalidation(conn, limit=limit)

    def update_control_plane_derivation(  # Boundary I/O: SQLite JSON column updater
        self,
        conn: sqlite3.Connection,
        key: str,
        derivation_envelope: dict[str, Any],
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Updates derivation_envelope and metadata in control plane without touching ONNX or graph (delegated)."""
        self._get_cp_repo().update_control_plane_derivation(
            conn, key, derivation_envelope, metadata=metadata
        )

    @staticmethod
    def _row_to_source_trust(source_id: str, row: sqlite3.Row | None) -> SourceTrustRecord:
        if row is None:
            mean_t, var_t = beta_source_trust_stats(SOURCE_TRUST_PRIOR_ALPHA, SOURCE_TRUST_PRIOR_BETA)
            return SourceTrustRecord(
                source_id=source_id,
                alpha=SOURCE_TRUST_PRIOR_ALPHA,
                beta=SOURCE_TRUST_PRIOR_BETA,
                mean_trust=mean_t,
                variance=var_t,
                corroborations=0,
                falsifications=0,
                updated_at=0.0,
            )
        a = float(row["alpha"])
        b = float(row["beta"])
        mean_t, var_t = beta_source_trust_stats(a, b)
        return SourceTrustRecord(
            source_id=str(row["source_id"]),
            alpha=a,
            beta=b,
            mean_trust=mean_t,
            variance=var_t,
            corroborations=int(row["corroborations"] or 0),
            falsifications=int(row["falsifications"] or 0),
            updated_at=float(row["updated_at"] or 0.0),
        )

    def get_source_trust(self, conn: sqlite3.Connection, source_id: str) -> SourceTrustRecord:
        """Returns Beta-conjugate source trust record (neutral prior if unseen)."""
        sid = str(source_id or "user_explicit").strip() or "user_explicit"
        with contextlib.closing(conn.cursor()) as cur:
            cur.execute(
                "SELECT source_id, alpha, beta, corroborations, falsifications, updated_at "
                "FROM source_trust WHERE source_id = ?",
                (sid,),
            )
            return self._row_to_source_trust(sid, cur.fetchone())

    def ensure_source_trust(self, conn: sqlite3.Connection, source_id: str) -> SourceTrustRecord:
        """Idempotently seeds a neutral Beta-conjugate source trust row in SQLite if unseen."""
        sid = str(source_id or "user_explicit").strip() or "user_explicit"
        now = time.time()
        with contextlib.closing(conn.cursor()) as cur:
            cur.execute(
                "INSERT OR IGNORE INTO source_trust "
                "(source_id, alpha, beta, corroborations, falsifications, updated_at) "
                "VALUES (?, ?, ?, 0, 0, ?)",
                (sid, SOURCE_TRUST_PRIOR_ALPHA, SOURCE_TRUST_PRIOR_BETA, now),
            )
        return self.get_source_trust(conn, sid)

    def update_source_trust(
        self,
        conn: sqlite3.Connection,
        source_id: str,
        *,
        outcome: str,
        weight: float | None = None,
    ) -> SourceTrustRecord:
        """Atomically updates Beta(alpha_s, beta_s) on corroboration or falsification."""
        sid = str(source_id or "user_explicit").strip() or "user_explicit"
        cur_rec = self.get_source_trust(conn, sid)
        new_a, new_b = update_source_trust_beta(
            cur_rec.alpha, cur_rec.beta, outcome=outcome, weight=weight
        )
        norm_out = str(outcome or "").strip().lower()
        new_corr = cur_rec.corroborations + (1 if norm_out == "corroboration" else 0)
        new_fals = cur_rec.falsifications + (1 if norm_out == "falsification" else 0)
        now = time.time()
        with contextlib.closing(conn.cursor()) as cur:
            cur.execute(
                """
                INSERT INTO source_trust (source_id, alpha, beta, corroborations, falsifications, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(source_id) DO UPDATE SET
                    alpha = excluded.alpha,
                    beta = excluded.beta,
                    corroborations = excluded.corroborations,
                    falsifications = excluded.falsifications,
                    updated_at = excluded.updated_at
                """,
                (sid, new_a, new_b, new_corr, new_fals, now),
            )
        mean_t, var_t = beta_source_trust_stats(new_a, new_b)
        return SourceTrustRecord(
            source_id=sid,
            alpha=new_a,
            beta=new_b,
            mean_trust=mean_t,
            variance=var_t,
            corroborations=new_corr,
            falsifications=new_fals,
            updated_at=now,
        )

    def list_source_trust(self, conn: sqlite3.Connection) -> list[SourceTrustRecord]:
        """Lists all persisted source_trust records ordered by mean trust descending."""
        with contextlib.closing(conn.cursor()) as cur:
            cur.execute(
                "SELECT source_id, alpha, beta, corroborations, falsifications, updated_at "
                "FROM source_trust ORDER BY (alpha / (alpha + beta)) DESC, source_id ASC"
            )
            return [self._row_to_source_trust(str(r["source_id"]), r) for r in cur.fetchall()]


def export_kv_snapshot_arrow(
    conn: sqlite3.Connection,
    *,
    include_inactive: bool = False,
    limit: int = 0,
) -> pa.Table:
    """Canonical columnar projection of ``state_variables`` validated against ``KV_SNAPSHOT_ARROW_SCHEMA``."""
    where_sql = "" if include_inactive else "WHERE COALESCE(epistemic_status, 'active') IN ('active', 'NEEDS_REVERIFICATION')"
    limit_sql = f" LIMIT {int(limit)}" if int(limit) > 0 else ""
    sql = (
        "SELECT key, value, confidence, timestamp, metadata, epistemic_status "
        f"FROM state_variables {where_sql} ORDER BY timestamp DESC{limit_sql}"
    )
    keys: list[str] = []
    values_json: list[str] = []
    confidences: list[float] = []
    statuses: list[str] = []
    claim_sources: list[str] = []
    session_ids: list[str] = []
    timestamps: list[float] = []
    with contextlib.closing(conn.cursor()) as cur:
        cur.execute(sql)
        for row in cur.fetchall():
            raw_meta = row["metadata"]
            meta_d: dict[str, Any] = {}
            if isinstance(raw_meta, str) and raw_meta.strip():
                try:
                    parsed = native_json.loads(raw_meta)
                    if isinstance(parsed, dict):  # Boundary parse: SQLite JSON metadata column
                        meta_d = parsed
                except (ValueError, TypeError):
                    meta_d = {}
            raw_status = row["epistemic_status"] or meta_d.get("epistemic_status") or EpistemicStatus.ACTIVE.value
            try:
                status_enum = resolve_epistemic_status(str(raw_status))
            except ValueError:
                status_enum = EpistemicStatus.ACTIVE
            raw_val = row["value"]
            val_json = raw_val if isinstance(raw_val, str) else native_json.dumps_str(raw_val, default=str, ensure_ascii=False)
            keys.append(str(row["key"] or ""))
            values_json.append(val_json)
            confidences.append(float(row["confidence"] if row["confidence"] is not None else 1.0))
            statuses.append(status_enum.value)
            claim_sources.append(str(meta_d.get("claim_source") or meta_d.get("source_type") or "user_explicit"))
            session_ids.append(str(meta_d.get("session_id") or "default"))
            timestamps.append(float(row["timestamp"] if row["timestamp"] is not None else 0.0))
    if not keys:
        return KV_SNAPSHOT_ARROW_SCHEMA.empty_table()
    return pa.table(
        {
            "key": pa.array(keys, pa.string()),
            "value_json": pa.array(values_json, pa.string()),
            "confidence": pa.array(confidences, pa.float32()),
            "epistemic_status": pa.array(statuses, pa.string()),
            "claim_source": pa.array(claim_sources, pa.string()),
            "session_id": pa.array(session_ids, pa.string()),
            "timestamp": pa.array(timestamps, pa.float64()),
        },
        schema=KV_SNAPSHOT_ARROW_SCHEMA,
    )

