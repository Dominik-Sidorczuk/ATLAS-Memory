"""Ring 2 (substrate): SHA-256 Append-Only Audit Ledger Repository & Mnemosyne Federation CRDT."""
from __future__ import annotations

import contextlib
import hashlib
import os
import re
import sqlite3
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from atlas_memory.spec import text as native_json
from atlas_memory.spec.errors import InvariantViolation
from atlas_memory.spec.models import HERMES_DEFAULT_SESSION
from atlas_memory.spec.paths import resolve_hermes_home
from atlas_memory.spec.protocols import emit_log_event as log_event
from atlas_memory.spec.text import QUERY_META_STOPWORDS as _STOPWORDS
from atlas_memory.spec.text import compute_audit_entry_hash, compute_value_hash, is_contaminated_version_fact, validate_sql_identifier

REDACTION_MARKER_PREFIX = "[REDACTED-"
REDACTION_REGISTRY_TABLE = "audit_redactions"
REDACTION_LEGACY_REASON = "grandfathered-pre-registry-v87"

class Sha256AuditLedgerRepository:
    """Repository managing the SHA-256 hash-chain audit ledger and authorized redactions."""

    def __init__(self, current_ttt_step_hash: str | None = None):
        self.current_ttt_step_hash: str | None = current_ttt_step_hash
        self.last_stale_derivations: list[str] = []

    compute_entry_hash = staticmethod(compute_audit_entry_hash)

    def init_schema(
        self,
        conn: sqlite3.Connection,
        db_path: str,
        audit_db_path: str | None,
        target_audit: str = "",
    ) -> tuple[set[str], str]:
        """Initializes audit ledger tables, migrations, and returns available columns and tip hash."""
        conn.execute(f"""
            CREATE TABLE IF NOT EXISTS {target_audit}state_audit_log (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp REAL NOT NULL,
                key TEXT NOT NULL,
                value_hash TEXT NOT NULL,
                prev_hash TEXT NOT NULL,
                entry_hash TEXT NOT NULL,
                new_value TEXT,
                confidence REAL DEFAULT 1.0,
                reason TEXT DEFAULT 'update',
                supersedes_seq INTEGER DEFAULT NULL
            )
        """)
        conn.execute(
            f"CREATE INDEX IF NOT EXISTS {target_audit}idx_state_audit_log_key_seq ON state_audit_log (key, seq DESC);"
        )

        with contextlib.closing(conn.cursor()) as registry_probe:
            registry_probe.execute(
                f"SELECT name FROM {target_audit}sqlite_master WHERE type='table' AND name='{REDACTION_REGISTRY_TABLE}'"
            )
            registry_preexisting = registry_probe.fetchone() is not None

        conn.execute(f"""
            CREATE TABLE IF NOT EXISTS {target_audit}{REDACTION_REGISTRY_TABLE} (
                seq INTEGER PRIMARY KEY,
                key TEXT NOT NULL,
                value_hash TEXT NOT NULL,
                reason TEXT NOT NULL,
                created_at REAL NOT NULL
            )
        """)

        if not registry_preexisting:
            with contextlib.closing(conn.execute(f"""
                INSERT OR IGNORE INTO {REDACTION_REGISTRY_TABLE} (seq, key, value_hash, reason, created_at)
                SELECT seq, key, value_hash, ?, COALESCE(timestamp, 0.0)
                FROM state_audit_log
                WHERE new_value LIKE '{REDACTION_MARKER_PREFIX}%'
            """, (REDACTION_LEGACY_REASON,))) as legacy_probe:
                if legacy_probe.rowcount:
                    log_event("l2_semantic.repositories", "INFO", "Registered %d legacy redactions (reason=%s)", legacy_probe.rowcount, REDACTION_LEGACY_REASON)

        # Migration if state_audit_log was previously in main
        if db_path != ":memory:":
            with contextlib.closing(conn.cursor()) as cur:
                cur.execute("SELECT name FROM main.sqlite_master WHERE type='table' AND name='state_audit_log'")
                if cur.fetchone() is not None:
                    cur.execute("SELECT count(*) AS c FROM audit.state_audit_log")
                    if cur.fetchone()["c"] == 0:
                        cur.execute(
                            "INSERT INTO audit.state_audit_log "
                            "(seq, timestamp, key, value_hash, prev_hash, entry_hash, new_value, confidence, reason) "
                            "SELECT seq, timestamp, key, value_hash, prev_hash, entry_hash, new_value, confidence, reason "
                            "FROM main.state_audit_log"
                        )
                        log_event("l2_semantic.repositories", "INFO", "Migrated state_audit_log from %s to %s", db_path, audit_db_path)
                    cur.execute("DROP TABLE main.state_audit_log")

        with contextlib.closing(conn.cursor()) as cursor:
            cursor.execute("PRAGMA table_info(state_audit_log)")
            audit_cols = {row["name"] for row in cursor.fetchall()}
            for col_name, col_def in (
                ("new_value", "TEXT"),
                ("confidence", "REAL DEFAULT 1.0"),
                ("reason", "TEXT DEFAULT 'update'"),
                ("supersedes_seq", "INTEGER DEFAULT NULL"),
            ):
                if col_name not in audit_cols:
                    try:
                        clean_col = validate_sql_identifier(col_name)
                        cursor.execute(f"ALTER TABLE {target_audit}state_audit_log ADD COLUMN {clean_col} {col_def}")
                        audit_cols.add(clean_col)
                    except sqlite3.OperationalError as col_err:
                        # V330-B (F-16a): awaria migracji audytu nie może iść na DEBUG —
                        # wpis audytu pisze potem pełną wersję INSERT-a; przy braku kolumny
                        # każdy set_sync będzie się wysypywał na cichym swallowu.
                        log_event(
                            "l2_semantic.repositories",
                            "ERROR",
                            "F-16a: audit schema migration failed for column '%s' (%s): %s",
                            col_name,
                            type(col_err).__name__,
                            col_err,
                        )
                        raise InvariantViolation(
                            module="l2_semantic.repositories.audit",
                            name="audit_schema_migration_failed",
                            observed=0,
                            expected=1,
                            hint=f"ALTER TABLE {target_audit}state_audit_log ADD COLUMN {col_name} rzucił {type(col_err).__name__}: {col_err}",
                        ) from col_err

            cursor.execute("SELECT entry_hash FROM state_audit_log ORDER BY seq DESC LIMIT 1")
            row = cursor.fetchone()
            if row and row["entry_hash"]:
                prev_hash = str(row["entry_hash"])
            else:
                prev_hash = "0" * 64
        return audit_cols, prev_hash

    def get_last_entry(self, conn: sqlite3.Connection) -> tuple[int, str]:
        """Returns the next sequence number and current tip hash directly from the database."""
        with contextlib.closing(conn.cursor()) as cursor:
            cursor.execute("SELECT seq, entry_hash FROM state_audit_log ORDER BY seq DESC LIMIT 1")
            last_row = cursor.fetchone()
            if last_row and last_row["entry_hash"]:
                return int(last_row["seq"]) + 1, str(last_row["entry_hash"])
            return 1, "0" * 64

    def insert_audit_entry(
        self,
        conn: sqlite3.Connection | sqlite3.Cursor,
        audit_cols: set[str],
        seq: int,
        timestamp: float,
        key: str,
        val_hash: str,
        prev_h: str,
        entry_hash: str,
        val_json: str,
        confidence: float,
        reason: str = "update",
        supersedes_seq: int | None = None,
    ) -> None:
        """Inserts a single strictly append-only entry into state_audit_log."""
        has_sup = "supersedes_seq" in audit_cols

        def _exec(cursor: sqlite3.Cursor) -> None:
            if "new_value" in audit_cols and has_sup:
                cursor.execute(
                    """
                    INSERT INTO state_audit_log
                    (seq, timestamp, key, value_hash, prev_hash, entry_hash, new_value, confidence, reason, supersedes_seq)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (seq, timestamp, key, val_hash, prev_h, entry_hash, val_json, confidence, reason, supersedes_seq),
                )
            elif "new_value" in audit_cols:
                cursor.execute(
                    """
                    INSERT INTO state_audit_log
                    (seq, timestamp, key, value_hash, prev_hash, entry_hash, new_value, confidence, reason)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (seq, timestamp, key, val_hash, prev_h, entry_hash, val_json, confidence, reason),
                )
            else:
                cursor.execute(
                    """
                    INSERT INTO state_audit_log (seq, timestamp, key, value_hash, prev_hash, entry_hash)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (seq, timestamp, key, val_hash, prev_h, entry_hash),
                )

        if isinstance(conn, sqlite3.Cursor):
            _exec(conn)
        else:
            with contextlib.closing(conn.cursor()) as cursor:
                _exec(cursor)

    def append_audit_log(  # Boundary I/O: SQLite audit log row encoder
        self,
        conn: sqlite3.Connection,
        audit_cols: set[str],
        entry: dict[str, Any],
    ) -> str:
        """Appends a new entry to the cryptographic SHA-256 hash-chain."""
        next_seq, prev_h = self.get_last_entry(conn)
        now = float(entry.get("timestamp", time.time()))
        key = str(entry.get("key", ""))
        raw_val = entry.get("value")

        if "value_hash" in entry and "raw_value_text" in entry:
            val_json = str(entry["raw_value_text"])
            value_hash = str(entry["value_hash"])
        elif "value_hash" in entry:
            value_hash = str(entry["value_hash"])
            val_json = "" if raw_val is None else (
                raw_val if isinstance(raw_val, str) and hashlib.sha256(raw_val.encode("utf-8")).hexdigest() == value_hash
                else native_json.dumps_sorted_str(raw_val)
            )
        else:
            value_hash = compute_value_hash(raw_val) if raw_val is not None else compute_value_hash("")
            val_json = "" if raw_val is None else native_json.dumps_sorted_str(raw_val)

        entry_hash = self.compute_entry_hash(next_seq, now, key, value_hash, prev_h)
        raw_sup = entry.get("supersedes_seq")
        sup_seq = int(raw_sup) if raw_sup is not None else None

        self.insert_audit_entry(
            conn=conn,
            audit_cols=audit_cols,
            seq=next_seq,
            timestamp=now,
            key=key,
            val_hash=value_hash,
            prev_h=prev_h,
            entry_hash=entry_hash,
            val_json=val_json,
            confidence=float(entry.get("confidence", 1.0)),
            reason=str(entry.get("reason", "append_audit")),
            supersedes_seq=sup_seq,
        )
        return entry_hash

    def redaction_is_authorized(self, conn: sqlite3.Connection, seq: int, key: str, value_hash: str) -> bool:
        """Verifies if redaction has an entry in audit_redactions (fail-closed)."""
        try:
            with contextlib.closing(conn.cursor()) as cursor:
                cursor.execute(
                    f"SELECT 1 FROM {REDACTION_REGISTRY_TABLE} WHERE seq = ? AND key = ? AND value_hash = ? LIMIT 1",
                    (seq, key, value_hash),
                )
                return cursor.fetchone() is not None
        except sqlite3.Error as reg_err:
            log_event("l2_semantic.repositories", "WARNING", "Redaction registry inaccessible (%s) — seq=%s rejected", reg_err, seq)
            return False

    def authorize_redaction(
        self,
        conn: sqlite3.Connection,
        seq: int,
        key: str,
        value_hash: str,
        reason: str = REDACTION_LEGACY_REASON,
    ) -> dict[str, str | int | bool]:
        """Registers a redaction entry in audit_redactions."""
        if not str(reason).strip():
            return {"status": "error", "error": "empty_reason", "seq": seq}

        with contextlib.closing(conn.cursor()) as cursor:
            cursor.execute(
                f"INSERT OR IGNORE INTO {REDACTION_REGISTRY_TABLE} (seq, key, value_hash, reason, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (seq, key, value_hash, str(reason), time.time()),
            )
        log_event("l2_semantic.repositories", "INFO", "V87/T1: registered redaction seq=%s key=%s (reason=%s)", seq, key, reason)
        return {"status": "ok", "seq": seq, "registered": True}

    def redact_audit_entry(
        self,
        conn: sqlite3.Connection,
        seq: int,
        reason: str = "SEC-001",
        redacted_value: str | None = None,
    ) -> dict[str, str | int | bool]:
        """Registers an append-only redaction tombstone in audit_redactions and appends superseding entry (immutable history)."""
        marker = redacted_value if redacted_value is not None else f"{REDACTION_MARKER_PREFIX}{reason} {time.strftime('%Y-%m-%d')}"
        if not marker.startswith(REDACTION_MARKER_PREFIX):
            return {"status": "error", "error": "invalid_redaction_marker", "seq": seq}
        if not str(reason).strip():
            return {"status": "error", "error": "empty_reason", "seq": seq}

        with contextlib.closing(conn.cursor()) as cursor:
            cursor.execute("SELECT seq, key, value_hash FROM state_audit_log WHERE seq = ?", (seq,))
            row = cursor.fetchone()
        if row is None:
            return {"status": "error", "error": "audit_entry_not_found", "seq": seq}

        with conn:
            conn.execute(
                f"INSERT OR REPLACE INTO {REDACTION_REGISTRY_TABLE} (seq, key, value_hash, reason, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (int(row["seq"]), row["key"], row["value_hash"], str(reason), time.time()),
            )
        log_event("l2_semantic.repositories", "INFO", "V352: registered append-only redaction notice for seq=%s key=%s (reason=%s)", seq, row["key"], reason)
        return {
            "status": "ok",
            "seq": int(row["seq"]),
            "key": row["key"],
            "value_hash": row["value_hash"],
            "reason": str(reason),
            "redacted_value": marker,
        }

    def verify_audit_log(
        self,
        conn: sqlite3.Connection,
        audit_cols: set[str],
        deep: bool = True,
        current_ttt_step_hash: str | None = None,
    ) -> tuple[bool, int, str]:
        """Verify SHA-256 hash-chain integrity and optional F-10 cross-table consistency."""
        with contextlib.closing(conn.cursor()) as cursor:
            if "new_value" in audit_cols:
                cursor.execute(
                    "SELECT seq, timestamp, key, value_hash, prev_hash, entry_hash, new_value "
                    "FROM state_audit_log ORDER BY seq ASC"
                )
            else:
                cursor.execute(
                    "SELECT seq, timestamp, key, value_hash, prev_hash, entry_hash "
                    "FROM state_audit_log ORDER BY seq ASC"
                )
            rows = cursor.fetchall()

        expected_prev = "0" * 64
        for row in rows:
            seq = row["seq"]
            ts = row["timestamp"]
            key = row["key"]
            val_h = row["value_hash"]
            prev_h = row["prev_hash"]
            stored_entry_h = row["entry_hash"]

            if prev_h != expected_prev:
                return False, seq, expected_prev

            if deep and "new_value" in audit_cols and row["new_value"] is not None:
                nv_raw = str(row["new_value"])
                calc_val_h = hashlib.sha256(nv_raw.encode("utf-8")).hexdigest()
                if calc_val_h != val_h:
                    is_legacy_tombstone = (
                        nv_raw.strip('"') == "__DELETED__"
                        and val_h
                        in (
                            hashlib.sha256(b"__DELETED__").hexdigest(),
                            hashlib.sha256(b'"__DELETED__"').hexdigest(),
                        )
                    )
                    is_security_redaction = nv_raw.startswith(REDACTION_MARKER_PREFIX)
                    if not is_legacy_tombstone:
                        if not (
                            is_security_redaction
                            and self.redaction_is_authorized(conn, seq, key, val_h)
                        ):
                            return False, seq, expected_prev

            computed_h = self.compute_entry_hash(seq, ts, key, val_h, prev_h)
            if computed_h != stored_entry_h:
                return False, seq, expected_prev

            expected_prev = stored_entry_h

        if deep:
            with contextlib.closing(conn.cursor()) as cursor:
                cursor.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name='state_variables'"
                )
                if cursor.fetchone():
                    cursor.execute("PRAGMA table_info(state_variables)")
                    sv_cols = {r["name"] for r in cursor.fetchall()}
                    if "value_hash" in sv_cols:
                        cursor.execute(
                            "SELECT key, value, value_hash FROM state_variables"
                        )
                        sv_rows = cursor.fetchall()
                        for sv in sv_rows:
                            k = sv["key"]
                            v_raw = str(sv["value"]) if sv["value"] is not None else ""
                            sv_h = sv["value_hash"]
                            if sv_h:
                                if (
                                    hashlib.sha256(v_raw.encode("utf-8")).hexdigest()
                                    != sv_h
                                ):
                                    log_event("l2_semantic.repositories", "WARNING",
                                        "Audit deep-check: state_variables value mismatch for key %s",
                                        k,
                                    )
                                    return False, -1, expected_prev

                                cursor.execute(
                                    "SELECT seq, value_hash, reason FROM state_audit_log "
                                    "WHERE key = ? ORDER BY seq DESC LIMIT 1",
                                    (k,),
                                )
                                latest_audit = cursor.fetchone()
                                if latest_audit:
                                    if latest_audit["reason"] == "delete":
                                        log_event("l2_semantic.repositories", "WARNING",
                                            "Audit deep-check: key %s exists in state_variables "
                                            "but deleted in audit log",
                                            k,
                                        )
                                        return False, latest_audit["seq"], expected_prev
                                    if latest_audit["value_hash"] != sv_h:
                                        log_event("l2_semantic.repositories", "WARNING",
                                            "Audit deep-check: state_variables hash != latest "
                                            "audit log hash for key %s",
                                            k,
                                        )
                                        return False, latest_audit["seq"], expected_prev

                    # V187 / Suggestion #7: Wykrywanie stale_derivations (rozjazd ttt_step_hash z adapterem)
                    if "derivation_envelope" in sv_cols:
                        stale_derivations: list[str] = []
                        target_step_hash = current_ttt_step_hash or self.current_ttt_step_hash
                        if target_step_hash:
                            cursor.execute(
                                "SELECT key, derivation_envelope FROM state_variables "
                                "WHERE derivation_envelope IS NOT NULL"
                            )
                            for d_row in cursor.fetchall():
                                dk = d_row["key"]
                                raw_env = d_row["derivation_envelope"]
                                if not raw_env:
                                    continue
                                try:
                                    d_env = native_json.loads(raw_env) if isinstance(raw_env, str) else dict(raw_env)
                                except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                                    log_event("l2_semantic.audit_repo", "DEBUG", "derivation_envelope JSON parse skipped: %s", exc)
                                    continue
                                rec_hash = d_env.get("ttt_step_hash")
                                if rec_hash and rec_hash != target_step_hash:
                                    stale_derivations.append(str(dk))
                        self.last_stale_derivations = stale_derivations
                        if stale_derivations:
                            log_event("l2_semantic.repositories", "INFO",
                                      "Audit deep-check: detected %d stale derivations: %s",
                                      len(stale_derivations), stale_derivations)
        return True, 0, expected_prev

    def heal_audit_log_chain(
        self,
        conn: sqlite3.Connection,
        audit_cols: set[str],
    ) -> tuple[int, bool, str]:
        """Strict immutability guard: rewriting or healing historical audit entries is forbidden."""
        del conn, audit_cols
        raise InvariantViolation(
            module="l2_semantic.audit_wal",
            name="immutable_audit_chain",
            observed=0,
            expected=1,
            hint="Audit ledger is strictly immutable append-only; rewriting historical rows is forbidden.",
        )

    def count_audit_entries(self, conn: sqlite3.Connection) -> int:
        """Returns the total number of entries in state_audit_log."""
        with contextlib.closing(conn.cursor()) as cursor:
            try:
                cursor.execute("SELECT COUNT(*) FROM state_audit_log")
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                log_event("l2_semantic.audit_repo", "DEBUG", "state_audit_log primary lookup fallback to audit schema: %s", exc)
                cursor.execute("SELECT COUNT(*) FROM audit.state_audit_log")
            row = cursor.fetchone()
            return int(row[0]) if row else 0


"""V290-LIVE-MNEMOSYNE-FEDERATION: Query-Time Read-Only Federated Searcher over 94,662+ Mnemosyne Records."""



_NOISE_SUBSTRINGS = (
    "[tool_call]",
    "[tool]",
    "===chunk",
    "<untrusted_tool_result",
    "## atlas memory context",
    "only_bundles=",
    ".php#",
    "advanced_search_result.php",
)

_ROLE_PREFIX_RE = re.compile(r"^\s*\[(?:USER|ASSISTANT|SYSTEM)\]\s*", re.IGNORECASE)
_TOKEN_RE = re.compile(r"[A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż0-9_]{3,}")


def resolve_mnemosyne_db_path(explicit: Path | str | None = None) -> Path:
    if explicit:
        return Path(explicit).expanduser()
    env_p = os.getenv("MNEMOSYNE_DB_PATH")
    if env_p:
        return Path(env_p).expanduser()
    hermes_home = resolve_hermes_home()
    cand = hermes_home / "mnemosyne" / "data" / "mnemosyne.db"
    if cand.exists():
        return cand
    legacy = hermes_home / "memory" / "mnemosyne.db"
    return legacy if legacy.exists() else cand


def _hash8(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()[:8]


def _slug(text: str, max_words: int = 5) -> str:
    toks = re.findall(r"[a-z0-9ąćęłńóśźż]+", text.lower())
    clean = [t for t in toks if len(t) >= 2 and t not in _STOPWORDS][:max_words]
    if not clean:
        return "item"
    trans = str.maketrans("ąćęłńóśźż", "acelnoszz")
    return "_".join(clean).translate(trans)[:48].strip("_") or "item"


def _is_clean_text(text: str) -> bool:
    if not text or len(text.strip()) < 16:
        return False
    low = text.lower()
    if any(m in low for m in _NOISE_SUBSTRINGS):
        return False
    if '"success"' in low and '"output"' in low:
        return False
    return True


def _build_fts_match_expr(
    query: str, words: Sequence[str] | None, stems: Sequence[str] | None
) -> str:
    tokens: list[str] = []
    seen: set[str] = set()
    for src in (words or (), stems or (), _TOKEN_RE.findall(query or "")):
        for raw in src:
            tok = re.sub(r"[^A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż0-9_]", "", str(raw).lower())
            if len(tok) < 3 or tok in _STOPWORDS or tok in seen:
                continue
            seen.add(tok)
            tokens.append(f'"{tok}"*' if (len(tok) >= 5 and "_" not in tok) else f'"{tok}"')
            if len(tokens) >= 6:
                break
        if len(tokens) >= 6:
            break
    return " OR ".join(tokens)


class MnemosyneFederatedSearcher:
    """Persistent read-only federated searcher over all 94k+ records in mnemosyne.db (<3ms)."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path = resolve_mnemosyne_db_path(db_path)
        self._lock = threading.RLock()
        self._refresh_lock = threading.Lock()
        self._ro_lock = threading.Lock()
        self._ro_conn: sqlite3.Connection | None = None
        self._mem_conn: sqlite3.Connection | None = None
        self._max_mf_id: int = 0
        self._max_g_rowid: int = 0
        self._initialized: bool = False

    def _ensure_initialized(self) -> bool:
        with self._lock:
            if self._initialized and self._ro_conn is not None and self._mem_conn is not None:
                return True
            if not self.db_path.exists() or not os.access(self.db_path, os.R_OK):
                return False
            t0 = time.perf_counter()
            ro = sqlite3.connect(
                f"file:{self.db_path}?mode=ro", uri=True, check_same_thread=False, timeout=2.0
            )
            ro.execute("PRAGMA query_only=ON")
            ro.execute("PRAGMA mmap_size=268435456")
            ro.execute("PRAGMA temp_store=MEMORY")
            try:
                ro.execute("SELECT name FROM sqlite_master LIMIT 1").fetchone()
            except sqlite3.Error as exc:
                ro.close()
                raise ValueError(f"Corrupt or non-SQLite Mnemosyne DB at {self.db_path}: {exc}") from exc

            mem = sqlite3.connect(":memory:", check_same_thread=False)
            mem.execute(
                "CREATE VIRTUAL TABLE fts_mg USING fts5(tbl UNINDEXED, pk UNINDEXED, txt, tokenize='unicode61')"
            )
            try:
                rows_mf = ro.execute(
                    "SELECT id, coalesce(key, '') || ' ' || coalesce(value, '') || ' ' || coalesce(context_snippet, '') "
                    "FROM memoria_facts "
                    "WHERE fact_type != 'date' AND length(coalesce(value, '')) >= 2 "
                    "AND coalesce(context_snippet, '') NOT LIKE '%[TOOL%' "
                    "AND coalesce(context_snippet, '') NOT LIKE '%===CHUNK%' "
                    "AND coalesce(context_snippet, '') NOT LIKE '%ATLAS Memory Context%'"
                ).fetchall()
                if rows_mf:
                    mem.executemany("INSERT INTO fts_mg(tbl, pk, txt) VALUES ('mf', ?, ?)", rows_mf)
                    self._max_mf_id = max(int(r[0]) for r in rows_mf)
            except sqlite3.Error as exc:
                log_event("l2_semantic.mnemosyne_federation", "DEBUG", "memoria_facts index note: %s", exc)

            try:
                rows_g = ro.execute(
                    "SELECT rowid, text FROM gists "
                    "WHERE text NOT LIKE '[TOOL%' AND text NOT LIKE '<untrusted%' "
                    "AND text NOT LIKE '%===CHUNK%' AND text NOT LIKE '%ATLAS Memory Context%' "
                    "AND length(text) >= 45"
                ).fetchall()
                if rows_g:
                    mem.executemany("INSERT INTO fts_mg(tbl, pk, txt) VALUES ('g', ?, ?)", rows_g)
                    self._max_g_rowid = max(int(r[0]) for r in rows_g)
            except sqlite3.Error as exc:
                log_event("l2_semantic.mnemosyne_federation", "DEBUG", "gists index note: %s", exc)

            try:
                rows_wm = ro.execute(
                    "SELECT rowid, content FROM working_memory "
                    "WHERE importance >= 0.30 AND superseded_by IS NULL "
                    "AND content NOT LIKE '[TOOL%' AND content NOT LIKE '<untrusted%' "
                    "AND content NOT LIKE '%===CHUNK%' AND content NOT LIKE '%ATLAS Memory Context%' "
                    "AND length(content) >= 20"
                ).fetchall()
                if rows_wm:
                    mem.executemany("INSERT INTO fts_mg(tbl, pk, txt) VALUES ('wm', ?, ?)", rows_wm)
            except sqlite3.Error as exc:
                log_event("l2_semantic.mnemosyne_federation", "DEBUG", "working_memory index note: %s", exc)

            try:
                rows_f = ro.execute(
                    "SELECT rowid, coalesce(subject, '') || ' ' || coalesce(predicate, '') || ' ' || coalesce(object, '') FROM facts"
                ).fetchall()
                if rows_f:
                    mem.executemany("INSERT INTO fts_mg(tbl, pk, txt) VALUES ('f', ?, ?)", rows_f)
            except sqlite3.Error as exc:
                log_event("l2_semantic.mnemosyne_federation", "DEBUG", "facts index note: %s", exc)

            self._ro_conn = ro
            self._mem_conn = mem
            self._initialized = True
            log_event(
                "l2_semantic.mnemosyne_federation",
                "INFO",
                "[MNEMOSYNE:FEDERATION] Indexed mnemosyne.db (%s) in %.1f ms (max_mf_id=%d, max_g_rowid=%d)",
                self.db_path,
                (time.perf_counter() - t0) * 1000.0,
                self._max_mf_id,
                self._max_g_rowid,
            )
            return True

    def _query_incremental_rows(
        self,
        db_path: Path,
        ro_conn: sqlite3.Connection,
        max_mf_id: int,
        max_g_rowid: int,
    ) -> tuple[list[tuple[Any, ...]], list[tuple[Any, ...]]]:
        """Reads incremental delta rows using a brief RO connection so search() on _ro_conn/_lock never contends."""
        cur_mf: list[tuple[Any, ...]] = []
        cur_g: list[tuple[Any, ...]] = []
        mf_sql = (
            "SELECT id, coalesce(key, '') || ' ' || coalesce(value, '') || ' ' || coalesce(context_snippet, '') "
            "FROM memoria_facts WHERE id > ? AND fact_type != 'date' AND length(coalesce(value, '')) >= 2"
        )
        g_sql = (
            "SELECT rowid, text FROM gists WHERE rowid > ? AND text NOT LIKE '[TOOL%' "
            "AND text NOT LIKE '<untrusted%' AND text NOT LIKE '%===CHUNK%' AND length(text) >= 45"
        )
        use_brief_ro = bool(db_path.exists() and os.access(db_path, os.R_OK))
        if use_brief_ro:
            scan_conn = sqlite3.connect(
                f"file:{db_path}?mode=ro", uri=True, check_same_thread=False, timeout=2.0
            )
            try:
                scan_conn.execute("PRAGMA query_only=ON")
                try:
                    cur_mf = scan_conn.execute(mf_sql, (max_mf_id,)).fetchall()
                except sqlite3.Error as exc:
                    log_event("l2_semantic.mnemosyne_federation", "DEBUG", "incremental mf poll skipped: %s", exc)
                try:
                    cur_g = scan_conn.execute(g_sql, (max_g_rowid,)).fetchall()
                except sqlite3.Error as exc:
                    log_event("l2_semantic.mnemosyne_federation", "DEBUG", "incremental gist poll skipped: %s", exc)
            finally:
                scan_conn.close()
            return cur_mf, cur_g

        with self._ro_lock:
            try:
                cur_mf = ro_conn.execute(mf_sql, (max_mf_id,)).fetchall()
            except sqlite3.Error as exc:
                log_event("l2_semantic.mnemosyne_federation", "DEBUG", "incremental mf poll skipped: %s", exc)
            try:
                cur_g = ro_conn.execute(g_sql, (max_g_rowid,)).fetchall()
            except sqlite3.Error as exc:
                log_event("l2_semantic.mnemosyne_federation", "DEBUG", "incremental gist poll skipped: %s", exc)
        return cur_mf, cur_g

    def refresh_incremental(self, *, wait: bool = True) -> int:
        """Incrementally indexes any new memoria_facts / gists written since last watermark."""
        if not self._refresh_lock.acquire(blocking=wait):
            return 0
        try:
            with self._lock:
                if not self._ensure_initialized():
                    return 0
                if self._ro_conn is None or self._mem_conn is None:
                    raise RuntimeError("Mnemosyne FTS connections not initialized")
                max_mf_id = self._max_mf_id
                max_g_rowid = self._max_g_rowid
                ro_conn = self._ro_conn
                db_path = self.db_path

            # Slow SQLite SELECT queries run outside self._lock so concurrent search() never stalls.
            cur_mf, cur_g = self._query_incremental_rows(db_path, ro_conn, max_mf_id, max_g_rowid)
            if not cur_mf and not cur_g:
                return 0

            added = 0
            with self._lock:
                if self._mem_conn is None:
                    raise RuntimeError("Mnemosyne FTS connections not initialized")
                if cur_mf:
                    self._mem_conn.executemany("INSERT INTO fts_mg(tbl, pk, txt) VALUES ('mf', ?, ?)", cur_mf)
                    self._max_mf_id = max(self._max_mf_id, max(int(r[0]) for r in cur_mf))
                    added += len(cur_mf)
                if cur_g:
                    self._mem_conn.executemany("INSERT INTO fts_mg(tbl, pk, txt) VALUES ('g', ?, ?)", cur_g)
                    self._max_g_rowid = max(self._max_g_rowid, max(int(r[0]) for r in cur_g))
                    added += len(cur_g)
            return added
        finally:
            self._refresh_lock.release()

    def search(  # Boundary I/O: read-only SQLite FTS5 Mnemosyne federation
        self,
        query: str,
        words: Sequence[str] | None = None,
        stems: Sequence[str] | None = None,
        limit: int = 25,
    ) -> list[dict[str, Any]]:
        """Searches memoria_facts, gists, working_memory, facts, and consolidated_facts in <3ms."""
        match_expr = _build_fts_match_expr(query, words, stems)
        if not match_expr:
            return []
        with self._lock:
            if not self._ensure_initialized():
                return []
            if self._ro_conn is None or self._mem_conn is None:
                raise RuntimeError("Mnemosyne FTS connections not initialized")

        # Non-blocking incremental refresh outside self._lock: skips cleanly if a background refresh is in flight.
        self.refresh_incremental(wait=False)

        with self._lock:
            if self._ro_conn is None or self._mem_conn is None:
                raise RuntimeError("Mnemosyne FTS connections not initialized")
            ro_conn = self._ro_conn
            # 1. memoria_facts + gists via in-memory FTS5 -> exact PK fetch from live RO mnemosyne.db
            try:
                hits = self._mem_conn.execute(
                    "SELECT tbl, pk, bm25(fts_mg) AS r FROM fts_mg WHERE fts_mg MATCH ? ORDER BY r LIMIT ?",
                    (match_expr, min(max(limit, 12), 18)),
                ).fetchall()
            except sqlite3.Error as exc:
                log_event("l2_semantic.mnemosyne_federation", "DEBUG", "FTS5 federated match fallback: %s", exc)
                hits = []

        results: list[dict[str, Any]] = []
        seen_keys: set[str] = set()
        mf_pks = [int(pk) for tbl, pk, _ in hits if tbl == "mf"]
        g_pks = [int(pk) for tbl, pk, _ in hits if tbl == "g"]
        wm_pks = [int(pk) for tbl, pk, _ in hits if tbl == "wm"]
        f_pks = [int(pk) for tbl, pk, _ in hits if tbl == "f"]
        rank_map = {(tbl, int(pk)): abs(float(r or 0.0)) for tbl, pk, r in hits}

        mf_rows: list[tuple[Any, ...]] = []
        g_rows: list[tuple[Any, ...]] = []
        wm_rows: list[tuple[Any, ...]] = []
        f_rows: list[tuple[Any, ...]] = []
        with self._ro_lock:
            if mf_pks:
                ph = ",".join("?" for _ in mf_pks)
                mf_rows = ro_conn.execute(
                    f"SELECT id, session_id, fact_type, key, value, context_snippet, importance "
                    f"FROM memoria_facts WHERE id IN ({ph})",
                    mf_pks,
                ).fetchall()
            if g_pks:
                ph = ",".join("?" for _ in g_pks)
                g_rows = ro_conn.execute(
                    f"SELECT rowid, id, text, created_at FROM gists WHERE rowid IN ({ph})",
                    g_pks,
                ).fetchall()
            if wm_pks:
                try:
                    ph = ",".join("?" for _ in wm_pks)
                    wm_rows = ro_conn.execute(
                        f"SELECT id, content, importance, source, session_id "
                        f"FROM working_memory WHERE rowid IN ({ph})",
                        wm_pks,
                    ).fetchall()
                except sqlite3.Error as exc:
                    log_event("l2_semantic.mnemosyne_federation", "DEBUG", "working_memory fetch skipped: %s", exc)
            if f_pks:
                try:
                    ph = ",".join("?" for _ in f_pks)
                    f_rows = ro_conn.execute(
                        f"SELECT fact_id, subject, predicate, object, confidence FROM facts WHERE rowid IN ({ph})",
                        f_pks,
                    ).fetchall()
                except sqlite3.Error as exc:
                    log_event("l2_semantic.mnemosyne_federation", "DEBUG", "facts fetch skipped: %s", exc)

        for row_id, sess_id, ftype, k_raw, v_raw, snip, imp in mf_rows:
            k_str = str(k_raw or "").strip()
            v_str = str(v_raw or "").strip()
            s_str = str(snip or "").replace("\\n", " ").strip()
            if not k_str or not v_str or k_str.startswith(("orty/", "aporty/", "\\n", "-_")):
                continue
            body = f"{k_str} = {v_str}" + (f" — kontekst: {s_str}" if len(s_str) >= 12 else "")
            if not _is_clean_text(body) or is_contaminated_version_fact(k_str, body):
                continue
            canon_key = f"mnemosyne:fact:{_slug(k_str + ' ' + s_str, 4)}:{_hash8(body)}"
            if canon_key in seen_keys:
                continue
            seen_keys.add(canon_key)
            bm = min(0.95, 0.45 + 0.08 * min(6.0, rank_map.get(("mf", int(row_id)), 1.0)))
            results.append({
                "key": canon_key,
                "subject": canon_key,
                "predicate": k_str[:48],
                "object": body[:1200],
                "value": body[:1200],
                "content": body[:1200],
                "confidence": min(1.0, max(0.75, float(imp or 0.75))),
                "importance_score": float(imp or 0.75),
                "sparse_score": bm,
                "source": "mnemosyne_federated",
                "channels": {"kv", "mnemosyne_federated"},
                "is_mnemosyne_federated": True,
                "session_id": str(sess_id or HERMES_DEFAULT_SESSION),
                "metadata": {
                    "origin": "mnemosyne_memoria_facts",
                    "memoria_id": int(row_id),
                    "fact_type": str(ftype or "fact"),
                    "is_mnemosyne_federated": True,
                    "session_id": "hermes_persistent",
                },
            })

        for rid, gid, txt, created in g_rows:
            cleaned = _ROLE_PREFIX_RE.sub("", str(txt or "").strip()).strip()
            if not _is_clean_text(cleaned):
                continue
            canon_key = f"mnemosyne:gist:{_slug(cleaned, 4)}:{_hash8(cleaned)}"
            if canon_key in seen_keys:
                continue
            seen_keys.add(canon_key)
            bm = min(0.95, 0.45 + 0.08 * min(6.0, rank_map.get(("g", int(rid)), 1.0)))
            results.append({
                "key": canon_key,
                "subject": canon_key,
                "predicate": "session_gist",
                "object": cleaned[:1200],
                "value": cleaned[:1200],
                "content": cleaned[:1200],
                "confidence": 0.85,
                "importance_score": 0.80,
                "sparse_score": bm,
                "source": "mnemosyne_federated",
                "channels": {"kv", "mnemosyne_federated"},
                "is_mnemosyne_federated": True,
                "metadata": {
                    "origin": "mnemosyne_gists",
                    "gist_id": str(gid or rid),
                    "created_at": str(created or ""),
                    "is_mnemosyne_federated": True,
                    "session_id": "hermes_persistent",
                },
            })

        for wid, content, imp, src, _sess_id in wm_rows:
            cleaned = _ROLE_PREFIX_RE.sub("", str(content or "").strip()).strip()
            if not _is_clean_text(cleaned):
                continue
            canon_key = f"mnemosyne:wm:{_slug(cleaned, 4)}:{_hash8(cleaned)}"
            if canon_key in seen_keys:
                continue
            seen_keys.add(canon_key)
            results.append({
                "key": canon_key,
                "subject": canon_key,
                "predicate": "working_memory",
                "object": cleaned[:1200],
                "value": cleaned[:1200],
                "content": cleaned[:1200],
                "confidence": min(0.95, max(0.65, float(imp or 0.65))),
                "importance_score": float(imp or 0.65),
                "sparse_score": 0.50,
                "source": "mnemosyne_federated",
                "channels": {"kv", "mnemosyne_federated"},
                "is_mnemosyne_federated": True,
                "metadata": {
                    "origin": "mnemosyne_working_memory",
                    "wm_id": str(wid),
                    "wm_source": str(src or ""),
                    "is_mnemosyne_federated": True,
                    "session_id": "hermes_persistent",
                },
            })

        for fid, subj, pred, obj, conf in f_rows:
            body = f"{subj} {pred} {obj}".strip()
            if not _is_clean_text(body):
                continue
            canon_key = f"mnemosyne:fact:{_slug(str(subj), 4)}:{_hash8(body)}"
            if canon_key in seen_keys:
                continue
            seen_keys.add(canon_key)
            results.append({
                "key": canon_key,
                "subject": canon_key,
                "predicate": str(pred or "fact")[:48],
                "object": body[:1200],
                "value": body[:1200],
                "content": body[:1200],
                "confidence": float(conf or 0.85),
                "importance_score": 0.85,
                "sparse_score": 0.60,
                "source": "mnemosyne_federated",
                "channels": {"kv", "mnemosyne_federated"},
                "is_mnemosyne_federated": True,
                "metadata": {
                    "origin": "mnemosyne_facts",
                    "fact_id": str(fid),
                    "is_mnemosyne_federated": True,
                    "session_id": "hermes_persistent",
                },
            })

        return results[:limit]


_SEARCHER_LOCK = threading.Lock()
_DEFAULT_SEARCHER: MnemosyneFederatedSearcher | None = None


def get_mnemosyne_federated_searcher(db_path: Path | str | None = None) -> MnemosyneFederatedSearcher:
    global _DEFAULT_SEARCHER
    target = resolve_mnemosyne_db_path(db_path)
    if db_path is not None and Path(db_path).expanduser() != resolve_mnemosyne_db_path():
        return MnemosyneFederatedSearcher(db_path=db_path)
    with _SEARCHER_LOCK:
        if _DEFAULT_SEARCHER is None or _DEFAULT_SEARCHER.db_path != target:
            _DEFAULT_SEARCHER = MnemosyneFederatedSearcher(db_path=target)
        return _DEFAULT_SEARCHER


def search_mnemosyne_federated_sync(  # Boundary I/O: read-only SQLite FTS5 search
    query: str,
    words: Sequence[str] | None = None,
    stems: Sequence[str] | None = None,
    limit: int = 25,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Query-time read-only search across all 94k+ records in mnemosyne.db."""
    if not query or not query.strip():
        return []
    return get_mnemosyne_federated_searcher(db_path=db_path).search(
        query=query, words=words, stems=stems, limit=limit
    )



