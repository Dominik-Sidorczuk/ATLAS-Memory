"""Ring 2 (substrate) graph_storecore: LadybugDB engine bootstrap, driver factory, close-ordering (F-78) and the direct-write guard."""
from __future__ import annotations

import inspect
import os
import re
from typing import Any, Literal

from atlas_memory.spec.errors import InvariantViolation
from atlas_memory.spec.paths import get_config
from atlas_memory.spec.protocols import emit_log_event as log_event

_SYNTHETIC_NODE_NAME_RE = re.compile(r"^(?:v2[45]\d:|(?:state|dim|var)_\d+$)")

GRAPH_ENGINE_BACKEND: Literal["ladybug"] = "ladybug"
HAS_GRAPH_DB: bool = False

_graph_mod: Any = None

# Native Engine: LadybugDB (ladybug / real_ladybug)
try:
    import ladybug as _ladybug  # type: ignore

    _graph_mod = _ladybug
    GRAPH_ENGINE_BACKEND = "ladybug"
    HAS_GRAPH_DB = True
except ImportError:
    _ladybug = None

try:
    import real_ladybug as _real_ladybug  # type: ignore

    if not HAS_GRAPH_DB:
        _graph_mod = _real_ladybug
        GRAPH_ENGINE_BACKEND = "ladybug"
        HAS_GRAPH_DB = True
except ImportError:
    _real_ladybug = None

if HAS_GRAPH_DB and _graph_mod is not None:
    Database = _graph_mod.Database
    Connection = _graph_mod.Connection
    PreparedStatement = getattr(_graph_mod, "PreparedStatement", Any)
    QueryResult = getattr(_graph_mod, "QueryResult", Any)
else:
    Database = None
    Connection = None
    PreparedStatement = None
    QueryResult = None


class GraphDatabaseDriver:
    """Fabryka i zarządca cyklu życia natywnego sterownika bazy grafowej."""

    # API:reserved (V330-C S2 / F-11 uzasadnienie): get_backend_name — fabryka backendu grafu: identyfikacja sterownika — API warstwy bibliotecznej ladybug_graph
    @staticmethod
    def get_backend_name() -> Literal["ladybug"]:
        return "ladybug"

    @staticmethod
    def is_available() -> bool:
        return HAS_GRAPH_DB

    @staticmethod
    def create_database(
        db_path: str,
        buffer_pool_size: int = 512 * 1024 * 1024,
        max_num_threads: int = 0,
    ) -> Any:
        if not HAS_GRAPH_DB or Database is None:
            raise RuntimeError(f"Brak zainstalowanego silnika grafowego ladybug dla ścieżki: {db_path}")
        eff_threads = max_num_threads
        if eff_threads <= 0:
            raw_t = os.environ.get("ATLAS_LADYBUG_MAX_THREADS", "2").strip()
            eff_threads = max(1, int(raw_t)) if raw_t.isdigit() else 2
        return Database(db_path, buffer_pool_size=buffer_pool_size, max_num_threads=eff_threads)

    @staticmethod
    def create_connection(database: Any) -> Any:
        if not HAS_GRAPH_DB or Connection is None:
            raise RuntimeError("Brak zainstalowanego silnika grafowego ladybug")
        return Connection(database)


def safe_close_graph_db(db: Any | None, conn: Any | None = None) -> dict[str, str | bool | None]:
    """Zamyka bezpiecznie połączenie i bazę danych zapobiegając wyścigom C++ (F-78).

    Kolejność krytyczna:
    1. CHECKPOINT w celu scalenia WAL
    2. conn.close() (jeśli wspierane przez silnik, np. LadybugDB)
    3. zwolnienie referencji połączenia
    4. db.close() na obiekcie bazy danych
    """
    report: dict[str, Any] = {
        "backend": GRAPH_ENGINE_BACKEND,
        "checkpointed": False,
        "conn_closed": False,
        "db_closed": False,
        "reason": None,
    }
    if conn is not None:
        try:
            conn.execute("CHECKPOINT")
            report["checkpointed"] = True
        except (OSError, RuntimeError, ValueError, TypeError, AttributeError) as exc:
            log_event("l2_semantic.ladybug", "WARNING", "LadybugDB close checkpoint failed: %s", exc)
            report["reason"] = f"checkpoint_failed: {type(exc).__name__}: {str(exc)[:120]}"

        if hasattr(conn, "close"):
            try:
                conn.close()
                report["conn_closed"] = True
            except (OSError, RuntimeError, ValueError, TypeError, AttributeError) as exc:
                log_event("l2_semantic.ladybug", "WARNING", "LadybugDB conn.close failed: %s", exc)
                if report["reason"] is None:
                    report["reason"] = f"conn_close_failed: {type(exc).__name__}: {str(exc)[:120]}"

    if db is not None and hasattr(db, "close"):
        try:
            db.close()
            report["db_closed"] = True
        except (OSError, RuntimeError, ValueError, TypeError, AttributeError) as exc:
            log_event("l2_semantic.ladybug", "WARNING", "LadybugDB db.close failed: %s", exc)
            if report["reason"] is None:
                report["reason"] = f"db_close_failed: {type(exc).__name__}: {str(exc)[:120]}"

    return report


HAS_LADYBUG = HAS_GRAPH_DB
LADYBUG_BUFFER_MB_DEFAULT = max(64, int(get_config().ladybug_buffer_mb))
LADYBUG_BUFFER_POOL_BYTES = LADYBUG_BUFFER_MB_DEFAULT * 1024 * 1024


def _as_float(value: Any, default: float) -> float:
    """Defensywna koercja atrybutu z LadybugDB do float (NULL/typ niezgodny -> default)."""
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default

class LadybugWriteError(RuntimeError):
    """Raised when a write to LadybugDB (add_passage, add_contains, add_synonym) fails (FIX-2)."""

_GRAPH_WRITE_ALLOWED_FILES: tuple[str, ...] = (
    "write_path.py",
    "write_tx.py",
    "sleep_pipeline.py",
)

# Internal modules that legitimately sit between the public API and the guard;
# reporting them as the caller hides the real (external) offender.
_GRAPH_INTERNAL_FRAMES: tuple[str, ...] = (
    "graph_store_core.py",
    "graph_store_store.py",
    "graph_store_schema.py",
    "graph_store.py",
)


def _enforce_direct_graph_write_trap() -> None:
    """Fail-fast guard blocking direct graph mutations bypassing EpistemicWritePath."""
    if os.environ.get("ATLAS_STRICT_WRITE_TRAP", "1") != "1":
        return
    cur_frame = inspect.currentframe()
    f = cur_frame.f_back if cur_frame else None
    caller_name = ""
    caller_file = ""
    allowed = False
    while f is not None:
        fn = f.f_code.co_filename
        if "ladybug_graph.py" not in fn:
            if not caller_file and not fn.endswith(_GRAPH_INTERNAL_FRAMES):
                caller_file = fn
                caller_name = f.f_code.co_name
            if any(af in fn for af in _GRAPH_WRITE_ALLOWED_FILES):
                allowed = True
                break
        f = f.f_back
    if not allowed:
        raise InvariantViolation(
            module="l2_semantic.ladybug_graph",
            name="direct_write_trap",
            observed=0,
            expected=1,
            hint=f"Direct write bypassed EpistemicWritePath: caller={caller_name} in {caller_file}",
        )


def drain_cursor(result: Any) -> list[list[Any]]:
    """Drains a LadybugDB QueryResult/cursor completely into a list of row lists."""
    rows: list[list[Any]] = []
    if result is None:
        return rows
    if hasattr(result, "has_next"):
        while result.has_next():
            rows.append(list(result.get_next()))
    elif hasattr(result, "fetchall"):
        rows = [list(r) for r in result.fetchall()]
    return rows


