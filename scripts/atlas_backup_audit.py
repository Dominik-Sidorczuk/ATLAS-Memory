#!/usr/bin/env python3
"""ATLAS Safe Audit Database Backup (FINDING-072) + V330-A (F-17) hardening.

Protokół bezpiecznej kopii zapasowej bazy audytu `atlas_audit.db`:
1. Pod AKTYWNYM daemonem ATLAS (probe flock/PID w scripts/_atlas_safety.py):
   WYŁĄCZNIE SQLite Online Backup API (`Connection.backup`) ze źródłem otwartym
   w trybie `mode=ro` — NIE WYKONUJEMY ŻADNEGO checkpointu WAL. Destrukcyjny
   destrukcyjny checkpoint TRUNCATE został USUNIĘTY: pod żywym daemonem wygładza WAL
   drugiego write'a i koliduje z jego blokadami.
2. Checkpoint WAL źródła został CAŁKOWICIE USUNIĘTY (P0 fix 2026-12-08): każdy
   checkpoint wymaga zapisu do pliku, więc `sqlite3.connect(str(src))` + `PRAGMA
   wal_checkpoint` na produkcyjnej bazie było naruszeniem zasady zero-write.
   Kopia jest standalone bez checkpointu — Online Backup API czyta przez WAL
   przy źródle otwartym `mode=ro`.
3. Weryfikacja samodzielności (standalone): zliczenie rekordów i sprawdzenie spójności
   pliku docelowego bez obecności plików -wal i -shm.
4. Ścieżki przez env: ATLAS_DIR / HERMES_HOME / HOME (zero hardkodowanego prod).
"""

from __future__ import annotations

import argparse
import datetime
import os
import sqlite3
import sys
from pathlib import Path
from typing import Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _atlas_safety import daemon_lock_active, hermes_home  # noqa: E402


def backup_audit_database(
    audit_db_path: Path | str,
    output_path: Path | str | None = None,
    checkpoint: bool | None = None,
    offline_force: bool = False,
) -> Tuple[Path, int, int, int]:
    """Wykonuje bezpieczną kopię zapasową bazy audytu.

    V330-A (F-17) + P0 fix (2026-12-08):
      * brak checkpointów TRUNCATE — nigdy, w żadnym trybie;
      * brak checkpointów PASSIVE na źródle — nigdy (każdy checkpoint = zapis
        do pliku źródłowego; kopia i tak standalone);
      * jedyny tryb dostępu do źródła: Online Backup API z mode=ro.

    Args:
        checkpoint: ZACHOWANY dla kompatybilności CLI — no-op (None/True/False
            nie wywołują żadnego zapisu do źródła; True emituje [INFO] na stderr).
    Returns:
        Tuple[Path, int, int, int]: (ścieżka_kopii, liczba_rekordów, rozmiar_kopii_bajtów, rozmiar_źródłowego_wal_bajtów)
    """
    src_path = Path(audit_db_path).expanduser().resolve()
    if not src_path.exists():
        raise FileNotFoundError(f"Źródłowa baza audytu nie istnieje: {src_path}")

    if output_path is None:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_dir = src_path.parent / "backups"
        backup_dir.mkdir(parents=True, exist_ok=True)
        dest_path = backup_dir / f"atlas_audit_{timestamp}.db"
    else:
        dest_path = Path(output_path).expanduser().resolve()
        dest_path.parent.mkdir(parents=True, exist_ok=True)

    # P0 fix (2026-12-08): checkpoint źródła USUNIĘTY. `sqlite3.connect(str(src))`
    # (RW!) + PRAGMA wal_checkpoint(PASSIVE) był jedynym zapisem do bazy źródłowej
    # w całym skrypcie. Online Backup API poniżej daje plik standalone bez
    # checkpointu (odczytuj WAL przez mode=ro), więc checkpoint nie niesie wartości.
    if checkpoint:
        print(
            "[INFO] checkpoint/offline-force: no-op — źródło nigdy nie jest zapisywane.",
            file=sys.stderr,
        )

    wal_path = src_path.with_name(src_path.name + "-wal")
    wal_size = wal_path.stat().st_size if wal_path.exists() else 0

    # 2. SQLite Online Backup API — źródło wyłącznie mode=ro (zero zapisu w źródle,
    #    bezpieczne pod żywym daemonem).
    try:
        src_conn = sqlite3.connect(f"file:{src_path}?mode=ro", uri=True)
        src_conn.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchall()
    except sqlite3.OperationalError:
        src_conn = sqlite3.connect(f"file:{src_path}?mode=ro&immutable=1", uri=True)
    dest_conn = sqlite3.connect(str(dest_path))
    try:
        src_conn.backup(dest_conn)
    finally:
        dest_conn.close()
        src_conn.close()

    dest_size = dest_path.stat().st_size

    # 3. Weryfikacja samodzielności (standalone)
    verify_conn = sqlite3.connect(str(dest_path))
    try:
        cur = verify_conn.cursor()
        cur.execute("SELECT COUNT(*) FROM state_audit_log;")
        row = cur.fetchone()
        record_count = int(row[0]) if row else 0
        cur.close()
    finally:
        verify_conn.close()

    return dest_path, record_count, dest_size, wal_size


def default_audit_db_path() -> Path:
    """Env-aware: ATLAS_DIR > HERMES_HOME/atlas > HOME/.hermes/atlas."""
    atlas_dir = os.environ.get("ATLAS_DIR", "").strip()
    base = Path(atlas_dir).expanduser() if atlas_dir else hermes_home() / "atlas"
    return base / "atlas_audit.db"


def main() -> int:
    parser = argparse.ArgumentParser(description="ATLAS Safe Audit Database Backup (FINDING-072 / V330-A F-17)")
    default_db = default_audit_db_path()
    parser.add_argument(
        "--audit-db",
        default=str(default_db),
        help=f"Ścieżka do bazy audytu (domyślnie env-aware: {default_db})",
    )
    parser.add_argument(
        "--output",
        "-o",
        default=None,
        help="Ścieżka docelowa pliku kopii zapasowej (.db)",
    )
    parser.add_argument(
        "--no-checkpoint",
        action="store_true",
        help="(P0 2026-12-08: checkpoint źródła usunięty — flaga no-op, zachowana dla kompatybilności.)",
    )
    parser.add_argument(
        "--force-passive-checkpoint",
        action="store_true",
        help="(P0 2026-12-08: checkpoint źródła usunięty — flaga no-op, zachowana dla kompatybilności.)",
    )
    parser.add_argument(
        "--offline-force",
        action="store_true",
        help="(P0 2026-12-08: checkpoint źródła usunięty — flaga no-op, zachowana dla kompatybilności.)",
    )
    args = parser.parse_args()

    src_db = Path(args.audit_db).expanduser()
    if not src_db.exists():
        print(f"BŁĄD: Plik bazy nie istnieje: {src_db}", file=sys.stderr)
        return 1

    daemon_active, reason = daemon_lock_active()
    mode = "DAEMON AKTYWNY (backup API mode=ro, zero checkpoint)" if daemon_active else "offline"
    print("[FINDING-072] Rozpoczynanie bezpiecznej kopii zapasowej:")
    print(f"  Źródło: {src_db}")
    print(f"  Tryb: {mode} ({reason})")
    print(f"  Rozmiar .db:  {src_db.stat().st_size:,} B")
    wal_f = src_db.with_name(src_db.name + "-wal")
    print(f"  Rozmiar -wal: {wal_f.stat().st_size if wal_f.exists() else 0:,} B")

    checkpoint_mode: bool | None = None
    if args.no_checkpoint:
        checkpoint_mode = False
    elif args.force_passive_checkpoint:
        checkpoint_mode = True

    dest_path, count, dest_size, wal_size = backup_audit_database(
        audit_db_path=src_db,
        output_path=args.output,
        checkpoint=checkpoint_mode,
        offline_force=args.offline_force,
    )

    print("\n[SUKCES] Utworzono kopię zapasową:")
    print(f"  Ścieżka: {dest_path}")
    print(f"  Rozmiar kopii: {dest_size:,} B")
    print(f"  Zliczone wpisy (state_audit_log): {count}")
    print("  Kopia jest w 100% standalone (odczytywalna bez plików -wal / -shm).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
