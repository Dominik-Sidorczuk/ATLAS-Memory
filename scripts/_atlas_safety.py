#!/usr/bin/env python3
"""V330-A (F-17): Wspolny helper bezpieczenstwa skryptow maintenance ATLAS.

Jedyne zrodlo prawdy dla:
  * env-aware rozdzielania sciezek (ATLAS_DIR / ATLAS_PID_PATH / ATLAS_LOCK_PATH /
    HERMES_HOME / HOME) — zero hardkodowanych sciezek prod,
  * ODCZYTOWEGO probe'a aktywnosci daemona (PID file + flock) — bez RPC, bez
    laczenia z socketem, bez restartu/zabijania czegokolwiek,
  * ujednoliconej odmowy: komunikat po polsku na stderr (slowo "daemon") + exit 2,
    gdy daemon zyje, a nie podano --offline-force.

Doktryna zero-false-claims: probe jest NIEZALEZNY — wykrywa daemona przez PID file
i flock, nigdy nie ufa deklaracjom skryptu wywolujacego.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

EXIT_OK = 0
EXIT_DAEMON_ACTIVE = 2  # odmowa mutacji pod żywym daemonem
EXIT_PATH_MISSING = 3  # wymagane zasoby (bazy/katalogi) nie istnieja


def hermes_home() -> Path:
    """Katalog bazy ~/.hermes — respektuje HERMES_HOME i HOME (sciema config.py)."""
    env = os.environ.get("HERMES_HOME", "").strip()
    if env:
        return Path(env).expanduser()
    return Path.home() / ".hermes"


def resolve_pid_path() -> Path:
    """Sciezka PID daemona: ATLAS_PID_PATH > HERMES_HOME/atlas/atlas.pid > HOME/.hermes/atlas/atlas.pid."""
    env = os.environ.get("ATLAS_PID_PATH", "").strip()
    if env:
        return Path(env).expanduser()
    return resolve_atlas_dir() / "atlas.pid"


def resolve_lock_path() -> Path:
    """Sciezka flock daemona: ATLAS_LOCK_PATH > <pid_path.with_suffix('.lock')>."""
    env = os.environ.get("ATLAS_LOCK_PATH", "").strip()
    if env:
        return Path(env).expanduser()
    return resolve_pid_path().with_suffix(".lock")


def resolve_atlas_dir() -> Path:
    """Katalog danych ATLAS: ATLAS_DIR > HERMES_HOME/atlas > HOME/.hermes/atlas."""
    env = os.environ.get("ATLAS_DIR", "").strip()
    if env:
        return Path(env).expanduser()
    return hermes_home() / "atlas"


def resolve_store_paths(atlas_dir: Path | str | None = None) -> dict[str, Path]:
    """Sciezki trzech sklepow + audit loga, zawsze przez env-resolver (bez prod hardcode)."""
    base = resolve_atlas_dir() if atlas_dir is None else Path(str(atlas_dir)).expanduser()
    return {
        "atlas_dir": base,
        "db": base / "atlas.db",
        "audit_db": base / "atlas_audit.db",
        "qdrant": base / "qdrant",
        "kuzu": base / "kuzu",
        "purge_audit": base / "purge_audit_v156.jsonl",
    }


def _read_pid(pid_file: Path) -> int | None:
    try:
        raw = pid_file.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    token = raw.splitlines()[0].strip() if raw else ""
    return int(token) if token.isdigit() else None


def _pid_alive(pid: int) -> bool:
    """os.kill(pid, 0) — zero sygnalu, tylko egzystencja procesu."""
    if pid <= 0 or pid == os.getpid():
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # proces zyje, ale nalezny do innego usera
    except OSError:
        return False
    return True


def daemon_lock_active(
    pid_path: Path | str | None = None,
    lock_path: Path | str | None = None,
) -> tuple[bool, str]:
    """Czy daemon ATLAS zyje? (active, powod) — NIEZALEZNY probe PID + flock.

    1. PID file (ATLAS_PID_PATH / HERMES_HOME/atlas/atlas.pid): pid czytelny i zywy.
    2. flock (ATLAS_LOCK_PATH): jezeli NIE da sie grac LOCK_EX|LOCK_NB, daemon
       trzyma blokadę. Udane przejecie jest natychmiast zwalniane (probe readonly
       dla reszty świata — nie zajmuje locka daemona).
    """
    p_path = resolve_pid_path() if pid_path is None else Path(str(pid_path)).expanduser()
    l_path = resolve_lock_path() if lock_path is None else Path(str(lock_path)).expanduser()

    pid = _read_pid(p_path)
    if pid is not None and _pid_alive(pid):
        return True, f"zywy PID {pid} z pliku {p_path}"

    if l_path.exists():
        try:
            import fcntl

            fd = os.open(str(l_path), os.O_RDWR)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)
        except BlockingIOError:
            return True, f"aktywny flock (blokada trzymana) na {l_path}"
        except OSError:
            pass  # nie da sie sprawdzic — nie klamemy, ze daemon zyje

    return False, "daemon ATLAS nieaktywny (brak zywego PID i wolny flock)"


def refuse_if_daemon_active(
    script_name: str,
    offline_force: bool = False,
    operation: str = "mutacji",
) -> tuple[bool, str]:
    """Kontrakt F-17: pod żywym daemonem — odmowa (stderr po PL, słowo 'daemon', exit 2).

    --offline-force to JEDYNE obejście: wtenczas tylko ostrzeżenie, bez cichej
    zgody — operacja jest ryzykowna i użytkownik bierze ją na siebie.
    """
    active, reason = daemon_lock_active()
    if not active:
        return False, reason
    if offline_force:
        print(
            f"[OSTRZEZENIE] {script_name}: aktywny daemon ATLAS ({reason}) — "
            f"obejscie --offline-force na wlasna odpowiedzialnosc.",
            file=sys.stderr,
            flush=True,
        )
        return True, reason
    print(
        f"ODMOWA [{script_name}]: wykryto aktywny daemon ATLAS ({reason}). "
        f"{operation.capitalize()} pod żywym daemonem są zabronione (ryzyko utraty "
        f"danych / walki o pliki). Zatrzymaj daemona lub użyj --offline-force "
        f"swiadomie ignorujac ten zakaz.",
        file=sys.stderr,
        flush=True,
    )
    sys.exit(EXIT_DAEMON_ACTIVE)
