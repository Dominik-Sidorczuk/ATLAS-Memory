"""Shared pytest fixtures for isolated UDS AtlasDaemon tests."""

from __future__ import annotations

import json
import os

os.environ.setdefault("POLARS_MAX_THREADS", "1")
os.environ.setdefault("RAYON_NUM_THREADS", "1")

import re
import signal
import socket
import sqlite3
import struct
import subprocess
import sys
import time
import uuid
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
_EDA_SP = _REPO_ROOT / ".pixi" / "envs" / "eda" / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
if _EDA_SP.is_dir() and str(_EDA_SP) not in sys.path:
    sys.path.append(str(_EDA_SP))


def make_short_uds_socket_path(prefix: str = "atlas-iso") -> Path:
    """Returns a short AF_UNIX socket path under /tmp (< 104B limit even with long TMPDIR)."""
    clean_prefix = re.sub(r"[^a-zA-Z0-9_-]", "", str(prefix or "atlas-iso"))[:16] or "atlas-iso"
    return Path(f"/tmp/{clean_prefix}-{uuid.uuid4().hex[:8]}.sock")


def atlas_test_models_dir() -> Path:
    """Real ONNX models dir (zero binaries in repo): ATLAS_TEST_MODELS_DIR env
    override, fallback ~/.hermes/atlas/models via Path.home()."""
    env_dir = str(os.environ.get("ATLAS_TEST_MODELS_DIR", "")).strip()
    if env_dir:
        return Path(env_dir)
    return Path.home() / ".hermes" / "atlas" / "models"


@pytest.fixture(scope="session", autouse=True)
def _v342_initialize_runtime_bindings() -> None:
    """Hydrates spec resources, compiles/loads C++23 kernels, and binds Ring 0 DI slots once per test session."""
    from atlas_memory.runtime.boot import initialize_process_bindings

    initialize_process_bindings()


@dataclass
class IsolatedDaemonHandle:
    """Handle to an isolated AtlasDaemon running in tmp_path."""

    sock_path: Path
    pid_path: Path
    iso_home: Path
    iso_atlas: Path
    atlas_db: Path
    mnem_db: Path
    metrics_path: Path
    daemon_log: Path
    # V330-A/F-02 (Maker B): spawn bookkeeping so the handle can restart itself
    # against the SAME tmp paths (trans-restart persistence semantics).
    env: dict[str, str] = field(default_factory=dict)
    runner: str = ""
    proc: "subprocess.Popen | None" = None

    def rpc(self, method: str, params: dict[str, Any] | None = None, timeout: float = 25.0) -> dict[str, Any]:
        payload = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}}).encode("utf-8")
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(timeout)
            s.connect(str(self.sock_path))
            s.sendall(struct.pack(">I", len(payload)) + payload)
            hdr = b""
            while len(hdr) < 4:
                chunk = s.recv(4 - len(hdr))
                if not chunk:
                    break
                hdr += chunk
            if len(hdr) < 4:
                raise ConnectionError("Incomplete UDS header")
            n = struct.unpack(">I", hdr)[0]
            buf = b""
            while len(buf) < n:
                chunk = s.recv(n - len(buf))
                if not chunk:
                    break
                buf += chunk
            return json.loads(buf.decode("utf-8"))

    # ------------------------------------------------------------------
    # V330-A / F-02 (Maker B): lifecycle control on the ISO daemon only.
    # SIGTERM/SIGKILL hit THIS handle's own process group; the production
    # daemon (PID from ~/.hermes/atlas.pid) is never touched.
    # ------------------------------------------------------------------
    def pid(self) -> int:
        if self.pid_path.exists():
            try:
                return int(self.pid_path.read_text().strip())
            except (ValueError, OSError):
                pass
        if self.proc is not None:
            return int(self.proc.pid)
        raise RuntimeError(f"Isolated daemon has no PID: {self.pid_path}")

    def _spawn(self) -> "subprocess.Popen":
        assert self.runner, "IsolatedDaemonHandle.runner is empty (fixture did not set it)"
        log_f = open(self.daemon_log, "ab")
        try:
            self.proc = subprocess.Popen(
                [sys.executable, "-c", self.runner],
                cwd=str(_REPO_ROOT),
                env=self.env,
                stdin=subprocess.DEVNULL,
                stdout=log_f,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                close_fds=True,
            )
        finally:
            log_f.close()
        return self.proc

    def wait_ready(self, timeout: float = 25.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.sock_path.exists():
                try:
                    res = self.rpc("ping", {}, timeout=10.0)
                    if (res.get("result") or {}).get("status") == "ok":
                        return
                except (OSError, ValueError, KeyError, json.JSONDecodeError, ConnectionError):
                    pass
            time.sleep(0.2)
        raise TimeoutError(f"Isolated AtlasDaemon not ready at {self.sock_path}")

    def _terminate(self, grace: float = 6.0) -> None:
        proc = self.proc
        if proc is None or proc.poll() is not None:
            return
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except (OSError, ProcessLookupError):
            pass
        try:
            proc.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except (OSError, ProcessLookupError):
                pass
            try:
                proc.wait(timeout=grace)
            except (subprocess.TimeoutExpired, OSError):
                pass

    def restart(self, timeout: float = 30.0) -> int:
        """SIGTERM/SIGKILL THIS iso daemon and respawn it with the SAME tmp paths.

        atlas.db / mnemosyne.db on the iso substrate survive the restart; the
        production daemon is never involved. Returns the new iso PID.
        """
        old_pid = self.pid()
        self._terminate()
        try:
            self.sock_path.unlink(missing_ok=True)
        except OSError:
            pass
        self._spawn()
        self.wait_ready(timeout=timeout)
        new_pid = self.pid()
        if new_pid == old_pid:
            raise AssertionError(
                f"Isolated daemon restart did not produce a new PID: {old_pid}"
            )
        return new_pid


# V330-A/F-02 (Maker B): registry of every spawned ISO daemon in this pytest
# process — the session finalizer reaps them all (zero orphans).
_V330_ISO_HANDLES: list["IsolatedDaemonHandle"] = []


@pytest.fixture(scope="session")
def isolated_uds_daemon(tmp_path_factory: pytest.TempPathFactory, request: pytest.FixtureRequest) -> Iterator[IsolatedDaemonHandle]:
    """Spawns a real isolated AtlasDaemon in tmp_path with its own atlas.db, mnemosyne.db, and socket."""
    tmp_path = tmp_path_factory.mktemp("isolated_daemon")
    iso_home = tmp_path / "home"
    iso_hermes = iso_home / ".hermes"
    iso_atlas = iso_hermes / "atlas"
    iso_mnem_dir = iso_hermes / "mnemosyne" / "data"
    for d in (iso_home, iso_hermes, iso_atlas, iso_mnem_dir):
        d.mkdir(parents=True, exist_ok=True)

    real_models = atlas_test_models_dir()
    if real_models.exists():
        (iso_atlas / "models").symlink_to(real_models)

    mnem_db = iso_mnem_dir / "mnemosyne.db"
    with sqlite3.connect(str(mnem_db)) as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS memoria_facts ("
            "id INTEGER PRIMARY KEY, key TEXT, value TEXT, context_snippet TEXT, "
            "fact_type TEXT, session_id TEXT, importance REAL DEFAULT 1.0, timestamp REAL DEFAULT 1700000000.0)"
        )
        conn.execute("CREATE TABLE IF NOT EXISTS gists (id INTEGER PRIMARY KEY, text TEXT)")
        conn.execute(
            "INSERT INTO memoria_facts (id, key, value, context_snippet, fact_type, session_id, importance, timestamp) "
            "VALUES "
            "(1, 'plant:alfa', 'Roślina Alfa rośnie w zbiorniku Beta w trybie low-tech i nie wymaga CO2.', 'Roślina Alfa zbiornik Beta low-tech.', 'technical', 'iso_seed', 0.95, 1700000000.0),"
            "(2, 'net:brama', 'Brama sieciowa Alfa ma adres 192.0.2.10 oraz trasę do podsieci LAN.', 'Brama Alfa adres 192.0.2.10.', 'technical', 'iso_seed', 0.95, 1700000000.0),"
            "(3, 'system:notatki:mcp', 'mcp__omniroute__notes_write_note pada gdy magazyn notatek Alfa nie jest zamontowany.', 'mcp__omniroute__notes_write_note magazyn notatek Alfa.', 'technical', 'iso_seed', 0.95, 1700000000.0)"
        )
        conn.commit()

    sock_path = make_short_uds_socket_path("atlas-iso")
    pid_path = tmp_path / "atlas.pid"
    atlas_db = iso_atlas / "atlas.db"
    metrics_path = iso_atlas / "metrics.jsonl"
    daemon_log = iso_atlas / "daemon.log"

    env = os.environ.copy()
    # V327 (Wektor A / C, zjednoczone): daemon subprocess musi ładować atlas_memory
    # ze src/ TEGO worktree, nie z edytowalnej instalacji głównego repo —
    # bez tego testy RED mierzą sufit innej gałęzi niż ta, którą poprawiamy.
    _pp = [str(_REPO_ROOT / "src"), str(_REPO_ROOT)]
    if env.get("PYTHONPATH"):
        _pp.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(_pp)
    # V330-A/F-02 (pomiar Orkiestratora): środowisko hosta (sesja Hermes desktop)
    # exportuje ATLAS_DIR/ATLAS_DB_PATH/ATLAS_AUDIT_DIR/ATLAS_LOCK_PATH — przez
    # env.copy() przenikały do ISO-daemona i przekierowywały substrat POZA
    # handle.atlas_db (objaw: v290_2 "unable to open database file", iso probe
    # pisał do /tmp/f17_smoke2). Iso substrat MUSI być deterministyczny: ścieżki
    # wynikają wyłącznie z HOME/HERMES_HOME/ATLAS_SOCKET_PATH niniejszego fixture.
    for _leaky in ("ATLAS_DIR", "ATLAS_DB_PATH", "ATLAS_AUDIT_DIR", "ATLAS_AUDIT_PATH",
                   "ATLAS_METRICS_DIR", "ATLAS_LOCK_PATH"):
        env.pop(_leaky, None)
    env.update({
        "HOME": str(iso_home),
        "HERMES_HOME": str(iso_hermes),
        "ATLAS_SOCKET_PATH": str(sock_path),
        "ATLAS_PID_PATH": str(pid_path),
        "ATLAS_REQUIRE_DISK": "1",
        "ATLAS_HIPPORAG": "1",
        "MNEMOSYNE_DB_PATH": str(mnem_db),
        "ATLAS_METRICS_PATH": str(metrics_path),
    })

    runner = (
        "import asyncio\n"
        "from atlas_memory.runtime.daemon import AtlasDaemon\n"
        "async def _run():\n"
        f"    d = AtlasDaemon.create_default(socket_path={str(sock_path)!r}, pid_path={str(pid_path)!r})\n"
        "    await d.start()\n"
        "    await asyncio.Event().wait()\n"
        "asyncio.run(_run())\n"
    )

    handle = IsolatedDaemonHandle(
        sock_path=sock_path,
        pid_path=pid_path,
        iso_home=iso_home,
        iso_atlas=iso_atlas,
        atlas_db=atlas_db,
        mnem_db=mnem_db,
        metrics_path=metrics_path,
        daemon_log=daemon_log,
        env=env,
        runner=runner,
    )
    # V330-A/F-02 (Maker B): the prod-socket barrier must be armed before any
    # daemon is spawned, and every handle lands in the reaper registry.
    request.getfixturevalue("_v330_prod_isolation_barrier")
    _V330_ISO_HANDLES.append(handle)
    try:
        handle._spawn()
        handle.wait_ready(timeout=25.0)
        deadline_boot = time.monotonic() + 10.0
        while time.monotonic() < deadline_boot:
            try:
                bv = ((handle.rpc("get_stats", {}, timeout=5.0) or {}).get("result") or {}).get("boot_validation") or {}
                if bv.get("status") != "RECONCILING":
                    break
            except (OSError, ValueError, KeyError, ConnectionError):
                pass
            time.sleep(0.05)
        yield handle
    finally:
        handle._terminate()
        try:
            sock_path.unlink(missing_ok=True)
        except OSError:
            pass


# ======================================================================
# V330-A / F-02 (Maker B): HARD PROD-SOCKET BARRIER + ISO-DAEMON REAPER
# ----------------------------------------------------------------------
# Aktywna WYLACZNIE w procesie pytestu (env PYTEST_VERSION). Blokuje kazde
# polaczenie AF_UNIX / subprocess celujacy w produkcyjny demon (HOME/
# .hermes/atlas.sock, atlas.pid, atlas.pid.lock, launcher start|restart bez
# iso-scierzek). Iso sockety pod tmp_path Przechodza bez zmian.
# ======================================================================
_V330_PROD_DIR = Path.home() / ".hermes"
_V330_PROD_ATLAS_DIR = _V330_PROD_DIR / "atlas"
_V330_PROD_SOCK = _V330_PROD_ATLAS_DIR / "atlas.sock"
_V330_PROD_LEGACY_SOCK = _V330_PROD_DIR / "atlas.sock"
_V330_PROD_PID = _V330_PROD_ATLAS_DIR / "atlas.pid"
_V330_PROD_LEGACY_PID = _V330_PROD_DIR / "atlas.pid"
_V330_PROD_LOCK = _V330_PROD_ATLAS_DIR / "atlas.lock"
_V330_PROD_LEGACY_LOCK = _V330_PROD_DIR / "atlas.pid.lock"
_V330_PROD_LOG = _V330_PROD_ATLAS_DIR / "daemon.log"
_V330_PROD_ANCHORS = (
    str(_V330_PROD_SOCK),
    str(_V330_PROD_LEGACY_SOCK),
    str(_V330_PROD_PID),
    str(_V330_PROD_LEGACY_PID),
    str(_V330_PROD_LOCK),
    str(_V330_PROD_LEGACY_LOCK),
)
_V330_BARRIER_MSG = (
    "V330-A prod-socket barrier: testy musza uzyc isolated_uds_daemon "
    "(izolacja produka: zakaz RPC/restartu produkcyjnego demona)"
)

# originals captured at import time so the patch is idempotent and undoable
_V330_ORIG_CONNECT = socket.socket.connect
_V330_ORIG_POPEN_INIT = subprocess.Popen.__init__
_V330_ORIG_RUN = subprocess.run
_V330_ORIG_KILL = os.kill

_V330_SOCKET_ENV_VARS = ("ATLAS_SOCKET_PATH", "ATLAS_SOCK", "ATLAS_PID_PATH", "ATLAS_LOCK_PATH")

# Barrier attempt log: proves whether THIS pytest session tried to reach prod.
_V330_BARRIER_HITS: list[str] = []


def _v330_text(value: Any) -> str:
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).decode("utf-8", errors="replace")
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    return str(value)


def _v330_is_prod_uds(path: Any) -> bool:
    p = _v330_text(path)
    if not p:
        return False
    return (
        p == str(_V330_PROD_SOCK)
        or p == str(_V330_PROD_LEGACY_SOCK)
        or p.endswith("/.hermes/atlas/atlas.sock")
        or p.endswith("/.hermes/atlas.sock")
    )


def _v330_prod_pid() -> int | None:
    """Live production daemon PID (read-only probe via the ORIGINAL os.kill)."""
    pid: int | None = None
    for cand in (_V330_PROD_PID, _V330_PROD_LEGACY_PID):
        try:
            pid = int(cand.read_text().strip())
            break
        except (OSError, ValueError):
            continue
    if pid is None:
        return None
    try:
        # NEVER os.kill here: that symbol is monkeypatched by the barrier itself
        # and would recurse (V330-A/F-02 self-inflicted RecursionError).
        _V330_ORIG_KILL(pid, 0)
    except OSError:
        return None
    return pid


def _v330_stray_iso_pids() -> list[int]:
    """Stray ISO daemons spawned by OTHER inline fixtures in THIS repo's test runs.

    A daemon counts as a stray only when its cmdline says create_default(socket_path=),
    the socket path is a pytest/tmp scratch path, and its CWD is this repo root.
    The production daemon (prod pid or prod socket path) never matches.
    """
    me = os.getpid()
    prod = _v330_prod_pid()
    root = os.path.realpath(str(_REPO_ROOT))
    out: list[int] = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid in (me, prod):
            continue
        try:
            cmd = (entry / "cmdline").read_bytes().decode(errors="ignore").split("\0")
            cwd = os.path.realpath(os.readlink(entry / "cwd"))
        except OSError:
            continue
        joined = " ".join(cmd)
        if "create_default" not in joined or "socket_path=" not in joined:
            continue
        if str(_V330_PROD_SOCK) in joined:
            continue
        m = re.search(r"socket_path=([^,)\s]+)", joined)
        sp = m.group(1).strip("\'\"") if m else ""
        if not (sp.startswith("/tmp/") or "/pytest-" in sp):
            continue
        if cwd == root:
            out.append(pid)
    return out


def _v330_prod_boot_pids() -> set[str]:
    """PID tokens of every `[BOOT] [1/12]` phase-1 line in the PROD daemon.log.

    A new element in this set == a genuine production boot happened.
    """
    out: set[str] = set()
    try:
        txt = _V330_PROD_LOG.read_text(errors="replace")
    except OSError:
        return out
    for line in txt.splitlines():
        if "[BOOT] [1/12]" in line:
            m = re.search(r"pid=(\d+)", line)
            if m:
                out.add(m.group(1))
    return out


def _v330_reap_wait(pids: list[int], grace: float = 4.0) -> list[int]:
    """Wait for SIGTERM'd PIDs to die, escalate to SIGKILL, return survivors."""

    def _alive(targets: list[int]) -> list[int]:
        out: list[int] = []
        for pid in targets:
            try:
                _V330_ORIG_KILL(pid, 0)
            except OSError:
                continue
            out.append(pid)
        return out

    pending = _alive(pids)
    deadline = time.monotonic() + grace
    while pending and time.monotonic() < deadline:
        time.sleep(0.2)
        pending = _alive(pending)
    for pid in pending:
        try:
            _V330_ORIG_KILL(-os.getpgid(pid), signal.SIGKILL)
        except (OSError, ProcessLookupError):
            try:
                _V330_ORIG_KILL(pid, signal.SIGKILL)
            except (OSError, ProcessLookupError):
                pass
    time.sleep(0.3)
    return _alive(pending)


def _v330_violation(target: str) -> RuntimeError:
    return RuntimeError(f"{_V330_BARRIER_MSG} — zablokowany dostep do {target}")


def _v330_guarded_connect(self: Any, address: Any, *args: Any, **kwargs: Any) -> Any:
    try:
        family = self.family
    except OSError:
        family = None
    if family == socket.AF_UNIX and isinstance(address, (str, bytes, os.PathLike)):
        if _v330_is_prod_uds(address):
            _V330_BARRIER_HITS.append(f"connect:{_v330_text(address)}")
            raise _v330_violation(f"produkcyjnego socketa {_v330_text(address)}")
    return _V330_ORIG_CONNECT(self, address, *args, **kwargs)


def _v330_scan_spawn(args: tuple, kwargs: dict) -> None:
    argv = args[0] if args else kwargs.get("args")
    parts: list[str] = []
    if isinstance(argv, (list, tuple)):
        parts = [_v330_text(a) for a in argv]
    elif argv is not None:
        parts = [_v330_text(argv)]
    joined = " ".join(parts)

    for anchor in _V330_PROD_ANCHORS:
        if anchor in joined:
            raise _v330_violation(f"produkcyjnej sciezki {anchor} w argv")

    probe_env = kwargs.get("env")
    if probe_env is None:
        probe_env = os.environ
    for var in _V330_SOCKET_ENV_VARS:
        try:
            val = _v330_text(probe_env.get(var, ""))
        except AttributeError:
            val = ""
        if val and (val in _V330_PROD_ANCHORS or _v330_is_prod_uds(val)):
            raise _v330_violation(f"produkcyjnego socketa/pidu ({var}={val})")

    if "atlas_daemon_launcher.py" in joined and any(
        a in ("start", "restart") for a in parts
    ) and kwargs.get("env") is None:
        raise _v330_violation(
            "produkcyjnego demona przez atlas_daemon_launcher.py bez ISO ATLAS_SOCKET_PATH"
        )


def _v330_guarded_popen_init(self: Any, *args: Any, **kwargs: Any) -> Any:
    try:
        _v330_scan_spawn(args, kwargs)
    except RuntimeError:
        _V330_BARRIER_HITS.append("subprocess:Popen")
        raise
    return _V330_ORIG_POPEN_INIT(self, *args, **kwargs)


def _v330_guarded_run(*args: Any, **kwargs: Any) -> Any:
    try:
        _v330_scan_spawn(args, kwargs)
    except RuntimeError:
        _V330_BARRIER_HITS.append("subprocess:run")
        raise
    return _V330_ORIG_RUN(*args, **kwargs)


def _v330_guarded_kill(pid: int, sig: int, *args: Any, **kwargs: Any) -> Any:
    prod = _v330_prod_pid()
    if (
        prod is not None
        and abs(int(pid)) == prod
        and int(sig) in (signal.SIGTERM, signal.SIGKILL, signal.SIGHUP, signal.SIGINT)
    ):
        _V330_BARRIER_HITS.append(f"kill:{prod}")
        raise _v330_violation(f"produkcyjnego demona PID {prod} (sygnal {sig})")
    return _V330_ORIG_KILL(pid, sig, *args, **kwargs)


@pytest.fixture(scope="session")
def v330_prod_sock_path() -> str:
    """Kanoniczna sciezka produkcyjnego socketa — ONLY for barrier proofs (b1).

    Kotwica produka mieszka w konftescie/barierze, nie w plikach test_*.py
    (tego wymaga statyczna analiza w teście b2).
    """
    return str(_V330_PROD_SOCK)


@pytest.fixture(scope="session", autouse=True)
def _v330_prod_isolation_barrier() -> Iterator[None]:
    """Arm the prod barrier, reap every ISO daemon, audit production afterwards."""
    if not os.environ.get("PYTEST_VERSION"):
        # poza pytestem nie blokujemy niczego — demon/launcher działają normalnie
        yield
        return

    prod_pid_before = _v330_prod_pid()
    prod_boot_pids_before = _v330_prod_boot_pids()

    import atlas_memory.runtime.ipc_client as _ipc_cli

    _orig_send_uds_sync = _ipc_cli.send_uds_request_sync

    def _v330_guarded_send_uds_sync(
        socket_path: Path | str = _ipc_cli.DEFAULT_SOCKET_PATH,
        method: str = "ping",
        params: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> Any | None:
        if _v330_is_prod_uds(socket_path):
            _V330_BARRIER_HITS.append(f"send_uds_request_sync:{_v330_text(socket_path)}")
            raise _v330_violation(f"produkcyjnego socketa {_v330_text(socket_path)}")
        return _orig_send_uds_sync(socket_path, method=method, params=params, timeout=timeout)

    mp = pytest.MonkeyPatch()
    mp.setattr(_ipc_cli, "send_uds_request_sync", _v330_guarded_send_uds_sync, raising=False)
    mp.setattr(socket.socket, "connect", _v330_guarded_connect, raising=False)
    mp.setattr(subprocess.Popen, "__init__", _v330_guarded_popen_init, raising=False)
    mp.setattr(subprocess, "run", _v330_guarded_run, raising=False)
    mp.setattr(os, "kill", _v330_guarded_kill, raising=False)
    try:
        yield
    finally:
        # --- autokill: deterministyczne zebranie WSZYSTKICH iso daemonów ---
        for handle in list(_V330_ISO_HANDLES):
            handle._terminate(grace=5.0)
        leftovers = [
            int(h.proc.pid)
            for h in _V330_ISO_HANDLES
            if h.proc is not None and h.proc.poll() is None
        ]
        _V330_ISO_HANDLES.clear()

        # --- sweep: inline-fixture daemons z tego repo (v308/v309/v321...) ---
        strays = _v330_stray_iso_pids()
        for spid in strays:
            try:
                _V330_ORIG_KILL(-os.getpgid(spid), signal.SIGTERM)
            except (OSError, ProcessLookupError):
                try:
                    _V330_ORIG_KILL(spid, signal.SIGTERM)
                except (OSError, ProcessLookupError):
                    pass
        leftovers.extend(_v330_reap_wait(strays, grace=4.0))
        mp.undo()

        problems: list[str] = []
        if leftovers:
            problems.append(f"osierocone iso daemony: {leftovers}")
        prod_pid_after = _v330_prod_pid()
        if prod_pid_before is not None and prod_pid_after is None:
            problems.append(
                f"produkcyjny demon PID {prod_pid_before} NIE ZYJE po sesji testów"
            )

        prod_boot_pids_after = _v330_prod_boot_pids()
        new_boots = prod_boot_pids_after - prod_boot_pids_before
        if new_boots:
            # Atrybucja: nasza sesja NIGDY nie mogla zrestartowac proda, jesli
            # bariera nie zlapala zadnej proby (kazda probe blokujemy z licznikiem).
            if _V330_BARRIER_HITS:
                problems.append(
                    f"nowe boot[y] produkcyjnego demona {sorted(new_boots)} przy "
                    f"{len(_V330_BARRIER_HITS)} probach dotarcia do proda z tej sesji"
                )
            else:
                warnings.warn(
                    "V330-A prod-socket barrier: produkcyjny demon zostal zrestartowany "
                    f"({sorted(new_boots)}) POZA ta sesja pytestu (bariera nie odnotowala "
                    "zadnej proby) — winien zewnętrzny proces/Maker.",
                    stacklevel=1,
                )
        if problems:
            raise AssertionError(
                "V330-A prod-socket barrier: naruszenie izolacji produkcji — "
                + "; ".join(problems)
            )

# ---------------------------------------------------------------------------
# V330-A (Maker A, F-01) — JAWNA SEKCJA, NIE SCALAĆ z barierami prod-izolacji (F-02).
# Single choke-point trap jest DOMYŚLNIE WŁĄCZONY w src (bez env = enforced).
# Testy jednostkowe badające prymitywy KV bezpośrednio (kv.set_sync/delete_sync poza
# EpistemicWritePath) dostają tu jawny, udokumentowany legacy opt-out.
# Kontrakt F-01 (test_a1/test_a2 w tests/test_v330a_choke_and_isolation.py) sam usuwa
# tę zmienną przez monkeypatch.delenv, więc default-on jest tam mierzony fizycznie.
# Fixtures z wyższym scope'em (np. isolated_uds_daemon) są instancjonowane PRZED tym
# autouse-fixture, więc ISO-DAEMONY startują z trapem aktywnym (parity z produkcją).
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _v330a_write_trap_legacy_optout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ATLAS_STRICT_WRITE_TRAP", "0")


# ---------------------------------------------------------------------------
# SOTA2028 2/4 (R5) — izolacja swallow-ledgera dla CAŁEGO pakietu testów.
# `TelemetryEngine.default_swallow_ledger_path()` domyślnie rozwiązuje ścieżkę
# przez get_config().hermes_home — bez tej bariery każdy test spisujący swallow
# (np. czujnik 'sensor exploded' z test_telemetry_agi_invariants) DOPISUJE wpis
# do żywego ~/.hermes/atlas/swallow_ledger.jsonl (dowód 2026-12-09: 23→25 wpisów).
# Nadpisalne per-test przez monkeypatch.setenv (patrz test_g4/g5 wave2).
# ---------------------------------------------------------------------------
@pytest.fixture(autouse=True)
def _isolate_swallow_ledger(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(
        "ATLAS_SWALLOW_LEDGER", str(tmp_path_factory.getbasetemp() / "swallow_ledger.jsonl")
    )


def read_arrow_telemetry_rows(path_or_dir: Path | str) -> list[dict[str, Any]]:
    """Reads V354/V356 Arrow/Parquet telemetry rows with unified `state`/`fields` dict projection."""
    p = Path(path_or_dir)
    tel_dir = (p.parent / "telemetry") if p.suffix == ".jsonl" else p
    if not tel_dir.exists() and (p / "telemetry").exists():
        tel_dir = p / "telemetry"
    if not tel_dir.exists():
        return []
    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from atlas_ds.loader import load_joined_telemetry_dicts  # type: ignore[import-not-found]
    raw_rows = load_joined_telemetry_dicts(tel_dir)
    if not raw_rows:
        return []
    records: list[dict[str, Any]] = []
    for clean in raw_rows:
        state_sub = {
            sk: clean[sk]
            for sk in (
                "free_energy_F", "free_energy_nats", "jepa_divergence", "jepa_energy",
                "jepa_energy_cosine_dist", "jepa_cosine_dist", "effective_rank",
                "ttt_step", "ttt_step_energy", "ttt_lifetime_energy",
                "cpof_count", "cpof_severity", "cpof_severity_prob",
                "u_alea_nats", "u_epist_nats", "u_contra_nats",
                "query_novelty_dist", "query_novelty_cosine_dist",
                "f_hier_nats", "vicreg_loss", "hopfield_energy",
                "stiefel_ortho_err", "stiefel_evr_gain",
                "coh_l0_l1", "coh_l1_l2",
                "hierarchy_coherence_l0_l1", "hierarchy_coherence_l1_l2",
                "tau0_delta", "tau1_delta", "tau2_delta",
                "tau0_chord", "tau1_chord", "tau2_chord",
                "tau0_barycentric_chord_norm", "tau1_barycentric_chord_norm", "tau2_barycentric_chord_norm",
                "epistemic_regime", "lifecycle_phase",
            )
            if sk in clean
        }
        if "ttt_step" in clean and "ttt_step_count" not in state_sub:
            state_sub["ttt_step_count"] = clean["ttt_step"]
        if "cpof_count" in clean and "cpof_cycle_count" not in state_sub:
            state_sub["cpof_cycle_count"] = clean["cpof_count"]
        clean["state"] = state_sub
        flds = {
            fk: fv
            for fk, fv in clean.items()
            if fk not in state_sub
            and fk not in ("spans_ms", "spans", "pid", "seq_id", "epoch_s", "ts", "event", "outcome", "regime_id", "event_kind")
        }
        if "session_id" in clean:
            flds["session_id"] = clean["session_id"]
        if "notears_edges" in clean:
            flds.setdefault("notears_edges_discovered", int(clean["notears_edges"]))
        if "notears_h" in clean:
            flds.setdefault("notears_acyclicity_h", float(clean["notears_h"]))
        if "ch_kv" in clean:
            flds.setdefault("channel_distribution", {
                "kv": int(clean.get("ch_kv") or 0),
                "vec": int(clean.get("ch_vec") or 0),
                "graph": int(clean.get("ch_graph") or 0),
                "hot": int(clean.get("ch_hot") or 0),
            })
        if "shannon_entropy_bits" in clean:
            flds.setdefault("diag_shannon_entropy_bits", float(clean["shannon_entropy_bits"]))
        tb = float(clean.get("token_budget") or 0.0)
        if tb > 0.0 and "tokens_used" in clean:
            flds.setdefault("knapsack_efficiency", float(clean["tokens_used"]) / tb)
        clean["fields"] = flds
        records.append(clean)
    return records


def write_arrow_telemetry_fixture(tel_dir: Path | str, rows: list[dict[str, Any]]) -> Path:
    """Writes synthetic telemetry dicts into an Arrow IPC WAL lakehouse directory."""
    from atlas_memory.telemetry.arrow_ring import UnifiedArrowRing
    out_dir = Path(tel_dir)
    if out_dir.suffix == ".jsonl":
        out_dir = out_dir.parent / "telemetry"
    out_dir.mkdir(parents=True, exist_ok=True)
    ring = UnifiedArrowRing()
    for idx, row in enumerate(rows, start=1):
        ring.record_event(
            pid=int(row.get("pid", 9001)),
            seq_id=int(row.get("seq_id", idx)),
            cid=str(row.get("cid", f"c{idx:06d}")),
            epoch_s=float(row.get("epoch_s", 1700000000.0 + idx)),
            lifecycle_phase=str(row.get("lifecycle_phase", "RUNTIME")),
            event=str(row.get("event", "cognitive_pulse")),
            outcome=str(row.get("outcome", "ok")),
            session_id=str(row.get("session_id", "test")),
            latency_ms=row.get("latency_ms"),
            spans_ms=row.get("spans_ms"),
            state=row.get("state") or {},
            fields=row.get("fields") or {},
        )
    ring.flush_wal(out_dir)
    return out_dir
