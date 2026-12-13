"""V321: NOGIL-CONCURRENCY-AND-SLEEP-CRASH-PROOF — chaos, concurrency i wymuszone dowody.

Zero mocków: izolowany AtlasDaemon na realnym substracie (UDS, LadybugDB, WAL, zstd, Parquet).
Ścieżki socketów Krótkie (AF_UNIX 108B limit): baza w /tmp, nie w pytest tmp_path.
"""
from __future__ import annotations

import json
import os
import signal
import socket
import sqlite3
import struct
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq
import pytest
import zstandard
from conftest import atlas_test_models_dir

# CANONICAL_SLOW (konsolidacja 2026-12-03): ciężki kontrakt e2e — poza domyślnym `pixi run test`.
pytestmark = pytest.mark.slow

REPO_ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"


def _rpc(sock_path: Path, method: str, params: dict | None = None, timeout: float = 120.0) -> dict:
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(timeout)
    s.connect(str(sock_path))
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}}).encode()
    s.sendall(struct.pack(">I", len(body)) + body)
    hdr = b""
    while len(hdr) < 4:
        chunk = s.recv(4 - len(hdr))
        if not chunk:
            raise ConnectionError("daemon closed mid-rpc")
        hdr += chunk
    length = struct.unpack(">I", hdr)[0]
    buf = b""
    while len(buf) < length:
        buf += s.recv(length - len(buf))
    s.close()
    return json.loads(buf.decode())


def _wait_ready(sock_path: Path, deadline_s: float = 90.0) -> None:
    deadline = time.monotonic() + deadline_s
    while time.monotonic() < deadline:
        if sock_path.exists():
            try:
                r = _rpc(sock_path, "ping", {}, timeout=2.0)
                if (r.get("result") or {}).get("status") == "ok":
                    return
            except (OSError, ValueError, KeyError, ConnectionError):
                pass
        time.sleep(0.05)
    raise TimeoutError(f"daemon not ready: {sock_path}")


def _gate_18(sock_path: Path, deadline_s: float = 120.0) -> dict:
    deadline = time.monotonic() + deadline_s
    last = {}
    while time.monotonic() < deadline:
        try:
            st = (_rpc(sock_path, "get_stats", {}, timeout=3.0).get("result") or {}).get("boot_validation", {})
            last = st
            if (
                st.get("status") == "READY"
                and (st.get("failed_modules") or []) == []
                and int(st.get("mandatory_total") or 0) > 0
                and int(st.get("mandatory_ready") or 0) == int(st.get("mandatory_total") or 0)
            ):
                return st
        except (OSError, ValueError, KeyError, ConnectionError):
            pass
        time.sleep(0.1)
    raise AssertionError(f"boot_validation not READY: {json.dumps(last)[:300]}")


def _fresh() -> Path:
    return Path(tempfile.mkdtemp(prefix="v321c", dir="/tmp"))


_RUNNER = (
    "import asyncio\n"
    "from atlas_memory.runtime.daemon import AtlasDaemon\n"
    "async def _run():\n"
    "    d = AtlasDaemon.create_default(socket_path={sock!r}, pid_path={pid!r})\n"
    "    await d.start()\n"
    "    await asyncio.Event().wait()\n"
    "asyncio.run(_run())\n"
)


def _seed_mnemosyne(mnem_db: Path) -> None:
    """Realny 5-tabelowy mnemosyne.db (moduł 08 federation) — bez mocków, prawdziwy sqlite."""
    with sqlite3.connect(str(mnem_db)) as c:
        c.execute("CREATE TABLE memoria_facts (id INTEGER PRIMARY KEY, key TEXT, value TEXT, context_snippet TEXT, fact_type TEXT, session_id TEXT, importance REAL DEFAULT 1.0, timestamp REAL DEFAULT 1700000000.0)")
        c.execute("CREATE TABLE gists (id TEXT PRIMARY KEY, text TEXT, timestamp REAL DEFAULT 1700000000.0, time_scope TEXT DEFAULT 'session', created_at TEXT DEFAULT '2026-11-18')")
        c.execute("CREATE TABLE working_memory (id INTEGER PRIMARY KEY, content TEXT, session_id TEXT, importance REAL DEFAULT 0.85, timestamp REAL DEFAULT 1700000000.0, superseded_by TEXT DEFAULT NULL, created_at TEXT DEFAULT '2026-11-18', source TEXT DEFAULT 'user', trust_tier TEXT DEFAULT 'verified', event_date TEXT DEFAULT '2026-11-18')")
        c.execute("CREATE TABLE facts (fact_id TEXT PRIMARY KEY, session_id TEXT, subject TEXT, predicate TEXT, object TEXT, confidence REAL DEFAULT 0.92, created_at TEXT DEFAULT '2026-11-18')")
        c.execute("CREATE TABLE consolidated_facts (id INTEGER PRIMARY KEY, subject TEXT, predicate TEXT, object TEXT, confidence REAL DEFAULT 0.94, updated_at REAL DEFAULT 1700000000.0, superseded_by TEXT DEFAULT NULL)")
        c.execute("INSERT INTO memoria_facts (id, key, value, context_snippet, fact_type, session_id) VALUES (1, 'v321:seed', 'seed', 'seed', 'technical', 'v321')")
        c.execute("INSERT INTO gists (id, text) VALUES ('v321:seed', 'seed')")
        c.execute("INSERT INTO working_memory (id, content, session_id) VALUES (1, 'seed', 'v321')")
        c.execute("INSERT INTO facts (fact_id, session_id, subject, predicate, object) VALUES ('v321:seed', 'v321', 'v321', 'seed', 'seed')")
        c.execute("INSERT INTO consolidated_facts (id, subject, predicate, object) VALUES (1, 'v321', 'seed', 'seed')")


def _spawn(base: Path) -> subprocess.Popen:
    for sub in ("home", "hermes", "atlas"):
        (base / sub).mkdir(parents=True, exist_ok=True)
    # moduł 05: realny ONNX encoder; moduł 08: realny mnemosyne.db (symlink/seed — realne pliki)
    real_models = atlas_test_models_dir()
    for mp in (base / "atlas" / "models", base / "home" / ".hermes" / "atlas" / "models"):
        if real_models.exists() and not mp.exists():
            mp.parent.mkdir(parents=True, exist_ok=True)
            mp.symlink_to(real_models)
    mnem_db = base / "hermes" / "mnemosyne" / "data" / "mnemosyne.db"
    mnem_db.parent.mkdir(parents=True, exist_ok=True)
    if not mnem_db.exists():
        _seed_mnemosyne(mnem_db)
    env = dict(os.environ)
    for _leaky in (
        "ATLAS_DB_PATH", "ATLAS_AUDIT_PATH", "ATLAS_LOCK_PATH", "ATLAS_VECTOR_PATH",
    ):
        env.pop(_leaky, None)
    env.update({
        "HOME": str(base / "home"),
        "HERMES_HOME": str(base / "hermes"),
        "ATLAS_DIR": str(base / "atlas"),
        "ATLAS_DATA_DIR": str(base / "atlas"),
        "ATLAS_SOCKET_PATH": str(base / "s.sock"),
        "ATLAS_PID_PATH": str(base / "s.pid"),
        "ATLAS_HIPPORAG": "1",
        "ATLAS_METRICS_PATH": str(base / "atlas" / "metrics.jsonl"),
        "ATLAS_METRICS_DIR": str(base / "atlas"),
        "ATLAS_AUDIT_DIR": str(base / "atlas" / "audit"),
        "MNEMOSYNE_DB_PATH": str(mnem_db),
        "PYTEST_CURRENT_TEST": "",
        "PYTEST_VERSION": "",
    })
    runner = _RUNNER.format(sock=str(base / "s.sock"), pid=str(base / "s.pid"))
    return subprocess.Popen(
        [PY, "-c", runner],
        cwd=str(REPO_ROOT),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=open(base / "daemon_out.log", "wb"),
        stderr=subprocess.STDOUT,
        start_new_session=True,
        close_fds=True,
    )


def _hard_kill(pid: int) -> None:
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _readable_zst(path: Path) -> bool:
    data = path.read_bytes()
    if not data.startswith(ZSTD_MAGIC):
        return False
    try:
        zstandard.ZstdDecompressor().stream_reader(path.open("rb")).read(256)
        return True
    except zstandard.ZstdError:
        return False


def _sleep_completions(metrics_path: Path) -> int:
    if not metrics_path.exists():
        return 0
    n = 0
    for ln in metrics_path.read_text(errors="ignore").splitlines():
        if '"event":"sleep"' in ln.replace(" ", ""):
            try:
                if json.loads(ln).get("event") == "sleep":
                    n += 1
            except ValueError:
                pass
    return n


def test_v321_1_sigkill_mid_sleep_recovery_gate(v321_daemon) -> None:
    """SIGKILL w trakcie trigger_sleep_consolidation -> respawn na tym samym katalogu -> pełny gate.

    Cykl snu mierzy ~100 ms (nrem 9 / rem1 53 / rem2 19 / wal 3) — opóźnienia killi
    pokrywają fazy; osobny watcher dopada SIGKILL w oknie serializacji checkpointu
    (plik `.tmp.*` na dysku). Runda jest uznana za 'mid-sleep' gdy sen STARTNĄŁ
    (RPC przyjęty, śpiący daemon), a completions w metrykach NIE przyrosło
    względem baseline albo kill trafił w okno `.tmp`.
    """
    base, proc, sock = v321_daemon
    metrics_path = base / "atlas" / "metrics.jsonl"
    ckpt_dirs = [base / "atlas"]
    try:
        _wait_ready(sock)
        _gate_18(sock)
        for i in range(12):
            r = _rpc(sock, "remember", {
                "key": f"fact:v321:{i}",
                "value": f"punkt kotwiczny {i}: potwierdzony pomiar ISO z protokołem {uuid.uuid4().hex[:16]}",
                "confidence": 0.9, "session_id": "v321-chaos",
            }, timeout=30)
            assert (r.get("result") or {}).get("status") in ("ok", "created", "stored"), str(r)[:200]
        kv_before = int((_rpc(sock, "get_stats").get("result") or {}).get("kv_active") or 0)
        assert kv_before >= 12, f"kv_active={kv_before} — remembers niepotwierdzone"
        # KALIBRACJA: izolerowany sen ≠ produkcyjny (~5-10 ms zamiast ~100 ms) —
        # mierzymy realną latencję i dopiero na niej ustawiamy okna killi (metrologia, nie stałe delay).
        lat_meas: list = []
        for _ in range(2):
            t0m = time.perf_counter()
            try:
                _rpc(sock, "trigger_sleep_consolidation", {"session_id": "v321-chaos", "force": True}, timeout=30)
                lat_meas.append(time.perf_counter() - t0m)
            except Exception:
                pass
        sleep_lat = max(0.002, min(lat_meas) if lat_meas else 0.010)
        print(f"[V321 §1] zaizolowana latencja snu = {sleep_lat*1000:.1f} ms (okna killi skalowane)")
        delays = tuple(round(sleep_lat * f, 4) for f in (0.10, 0.20, 0.35, 0.50, 0.65, 0.80))
        mid_rounds = 0
        tmp_witness = 0
        for delay in delays:
            baseline = _sleep_completions(metrics_path)
            killed_in_tmp_window = False
            stop_watch = threading.Event()

            def _tmp_watch(pids: subprocess.Popen, _stop: threading.Event = stop_watch) -> None:
                nonlocal killed_in_tmp_window
                while not _stop.is_set():
                    for d in ckpt_dirs:
                        try:
                            names = os.listdir(d)
                        except OSError:
                            continue
                        if any(".tmp" in n for n in names):
                            _hard_kill(pids.pid)
                            killed_in_tmp_window = True
                            return
                    time.sleep(0.0002)

            watcher = threading.Thread(target=_tmp_watch, args=(proc,), daemon=True)
            watcher.start()
            err_holder: list = []

            def _fire(_holder: list = err_holder) -> None:
                try:
                    r = _rpc(sock, "trigger_sleep_consolidation", {"session_id": "v321-chaos", "force": True}, timeout=10)
                    if isinstance(r.get("result"), dict) and r["result"].get("status") in ("no_engine_auditor", "busy_sleep_in_progress"):
                        _holder.append(RuntimeError(str(r["result"])[:120]))
                except Exception as exc:  # noqa: BLE001 — SIGKILL ucina RPC
                    _holder.append(exc)
            th = threading.Thread(target=_fire, daemon=True)
            th.start()
            time.sleep(delay)
            if proc.poll() is None:
                _hard_kill(proc.pid)
            th.join(10)
            stop_watch.set()
            watcher.join(2)
            proc.wait(timeout=15)
            # V321-OMEGA §1 MUTACJA (ostatnia runda): osierocony ucięty *.tmp obok poprawnego .zst
            # przed rebootem — boot MUSI pozostać GREEN 18/18, a osierocony tmp być sprzątnięty.
            orphan_path: Path | None = None
            if delay == delays[-1]:
                real = base / "atlas" / "l0_ttt_state.zst"
                if real.exists():
                    orphan_path = base / "atlas" / "l0_ttt_state.zst.tmp.999999"
                    orphan_path.write_bytes(real.read_bytes()[: max(4, real.stat().st_size // 3)])
            # respawn na TYM SAMYM katalogu (to jest sedno — odtworzenie z checkpointów)
            proc = _spawn(base)
            v321_daemon[1] = proc
            _wait_ready(sock)
            if orphan_path is not None:
                assert not orphan_path.exists(), f"boot nie posprzątał osieroconego {orphan_path.name}"
            after = _sleep_completions(metrics_path)
            # mid-sleep = sen NIE skompletowany (brak nowego rekordu 'sleep') przy UCIĘTYM już
            # nawiązanym RPC (daemon umarł w trakcie zwijania odpowiedzi) albo kill w oknie .tmp.
            # ConnectionRefusedError = kill PRZED obsłużeniem żądania → nie liczymy jako mid.
            _rpc_cut = any(
                isinstance(e, (ConnectionResetError, BrokenPipeError, TimeoutError)) or "mid-rpc" in str(e)
                for e in err_holder
            )
            mid = killed_in_tmp_window or (after == baseline and _rpc_cut)
            if mid:
                mid_rounds += 1
            if killed_in_tmp_window:
                tmp_witness += 1
            gate = _gate_18(sock)
            assert (
                gate.get("status") == "READY"
                and (gate.get("failed_modules") or []) == []
                and int(gate.get("mandatory_total") or 0) > 0
                and int(gate.get("mandatory_ready") or 0) == int(gate.get("mandatory_total") or 0)
            ), f"gate po SIGKILL runda d={delay}: {gate}"
            st = _rpc(sock, "get_stats", {}, timeout=30).get("result") or {}
            assert int(st.get("graph_drift") or 0) == 0, f"graph_drift po SIGKILL: {st.get('graph_drift')}"
            kv_active = int(st.get("kv_active") or 0)
            points = int((st.get("vector_store") or {}).get("points_count") or 0)
            assert kv_active == points, f"kv_active={kv_active} != points_count={points}"
            audit = _rpc(sock, "verify_audit_log", {"deep": True}, timeout=60).get("result") or {}
            assert audit.get("valid") is True, f"audit deep invalid po SIGKILL: {str(audit)[:200]}"
            for d in ckpt_dirs:
                for name in ("l0_ttt_state.zst", "l1_jepa_hopfield.zst", "stiefel_projector.zst"):
                    p = d / name
                    if p.exists():
                        assert _readable_zst(p), f"{name} nieczytelny po SIGKILL"
                pqf = d / "trajectories.parquet"
                if pqf.exists():
                    pq.read_table(pqf)  # raises on truncated parquet
        assert mid_rounds >= 2, f"za mało rund udanych w środku cyklu snu: {mid_rounds}/6 (tmp_witness={tmp_witness})"
        # V321-OMEGA §1: zero wycieków substratu poza ATLAS_DIR (choke-point boot_builder)
        leak_dir = base / "home" / ".hermes" / "atlas"
        leaked = [p for p in leak_dir.rglob("*") if p.is_file() and "models" not in p.parts] if leak_dir.exists() else []
        assert not leaked, f"WYECZK substratu do HOME/.hermes/atlas: {[str(p) for p in leaked][:8]}"
    finally:
        v321_daemon[1] = proc
        for i in range(12):
            try:
                _rpc(sock, "delete", {"key": f"fact:v321:{i}", "force": True}, timeout=10)
            except (OSError, ValueError, KeyError, ConnectionError):
                pass


@pytest.fixture(scope="module")
def v321_daemon():
    """Shared isolated daemon for non-destructive chaos/knapsack/MCTS blackbox checks."""
    base = _fresh()
    proc = _spawn(base)
    sock = base / "s.sock"
    state = [base, proc, sock]
    try:
        _wait_ready(sock)
        _gate_18(sock)
        yield state
    finally:
        cur_proc = state[1]
        try:
            cur_proc.terminate()
            cur_proc.wait(timeout=10)
        except Exception:
            try:
                _hard_kill(cur_proc.pid)
            except Exception:
                pass


def test_v321_2_nogil_parallel_uds_stress(v321_daemon) -> None:
    """Równoczesny ogień remember/prefetch/what_if/session-end na jednym izolowanym daemonie.

    V321-OMEGA-CLOSEOUT: bramka wymaga 100% PASSED (zero skipped). Audyt wykładniczy:
    wyścigi pod GIL-em istnieją realnie w warstwie poza-bajtowej — SQLite WAL (kilka wątków),
    atomiki plikowe vs SIGKILL, USearch/tensor_fuser w asyncio.to_thread (prawdziwe wątki PTHREAD).
    Python-level free-threaded race'y (GIL-off) pozostają poza zakresem tego interpretera —
    surowe oznaczenie `gil_enabled=` pada do stdout jako jawny disclosure, NIE jako skip.
    """
    gil_enabled = sys._is_gil_enabled() if hasattr(sys, "_is_gil_enabled") else True
    print(
        f"[V321 §2 GIL-PROBE] python -VV = {sys.version!r} | gil_enabled={gil_enabled} | "
        "zakres PASS-a: wyścigi C-ext/SQLite/USearch/atomiki plikowe; "
        "Python-level free-threaded race: NIEAUDYTOWANE w tym interpreterze (statyczny audyt locków w raporcie)."
    )
    base, proc, sock = v321_daemon
    tasks: list[tuple[str, dict]] = []
    for i in range(32):
        key = "stress:hot" if i % 8 == 0 else f"stress:f:{i}"
        tasks.append(("remember", {
            "key": key, "confidence": 0.8,
            "value": f"artefakt obciążeniowy {i} " + "dane " * 40,
            "session_id": "v321-stress",
        }))
    for i in range(20):
        tasks.append(("prefetch", {"query": f"artefakt obciążeniowy {i} kotwica", "limit": 8, "token_budget": 900}))
    for i in range(12):
        tasks.append(("what_if", {
            "entity": f"Stress_Service_{i % 5}", "action": "restart_service",
            "direct_hazard": 0.4, "sims": 32, "depth": 2,
        }))
    for i in range(3):
        tasks.append(("session/end", {"session_id": f"v321-stress-{i}", "trigger_sleep": True}))
    for _ in range(10):
        tasks.append(("get_stats", {}))

    def _run(t: tuple[str, dict]) -> tuple[str, str, str]:
        method, params = t
        try:
            r = _rpc(sock, method, params, timeout=120)
            res = r.get("result")
            if res is None and r.get("error"):
                return method, "error", json.dumps(r["error"])[:160]
            status = (res or {}).get("status") if isinstance(res, dict) else None
            return method, "ok" if status != "error" else "error", json.dumps(res)[:160] if status == "error" else ""
        except Exception as exc:  # noqa: BLE001
            return method, "exception", repr(exc)[:160]

    with ThreadPoolExecutor(max_workers=12) as ex:
        outcomes = list(ex.map(_run, tasks, timeout=300))
    bad = [(m, s, d) for (m, s, d) in outcomes if s != "ok"]
    assert not bad, f"pobudki: {len(bad)} z {len(outcomes)}; sample: {bad[:5]}"
    assert proc.poll() is None, "daemon segfault/zakończony w trakcie stresu"
    time.sleep(0.5)
    log_text = (base / "atlas" / "daemon.log").read_text(errors="ignore") if (base / "atlas" / "daemon.log").exists() else ""
    err_lines = [ln for ln in log_text.splitlines() if " level=error " in ln or "[ERROR]" in ln]
    assert not err_lines, f"[ERROR] w daemon.log: {err_lines[:3]}"
    st = _rpc(sock, "get_stats", {}, timeout=60).get("result") or {}
    kv_active = int(st.get("kv_active") or 0)
    points = int((st.get("vector_store") or {}).get("points_count") or 0)
    assert int(st.get("graph_drift") or 0) == 0, f"graph_drift po stresie: {st.get('graph_drift')}"
    assert kv_active == points, f"kv_active={kv_active} != points_count={points}"


def test_v321_3_knapsack_forced_cut_blackbox(v321_daemon) -> None:
    """Budżet 600 tokenów przy >2500 tokenach faktów: cięcie MUSI zrzeźbić knapsack i ocalić najwyżej punktowany.

    V321-OMEGA: kanał telemetry = metrics.jsonl, rekordy w shape envelope'a —
    token_budget/tokens_used/tokens_pruned/knapsack_efficiency leżą NESTED w polu `fields`.
    """
    base, _proc, sock = v321_daemon
    topics = ["magnetyzm", "fotonika", "krystalografia", "termodynamika", "akustyka",
              "reologia", "izotopy", "katality", "polimery", "półprzewodniki",
              "kriogenika", "spektroskopia"]
    pad_base = "golden kotwica archiwizacja rozliczeniowa protokół analiza pipeline magistrali zegarowej "
    for i in range(12):
        key = "fact:golden:kotwica" if i == 0 else f"fact:bulk:{i}"
        conf = 0.99 if i == 0 else 0.55
        if i == 0:
            value = pad_base * 12
        else:
            t = topics[i - 1]
            value = (f"protokół rozliczeniowy moduł {i} wariant {t} — archiwizacja {t} "
                     f"kotwica {t} golden {t} analiza {t} pipeline {t} magistrala {i}") * 12
        r = _rpc(sock, "remember", {
            "key": key, "value": value[:1000],
            "confidence": conf, "session_id": "v321-knap",
        }, timeout=30)
        assert (r.get("result") or {}).get("status") != "error", str(r)[:150]
    time.sleep(0.2)
    res = _rpc(sock, "prefetch", {
        "query": "golden kotwica archiwizacja rozliczeniowa protokół", "limit": 10,
        "token_budget": 600, "force": False, "session_id": "v321-knap",
    }, timeout=60).get("result") or {}
    assert res.get("status") != "error", str(res)[:200]
    # metryki knapsacka idą przez agi_logger -> metrics.jsonl (ATLAS_METRICS_PATH)
    from tests.conftest import read_arrow_telemetry_rows
    deadline = time.monotonic() + 8.0
    rec = None
    tel_dir = base / "atlas" / "telemetry"
    while time.monotonic() < deadline:
        for j in reversed(read_arrow_telemetry_rows(tel_dir)):
            if j.get("event") != "recall":
                continue
            fld = j.get("fields") or {}
            if int(fld.get("token_budget") or 0) == 600 and "tokens_used" in fld:
                rec = fld
                break
        if rec is not None:
            break
        time.sleep(0.2)
    assert rec is not None, "brak wiersza telemetrii prefetch z token_budget=600"
    assert int(rec["tokens_used"]) <= 600, f"tokens_used={rec['tokens_used']} > 600"
    assert int(rec["tokens_pruned"]) > 0, f"tokens_pruned={rec['tokens_pruned']} — knapsack martwy"
    assert float(rec["knapsack_efficiency"]) > 0.7, f"efficiency={rec['knapsack_efficiency']}"
    assert "fact:golden" in json.dumps(res), "najwyżej punktowany fakt przepadł przy cięciu"


def test_v321_4_mcts_blackbox_real_jepa_transitions(v321_daemon) -> None:
    """Black-box: what_if przy F>0.15 — realny JEPA, drop_db ODRZUCONY (OMEGA §4), foraging non-empty."""
    _base, _proc, sock = v321_daemon
    # Iniekcja zamkniętej pętli surprise (pomiar kalibracyjny: F stably 0.20-0.26 > 0.15)
    long_pat = "ANOMALIA KRYTYCZNA SYSTEMOWA WZROCZONA: " * 40
    for i in range(20):
        val = (long_pat if i % 2 == 0 else "x") + f" {i}"
        key = "hub:kontrowersyjny" if i % 2 == 0 else f"hub:alt{i}"
        _rpc(sock, "remember", {
            "key": key, "confidence": 0.15, "value": val,
            "session_id": "v321-surprise",
        }, timeout=30)
    time.sleep(0.2)
    st = _rpc(sock, "get_stats", {}, timeout=30).get("result") or {}
    fe_f = float((st.get("layer_0_dynamic_ttt") or {}).get("free_energy_F") or 0.0)
    assert fe_f > 0.15, f"F={fe_f} nie przekracza progu foragingu 0.15 (iniekcja nieskuteczna)"
    r = _rpc(sock, "what_if", {
        "entity": "Test Time Training", "action": "drop_db", "direct_hazard": 0.85,
    }, timeout=120).get("result") or {}
    plan = r.get("mcts_plan") or {}
    assert plan, f"brak mcts_plan: {str(r)[:200]}"
    assert int(plan.get("tree_simulations") or 0) == 128, f"sims={plan.get('tree_simulations')}"
    assert plan.get("optimal_policy_actions"), "MCTS nie odkrył polityki"
    # V321-OMEGA §4: ZAKAZ łagodzenia — drop_db (direct_hazard=0.85) MUSI zostać odrzucony
    assert "drop_db" not in (plan.get("optimal_policy_actions") or []), "hazard nie odsunięty"
    target = plan.get("epistemic_foraging_target")
    assert isinstance(target, str) and target, f"epistemic_foraging_target martwy: {target!r}"
    assert target.startswith("hypothesis_verification:"), f"target nie z realnej ścieżki: {target!r}"
    hazards = plan.get("action_hazard_map") or {}
    assert hazards, "brak hazard_map"
    vals = [float(v) for v in hazards.values()]
    assert max(vals) > 0.0, f"hazard_map zerowa: {vals[:5]}"
    g_pi = float(plan.get("expected_free_energy_G") or 0.0)
    # G(pi*) to zysk energetyczny (ujemny = redukcja F) — realność: nie mock (0.005) i nie zero.
    assert g_pi != 0.0 and abs(g_pi - 0.005) > 1e-9, f"G(p*pi) mockowane: {g_pi}"
