"""CYKL 4 (R1/A4/R4/R5) — kontrakty runtime: round-trip remember<->get<->delete,
zywy JTMS na supersede, petla hazardu what_if<->record_action_outcome z trwaloscia KV
oraz kotwiczenie CPoF key-first.

KONTRAKT PUBLICZNY (daemon RPC, zero mockow):
- remember(key=..., predicate=..., value=..., confidence=...) -> {"persisted": True,
  "key": <kanoniczny klucz>} ; get/delete przyjmuja TEN SAM klucz bazowy co remember
  (rozwiązanie wariantu z domyslnym predykatem), delete zwraca
  {"deleted": True, "found": True, "vector_points_deleted": >0}.
- what_if(entity=..., action=..., sims=N) -> {"plan_id": non-empty,
  "predicted_hazard": float} ; record_action_outcome(plan_id, observed_outcome,
  success, action) -> {"plan_id": ten sam, "predicted_hazard", "updated_hazard" >
  predicted_hazard} ; kolejny what_if podnosi "predicted_hazard" ; przy plan_id=""
  ack wiaze sie z ostatnim commitmentem ; nadpisanie hazardu trafia do KV pod
  "sense:hazard:<action>" i przezywa odtworzenie plannera.
- what_if dla nieistniejacej encji -> paths_count == 0, cpof_count == 0 oraz jawny
  status "entity_not_found"/"anchor_warning" (zero falszywych trafien z luznego
  dopasowania tokenow).
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import signal
import socket
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterator

import pytest
from conftest import atlas_test_models_dir, make_short_uds_socket_path

pytestmark = pytest.mark.requires_encoder

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _uds_rpc(sock_path: Path, method: str, params: dict[str, Any], timeout: float = 25.0) -> dict[str, Any]:
    req = {"jsonrpc": "2.0", "id": int(time.monotonic() * 1e6) % 1_000_000, "method": method, "params": params}
    body = json.dumps(req, ensure_ascii=False).encode("utf-8")
    frame = struct.pack(">I", len(body)) + body
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout)
        sock.connect(str(sock_path))
        sock.sendall(frame)
        hdr = b""
        while len(hdr) < 4:
            ch = sock.recv(4 - len(hdr))
            if not ch:
                raise ConnectionError("Incomplete UDS response header")
            hdr += ch
        length = struct.unpack(">I", hdr)[0]
        buf = b""
        while len(buf) < length:
            ch = sock.recv(length - len(buf))
            if not ch:
                raise ConnectionError("Incomplete UDS response body")
            buf += ch
    return json.loads(buf.decode("utf-8"))


def _blob(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, default=str)


def _num(payload: Any, field: str) -> float | None:
    """Wyciaga liczbe spod `field` niezaleznie od poziomu zagniezdzenia odpowiedzi."""
    m = re.search(rf'"{re.escape(field)}"\s*:\s*(-?[0-9][0-9eE.+-]*)', _blob(payload))
    if m is None:
        return None
    try:
        return float(m.group(1))
    except ValueError:
        return None


class _C4Daemon:
    """Jeden izolowany AtlasDaemon (tmp_path, wlasny HOME/ATLAS/socket) dzielony przez caly modul."""

    def __init__(self, tmp_path: Path) -> None:
        self.tmp_path = tmp_path
        self.iso_home = tmp_path / "home"
        self.iso_hermes = self.iso_home / ".hermes"
        self.iso_atlas = self.iso_hermes / "atlas"
        self.iso_atlas.mkdir(parents=True, exist_ok=True)
        real_models = atlas_test_models_dir()
        if real_models.exists() and not (self.iso_atlas / "models").exists():
            (self.iso_atlas / "models").symlink_to(real_models)
        self.sock_path = make_short_uds_socket_path("atlas-c4")
        self.pid_path = tmp_path / "atlas.pid"
        self.daemon_log = self.iso_atlas / "daemon.log"
        env = os.environ.copy()
        for leaky in ("ATLAS_DIR", "ATLAS_DB_PATH", "ATLAS_AUDIT_DIR", "ATLAS_AUDIT_PATH", "ATLAS_METRICS_DIR", "ATLAS_LOCK_PATH"):
            env.pop(leaky, None)
        env["PYTHONPATH"] = f"{_REPO_ROOT / 'src'}:{_REPO_ROOT}"
        env.update({
            "HOME": str(self.iso_home),
            "HERMES_HOME": str(self.iso_hermes),
            "ATLAS_SOCKET_PATH": str(self.sock_path),
            "ATLAS_PID_PATH": str(self.pid_path),
            "ATLAS_METRICS_PATH": str(self.iso_atlas / "metrics.jsonl"),
            "ATLAS_REQUIRE_DISK": "1",
            "ATLAS_HIPPORAG": "1",
        })
        self.env = env
        self.runner = (
            "import asyncio\n"
            "from atlas_memory.runtime.daemon import AtlasDaemon\n"
            "async def _run():\n"
            f"    d = AtlasDaemon.create_default(socket_path={str(self.sock_path)!r}, pid_path={str(self.pid_path)!r})\n"
            "    await d.start()\n"
            "    await asyncio.Event().wait()\n"
            "asyncio.run(_run())\n"
        )
        self.proc: subprocess.Popen[bytes] | None = None

    def spawn(self, timeout: float = 30.0) -> int:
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
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.sock_path.exists():
                try:
                    res = _uds_rpc(self.sock_path, "ping", {}, timeout=5.0)
                    if (res.get("result") or {}).get("status") == "ok":
                        return int(self.proc.pid)
                except (OSError, ValueError, json.JSONDecodeError, ConnectionError):
                    pass
            time.sleep(0.15)
        raise TimeoutError(f"Isolated C4 daemon not ready at {self.sock_path}")

    def stop(self, grace: float = 6.0) -> None:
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
            proc.wait(timeout=grace)
        self.sock_path.unlink(missing_ok=True)

    def rpc(self, method: str, params: dict[str, Any] | None = None, timeout: float = 25.0) -> dict[str, Any]:
        return (_uds_rpc(self.sock_path, method, params or {}, timeout=timeout).get("result") or {})


@pytest.fixture(scope="module")
def c4_daemon(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_C4Daemon]:
    daemon = _C4Daemon(tmp_path_factory.mktemp("c4_rpc"))
    daemon.spawn()
    try:
        yield daemon
    finally:
        daemon.stop()


def test_c4_t3_what_if_outcome_hazard_loop_closed(c4_daemon: _C4Daemon) -> None:
    """R4: what_if -> record_action_outcome -> what_if; hazard trwaly w KV, ack bez plan_id wiaze ostatni commitment."""
    c4_daemon.rpc("remember", {"key": "fact:c4:svc_gate", "value": "gateway_service_v3", "confidence": 0.90, "session_id": "c4_t3"})
    wi1 = c4_daemon.rpc("what_if", {"entity": "fact:c4:svc_gate", "action": "restart_gate", "depth": 2, "sims": 24})
    assert wi1.get("status") == "ok", _blob(wi1)[:600]
    plan1 = str(wi1.get("plan_id") or "")
    assert plan1, f"what_if nie zwrocil plan_id: {_blob(wi1)[:800]}"
    h1 = _num(wi1, "predicted_hazard")
    if h1 is None:
        h1 = _num(wi1, "direct_hazard")
    assert h1 is not None and h1 > 0.0, f"pierwszy what_if nie eksponuje hazardu: {_blob(wi1)[:900]}"

    ack = c4_daemon.rpc("record_action_outcome", {
        "plan_id": plan1, "observed_outcome": "crash_timeout", "success": False,
        "actual_cost": 1.0, "action": "restart_gate",
    })
    assert str(ack.get("plan_id") or "") == plan1, f"ack nie zwrocil tego samego plan_id: {_blob(ack)[:800]}"
    up = _num(ack, "updated_hazard")
    assert up is not None and up > h1, f"ack nie podnios hazardu ponad predykcje: up={up} base={h1} payload={_blob(ack)[:800]}"

    wi2 = c4_daemon.rpc("what_if", {"entity": "fact:c4:svc_gate", "action": "restart_gate", "depth": 2, "sims": 24})
    h2 = _num(wi2, "predicted_hazard")
    if h2 is None:
        h2 = _num(wi2, "direct_hazard")
    assert h2 is not None and h2 > h1, f"drugie what_if nie widzi zaktualizowanego hazardu: h2={h2} h1={h1} payload={_blob(wi2)[:900]}"

    ack2 = c4_daemon.rpc("record_action_outcome", {
        "plan_id": "", "observed_outcome": "crash_timeout_again", "success": False,
        "actual_cost": 1.0, "action": "restart_gate",
    })
    assert str(ack2.get("plan_id") or ""), f"ack bez plan_id nie zwiazal sie z ostatnim commitmentem: {_blob(ack2)[:800]}"

    kvh = c4_daemon.rpc("get", {"key": "sense:hazard:restart_gate"})
    assert kvh.get("found") is True, f"nadpisanie hazardu nie jest utrwalone w KV (RAM-only amnezja): {_blob(kvh)[:800]}"

    # Trwalosc po rehydratacji: KV -> nowy planner nie moze miec amnezji hazardu.
    from atlas_memory.math.mcts import LatentMCTSPlanner
    from atlas_memory.substrate.kv_wal import VerifiedKVStore
    kv2 = VerifiedKVStore(str(c4_daemon.tmp_path / "hydrate_probe_kv.db"))
    try:
        p1 = LatentMCTSPlanner.create_unified(kv_store=kv2)
        assert float(p1._action_hazard_overrides.get("restart_gate", 0.0)) <= 0.0, \
            "swiezy planner na pustym KV nie moze miec hazardu innej instancji"
        h_new = float(p1.update_action_credit("restart_gate", success=False, actual_cost=1.0))
        assert h_new > 0.0, "credit assignment nie wyliczyl nowego hazardu"
        flushed = int(asyncio.run(p1.apersist_hazard_overrides()))
        assert flushed == 0, "override powinien byc utrwalony synchronicznie albo oczekiwac na flush"
    except AssertionError:
        raise
    finally:
        pass
    try:
        rec_h = kv2.get_sync("sense:hazard:restart_gate")
        if rec_h is None:
            flushed = int(asyncio.run(p1.apersist_hazard_overrides()))
            assert flushed >= 1, "update_action_credit nie utrwalil hazardu do KV (amnezja RAM-only)"
            rec_h = kv2.get_sync("sense:hazard:restart_gate")
        assert rec_h is not None, "brak rekordu sense:hazard:restart_gate w KV po credit update"
        replay = LatentMCTSPlanner.create_unified(kv_store=kv2)
        assert float(replay._action_hazard_overrides.get("restart_gate", 0.0)) > 0.0, \
            "planner odtworzony z KV ma amnezje hazardu (brak hydratacji sense:hazard:*)"
    finally:
        asyncio.run(kv2.close())


def test_c4_t4_cpof_anchor_key_first(c4_daemon: _C4Daemon) -> None:
    """R5: kotwiczenie CPoF key-first na istniejacym kluczu + jawny status dla nieistniejacej encji."""
    seeded = c4_daemon.rpc("remember", {
        "key": "fact:c4:anchor_svc", "value": "anchor_service_v1", "confidence": 0.90,
        "session_id": "c4_t4",
        "relations": [{"source": "fact:c4:anchor_svc", "predicate": "causes", "target": "fact:c4:db_timeout", "confidence": 0.85}],
    })
    assert seeded.get("persisted") is True, f"seed relacji krawedzi przyczynowej nie powiodl sie: {_blob(seeded)[:900]}"

    wi = c4_daemon.rpc("what_if", {"entity": "fact:c4:anchor_svc", "action": "restart_gate", "depth": 2, "sims": 24})
    assert wi.get("status") != "no_data", f"CPoF nie zakotwiczyl sie na istniejacym kluczu: {_blob(wi)[:900]}"
    paths = int(_num(wi, "paths_count") or 0)
    assert paths > 0, f"istniejacy klucz z krawedzia przyczynowa nie daje sciezek CPoF: {_blob(wi)[:900]}"
    assert str(wi.get("anchor_method") or "") in ("direct", "lexical", "vector_bridge", "key_first", "key"), _blob(wi)[:300]

    bad = c4_daemon.rpc("what_if", {"entity": "nonexistent_token_c4_999", "action": "restart_gate", "depth": 2, "sims": 24})
    b_paths = int(_num(bad, "paths_count") or 0)
    b_cpof = int(_num(bad, "cpof_count") or 0)
    b_blob = _blob(bad)
    assert b_paths == 0 and b_cpof == 0, f"luzne dopasowanie wygenerowalo falszywe sciezki: paths={b_paths} cpof={b_cpof} payload={b_blob[:900]}"
    assert ("entity_not_found" in b_blob or "anchor_warning" in b_blob), \
        f"brak jawnego statusu/anchor_warning dla nieistniejacej encji: {b_blob[:900]}"



def _canon(payload: dict[str, Any]) -> str:
    return str(payload.get("key") or "")


def test_c4_t1_remember_get_delete_roundtrip(c4_daemon: _C4Daemon) -> None:
    """R1: remember(key, predicate='note') -> get(key) -> delete(key) na tym samym kluczu bazowym."""
    rem = c4_daemon.rpc("remember", {
        "key": "fact:c4:alpha", "predicate": "note", "value": "val_initial",
        "confidence": 0.85, "session_id": "c4_t1",
    })
    assert rem.get("persisted") is True, f"remember nie utrwalil rekordu: {_blob(rem)[:600]}"
    assert _canon(rem).startswith("fact:c4:alpha"), f"brak jawnego kanonicznego key w odpowiedzi: {_canon(rem)!r}"

    got = c4_daemon.rpc("get", {"key": "fact:c4:alpha"})
    assert got.get("found") is True, f"get(klucz bazowy) nie widzi zapisu remember: {_blob(got)[:800]}"
    assert "val_initial" in _blob(got), f"get nie zwraca zapisanej wartosci: {_blob(got)[:800]}"

    dele = c4_daemon.rpc("delete", {"key": "fact:c4:alpha"})
    assert dele.get("deleted") is True and dele.get("found") is True, f"delete(klucz bazowy) nie usunal rekordu: {_blob(dele)[:800]}"
    assert int(dele.get("vector_points_deleted") or 0) > 0, f"delete nie usunal punktu wektorowego: {_blob(dele)[:800]}"

    got2 = c4_daemon.rpc("get", {"key": "fact:c4:alpha"})
    assert got2.get("found") is False, f"get po delete nadal zwraca rekord: {_blob(got2)[:800]}"
    rec = c4_daemon.rpc("recall", {"query": "val_initial", "limit": 10})
    assert "val_initial" not in _blob(rec.get("records") or []), f"recall zwraca usuniety rekord: {_blob(rec.get('records'))[:800]}"

    assert c4_daemon.rpc("get", {"key": "fact:c4:never_written"}).get("found") is False
    assert c4_daemon.rpc("delete", {"key": "fact:c4:never_written"}).get("deleted") is False


def test_c4_t2_supersede_visible_and_live_jtms(c4_daemon: _C4Daemon) -> None:
    """A4: jawny supersede P -> recall tylko aktywna wersja; Q dostaje zywy JTMS (stale premise + dyskonto)."""
    p1 = c4_daemon.rpc("remember", {
        "key": "fact:c4:premise", "value": "mode_v1", "confidence": 0.80, "session_id": "c4_t2",
    })
    assert p1.get("persisted") is True, _blob(p1)[:600]
    q1 = c4_daemon.rpc("remember", {
        "key": "fact:c4:derived", "value": "derived_mode_v1", "confidence": 0.90,
        "source_type": "agent_inference", "session_id": "c4_t2",
        "metadata": {"premises": ["fact:c4:premise"]},
    })
    assert q1.get("persisted") is True, _blob(q1)[:600]

    p2 = c4_daemon.rpc("remember", {
        "key": "fact:c4:premise", "value": "mode_v2", "confidence": 0.95,
        "reason": "explicit_supersede", "session_id": "c4_t2",
    })
    assert p2.get("persisted") is True, f"supersede nie zostal utrwalony: {_blob(p2)[:800]}"

    rec = c4_daemon.rpc("recall", {"query": "premise mode", "limit": 10, "session_id": "c4_t2"})
    premise_recs = [r for r in (rec.get("records") or []) if str(r.get("key") or "").startswith("fact:c4:premise")]
    rec_blob = _blob(premise_recs)
    assert "mode_v2" in rec_blob, f"recall nie zwraca aktywnej wersji P (mode_v2): {rec_blob[:900]}"
    assert "mode_v1" not in rec_blob, f"recall zwraca ZAROWNO zastapiona jak i aktywna wersje: {rec_blob[:900]}"

    active = c4_daemon.rpc("atlas_get", {"key": "fact:c4:premise"})
    assert "mode_v2" in _blob(active), f"aktywna wersja P nie jest mode_v2: {_blob(active)[:800]}"

    dep = c4_daemon.rpc("get", {"key": "fact:c4:derived"})
    dep_atlas = c4_daemon.rpc("atlas_get", {"key": "fact:c4:derived"})
    dep_blob = _blob(dep) + _blob(dep_atlas)
    jtms_live = (
        re.search(r'"needs_revalidation"\s*:\s*true', dep_blob) is not None
        or re.search(r'"jtms_stale_premise"\s*:\s*true', dep_blob) is not None
        or re.search(r'"epistemic_status"\s*:\s*"[^"]*(needs_reverification|needs_revalidation|stale)', dep_blob, re.I) is not None
    )
    assert jtms_live, f"Q nie dostal ZYWEJ adnotacji JTMS po supersede P: {dep_blob[:900]}"
    conf = _num(dep_atlas, "confidence")
    if conf is None:
        conf = _num(dep, "confidence")
    assert conf is not None and conf < 0.90, f"Q nie ma obnizonej pewnosci po supersede P: confidence={conf}"

