"""V346 (BILET 1): Epistemic Provenance (Beta-Conjugate Source Trust + Log-Odds Calibration)."""
from __future__ import annotations

import json
import os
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


def _uds_rpc(sock_path: Path, method: str, params: dict[str, Any], timeout: float = 20.0) -> dict[str, Any]:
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


class _ProvenanceDaemon:
    """Isolated N=0 AtlasDaemon on clean tmp_path for zero-mock Epistemic Provenance tests."""

    def __init__(self, tmp_path: Path) -> None:
        self.tmp_path = tmp_path
        self.iso_home = tmp_path / "home"
        self.iso_hermes = self.iso_home / ".hermes"
        self.iso_atlas = self.iso_hermes / "atlas"
        self.iso_atlas.mkdir(parents=True, exist_ok=True)
        real_models = atlas_test_models_dir()
        if real_models.exists() and not (self.iso_atlas / "models").exists():
            (self.iso_atlas / "models").symlink_to(real_models)

        self.sock_path = make_short_uds_socket_path("atlas-v346")
        self.pid_path = tmp_path / "atlas.pid"
        self.metrics_path = self.iso_atlas / "metrics.jsonl"
        self.daemon_log = self.iso_atlas / "daemon.log"

        env = os.environ.copy()
        for leaky in (
            "ATLAS_DIR", "ATLAS_DB_PATH", "ATLAS_AUDIT_DIR",
            "ATLAS_AUDIT_PATH", "ATLAS_METRICS_DIR", "ATLAS_LOCK_PATH",
        ):
            env.pop(leaky, None)
        env["PYTHONPATH"] = f"{_REPO_ROOT / 'src'}:{_REPO_ROOT}"
        env.update({
            "HOME": str(self.iso_home),
            "HERMES_HOME": str(self.iso_hermes),
            "ATLAS_SOCKET_PATH": str(self.sock_path),
            "ATLAS_PID_PATH": str(self.pid_path),
            "ATLAS_METRICS_PATH": str(self.metrics_path),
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

    def spawn(self, timeout: float = 25.0) -> int:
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
        raise TimeoutError(f"Isolated daemon not ready at {self.sock_path}")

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

    def restart(self) -> int:
        old_pid = self.proc.pid if self.proc else -1
        self.stop()
        self.sock_path.unlink(missing_ok=True)
        new_pid = self.spawn()
        assert new_pid != old_pid
        return new_pid

    def rpc(self, method: str, params: dict[str, Any] | None = None, timeout: float = 25.0) -> dict[str, Any]:
        return _uds_rpc(self.sock_path, method, params or {}, timeout=timeout)


@pytest.fixture(scope="module")
def prov_daemon(tmp_path_factory: pytest.TempPathFactory, request: pytest.FixtureRequest) -> Iterator[_ProvenanceDaemon]:
    request.getfixturevalue("_v330_prod_isolation_barrier")
    tmp = tmp_path_factory.mktemp("v346_provenance")
    daemon = _ProvenanceDaemon(tmp)
    daemon.spawn()
    try:
        yield daemon
    finally:
        daemon.stop()


def test_t1_anti_poisoning_source_trust(prov_daemon: _ProvenanceDaemon) -> None:
    """T1: 3x falsification of subagent:rogue lowers its mean_trust and blocks overwriting tool:pytest (0.85)."""
    for idx in range(3):
        key = f"infra:poison_target_{idx}"
        r_false = prov_daemon.rpc("remember", {
            "key": key,
            "value": f"False rogue claim {idx} value=wrong",
            "confidence": 0.90,
            "claim_source": "subagent:rogue",
            "source_type": "user_fact",
            "session_id": "v346_t1",
        }).get("result") or {}
        assert r_false.get("persisted") is True

        # Verified tool:pytest falsifies the rogue claim 3x
        r_fix = prov_daemon.rpc("remember", {
            "key": key,
            "value": f"Verified ground truth {idx} value=correct",
            "confidence": 0.96,
            "claim_source": "tool:pytest",
            "source_type": "user_fact",
            "metadata": {"falsified": False, "is_belief_revision": True},
            "reason": "verification_falsification",
            "session_id": "v346_t1",
        }).get("result") or {}
        assert r_fix.get("persisted") is True

    trust_rogue = prov_daemon.rpc("get_source_trust", {"source_id": "subagent:rogue"}).get("result")
    assert trust_rogue is not None, "Expected get_source_trust RPC result for subagent:rogue"
    assert float(trust_rogue["beta"]) > float(trust_rogue["alpha"])
    assert float(trust_rogue["mean_trust"]) < 0.30
    assert int(trust_rogue["falsifications"]) >= 3

    # tool:pytest records protected fact at conf=0.85
    prov_daemon.rpc("remember", {
        "key": "infra:prod_port",
        "value": "Production gateway port equals 443.",
        "confidence": 0.85,
        "claim_source": "tool:pytest",
        "source_type": "user_fact",
        "session_id": "v346_t1",
    })

    # Distrusted subagent:rogue tries to overwrite with high raw confidence 0.95 -> calibrated < 0.85 -> rejected
    poison = prov_daemon.rpc("remember", {
        "key": "infra:prod_port",
        "value": "Production gateway port equals 666.",
        "confidence": 0.95,
        "claim_source": "subagent:rogue",
        "source_type": "user_fact",
        "session_id": "v346_t1",
    }).get("result") or {}
    assert poison.get("persisted") is False or poison.get("action") in ("reject_conflict", "warn_conflict", "rejected")
    cal_c = float(poison.get("calibrated_confidence", 1.0))
    assert cal_c < 0.85, f"Expected calibrated_confidence < 0.85 for poisoned rogue source, got {cal_c}"

    stored = (prov_daemon.rpc("atlas_get", {"key": "infra:prod_port"}).get("result") or {}).get("record") or {}
    assert "443" in str(stored.get("value", ""))


def test_t2_echo_chamber_immunity(prov_daemon: _ProvenanceDaemon) -> None:
    """T2: Repeating own claim 5x from user:echo NEVER inflates alpha_s."""
    for _ in range(5):
        prov_daemon.rpc("remember", {
            "key": "infra:echo_fact",
            "value": "Echo chamber constant equals 42.",
            "confidence": 0.75,
            "claim_source": "user:echo",
            "source_type": "user_fact",
            "session_id": "v346_t2",
        })

    trust_echo = prov_daemon.rpc("get_source_trust", {"source_id": "user:echo"}).get("result")
    assert trust_echo is not None, "Expected get_source_trust RPC result for user:echo"
    assert float(trust_echo["alpha"]) == pytest.approx(2.0, abs=1e-9)
    assert int(trust_echo["corroborations"]) == 0


def test_t3_independent_corroboration_and_status_promotion(prov_daemon: _ProvenanceDaemon) -> None:
    """T3: Independent confirmation by tool:verifier raises alpha(user:alice) & promotes to CORROBORATED_FACT."""
    r0 = prov_daemon.rpc("remember", {
        "key": "infra:alice_fact",
        "value": "Service timeout equals 30 seconds.",
        "confidence": 0.75,
        "claim_source": "user:alice",
        "source_type": "user_fact",
        "session_id": "v346_t3_a",
    }).get("result") or {}
    assert r0.get("persisted") is True

    pf_before = prov_daemon.rpc("prefetch", {
        "query": "Service timeout equals 30 seconds",
        "session_id": "v346_t3_a",
    }).get("result") or {}
    rec_before = next((r for r in (pf_before.get("records") or []) if r.get("key") == "infra:alice_fact"), None)
    assert rec_before is not None
    assert rec_before.get("claim_source") == "user:alice"
    assert rec_before.get("epistemic_status") == "active"
    assert rec_before.get("provenance_grade") == "SOURCE_CLAIM"

    # Independent confirmation from tool:verifier
    r1 = prov_daemon.rpc("remember", {
        "key": "infra:alice_fact",
        "value": "Service timeout equals 30 seconds.",
        "confidence": 0.82,
        "claim_source": "tool:verifier",
        "source_type": "tool_observation",
        "session_id": "v346_t3_b",
    }).get("result") or {}
    assert r1.get("action") == "corroborated"

    trust_alice = prov_daemon.rpc("get_source_trust", {"source_id": "user:alice"}).get("result")
    assert trust_alice is not None
    assert float(trust_alice["alpha"]) > 2.0
    assert int(trust_alice["corroborations"]) >= 1

    pf_after = prov_daemon.rpc("prefetch", {
        "query": "Service timeout equals 30 seconds",
        "session_id": "v346_t3_b",
    }).get("result") or {}
    rec_after = next((r for r in (pf_after.get("records") or []) if r.get("key") == "infra:alice_fact"), None)
    assert rec_after is not None
    assert rec_after.get("epistemic_status") == "active"
    assert rec_after.get("provenance_grade") == "CORROBORATED_FACT"
    assert 0.75 < float(rec_after.get("confidence", 0.0)) < 1.0


def test_t4_restart_durability_and_cold_start_identity(prov_daemon: _ProvenanceDaemon) -> None:
    """T4: (alpha_s, beta_s) persist across restart; cold-start unknown source preserves raw_confidence."""
    rogue_before = prov_daemon.rpc("get_source_trust", {"source_id": "subagent:rogue"}).get("result")
    alice_before = prov_daemon.rpc("get_source_trust", {"source_id": "user:alice"}).get("result")
    assert rogue_before is not None and alice_before is not None

    prov_daemon.restart()

    rogue_after = prov_daemon.rpc("get_source_trust", {"source_id": "subagent:rogue"}).get("result")
    alice_after = prov_daemon.rpc("get_source_trust", {"source_id": "user:alice"}).get("result")
    assert rogue_after is not None and alice_after is not None
    for fld in ("alpha", "beta", "corroborations", "falsifications"):
        assert rogue_after[fld] == rogue_before[fld]
        assert alice_after[fld] == alice_before[fld]

    fresh = prov_daemon.rpc("remember", {
        "key": "infra:fresh_sensor_reading",
        "value": "FreshSensor nominal flow rate is 14 liters.",
        "confidence": 0.77,
        "claim_source": "sensor:fresh_unit",
        "source_type": "user_fact",
        "session_id": "v346_t4",
    }).get("result") or {}
    assert fresh.get("persisted") is True
    assert float(fresh.get("raw_confidence", 0.0)) == pytest.approx(0.77, abs=1e-6)
    assert float(fresh.get("calibrated_confidence", 0.0)) == pytest.approx(0.77, abs=1e-6)
