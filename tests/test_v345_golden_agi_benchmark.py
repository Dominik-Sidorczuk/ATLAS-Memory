"""V345-GOLDEN-BENCHMARK: Deterministic, mock-free 10-scenario E2E AGI baseline on isolated AtlasDaemon."""
from __future__ import annotations

import json
import os
import signal
import socket
import statistics
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterator

import pytest
from conftest import atlas_test_models_dir, make_short_uds_socket_path

_REPO_ROOT = Path(__file__).resolve().parents[1]
KPI_ROWS: list[tuple[str, str, str, str]] = []


def _record_kpi(scenario_id: str, name: str, status: str, kpi: str) -> None:
    KPI_ROWS.append((scenario_id, name, status, kpi))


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
            chunk = sock.recv(4 - len(hdr))
            if not chunk:
                raise ConnectionError("Incomplete UDS response header")
            hdr += chunk
        length = struct.unpack(">I", hdr)[0]
        buf = b""
        while len(buf) < length:
            chunk = sock.recv(length - len(buf))
            if not chunk:
                raise ConnectionError("Incomplete UDS response payload")
            buf += chunk
    return json.loads(buf.decode("utf-8"))


class _BenchDaemon:
    """Isolated N=0 AtlasDaemon controller on clean tmp_path (zero mocks, zero prod state)."""

    def __init__(self, tmp_path: Path) -> None:
        self.tmp_path = tmp_path
        self.iso_home = tmp_path / "home"
        self.iso_hermes = self.iso_home / ".hermes"
        self.iso_atlas = self.iso_hermes / "atlas"
        self.iso_atlas.mkdir(parents=True, exist_ok=True)
        real_models = atlas_test_models_dir()
        if real_models.exists() and not (self.iso_atlas / "models").exists():
            (self.iso_atlas / "models").symlink_to(real_models)

        self.sock_path = make_short_uds_socket_path("atlas-v345")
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
        log_tail = self.daemon_log.read_text(errors="replace")[-1200:] if self.daemon_log.exists() else ""
        raise TimeoutError(f"Isolated daemon failed to become ready:\n{log_tail}")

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

    def read_metrics(self) -> list[dict[str, Any]]:
        from tests.conftest import read_arrow_telemetry_rows
        return read_arrow_telemetry_rows(self.iso_atlas / "telemetry")

    def wait_for_recall_rows(self, predicate_fn: Any, *, timeout: float = 2.0) -> list[dict[str, Any]]:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            rows = [r for r in self.read_metrics() if r.get("event") == "recall" and predicate_fn(r)]
            if rows:
                return rows
            time.sleep(0.05)
        return [r for r in self.read_metrics() if r.get("event") == "recall" and predicate_fn(r)]


@pytest.fixture(scope="module")
def bench_daemon(tmp_path_factory: pytest.TempPathFactory, request: pytest.FixtureRequest) -> Iterator[_BenchDaemon]:
    request.getfixturevalue("_v330_prod_isolation_barrier")
    tmp = tmp_path_factory.mktemp("v345_golden_bench")
    KPI_ROWS.clear()
    daemon = _BenchDaemon(tmp)
    daemon.spawn()
    try:
        yield daemon
    finally:
        daemon.stop()


@pytest.mark.requires_encoder
def test_s01_cold_start_n0_green_and_ood_abstain(bench_daemon: _BenchDaemon) -> None:
    """S01: Clean N=0 cold start passes BootDAG READY checks and abstains on OOD."""
    log_txt = bench_daemon.daemon_log.read_text(encoding="utf-8", errors="replace")
    assert "[BOOT:DAG]" in log_txt and "[BOOT:HEALTH] status=READY" in log_txt

    ood = bench_daemon.rpc("prefetch", {
        "query": "xyzzy_nonexistent_quasar_flux_lattice_9911",
        "session_id": "bench_s01",
    }).get("result") or {}
    assert int(ood.get("count", -1)) == 0
    assert ood.get("decision_state") == "ABSTAIN_UNKNOWN"
    _record_kpi("S01", "Cold Start (N=0)", "PASS", f"boot=DAG READY, ood={ood.get('decision_state')}, hits={ood.get('count')}")


@pytest.mark.requires_encoder
def test_s02_durability_and_session_isolation(bench_daemon: _BenchDaemon) -> None:
    """S02: Durable user_facts survive restart across kv/vec/graph; hot_buffer does not leak."""
    seed_facts = [
        ("infra:gateway_core", "infra:auth_service", "routes_to", "GatewayCore routes traffic to AuthService over mTLS."),
        ("infra:auth_service", "infra:db_primary", "depends_on", "AuthService depends_on DbPrimary for session verification."),
        ("infra:db_primary", "infra:nvme_raid", "hosted_on", "DbPrimary storage is hosted_on NvmeRaid array."),
        ("infra:cache_layer", "infra:gateway_core", "accelerates", "CacheLayer accelerates GatewayCore edge lookup responses."),
        ("infra:metrics_collector", "infra:audit_ledger", "archives_to", "MetricsCollector archives telemetry to AuditLedger."),
        ("infra:rate_limiter", "infra:gateway_core", "protects", "RateLimiter protects GatewayCore from burst floods."),
        ("infra:tls_terminator", "infra:gateway_core", "fronts", "TlsTerminator handles TLS termination for GatewayCore."),
        ("infra:replica_node", "infra:db_primary", "replicates", "ReplicaNode replicates WAL stream from DbPrimary."),
    ]
    for key, tgt, rel, text in seed_facts:
        r = bench_daemon.rpc("remember", {
            "key": key,
            "value": text,
            "relation": rel,
            "target": tgt,
            "confidence": 0.92,
            "session_id": "bench_sess_A",
            "source_type": "user_fact",
        }).get("result") or {}
        assert r.get("persisted") is True

    # Transient working memory item written in session A must stay isolated from session B hot_buffer
    r_tmp = bench_daemon.rpc("remember", {
        "key": "session_note:ephemeral_scratch",
        "value": "GatewayCore temporary scratchpad note from bench_sess_A only.",
        "confidence": 0.65,
        "session_id": "bench_sess_A",
        "source_type": "agent_working",
    }).get("result") or {}
    assert r_tmp.get("persisted") is True

    bench_daemon.restart()

    pf = bench_daemon.rpc("prefetch", {
        "query": "GatewayCore routes traffic AuthService DbPrimary",
        "session_id": "bench_sess_B",
    }).get("result") or {}
    # V353-C1: strict session boundary - bench_sess_A records must NOT surface in bench_sess_B.
    assert int(pf.get("count", -1)) == 0, f"prefetch leaked bench_sess_A records into bench_sess_B: {pf.get('count')}"
    # Durability positive control: the same facts ARE recallable in their own session after restart.
    pf_a = bench_daemon.rpc("prefetch", {
        "query": "GatewayCore routes traffic AuthService DbPrimary",
        "session_id": "bench_sess_A",
    }).get("result") or {}
    assert int(pf_a.get("count", 0)) >= 1, f"own-session (bench_sess_A) prefetch must survive restart: {pf_a.get('count')}"
    assert pf_a.get("decision_state") == "ADMIT"

    rec_keys = [str(r.get("key") or "") for r in (pf.get("records") or [])]
    assert "session_note:ephemeral_scratch" not in rec_keys

    recall_rows = bench_daemon.wait_for_recall_rows(lambda r: r.get("session_id") == "bench_sess_B")
    assert recall_rows, "Expected recall row in metrics.jsonl for bench_sess_B"
    ch = (recall_rows[-1].get("fields") or {}).get("channel_distribution") or {}
    # V353-C1 contract: explicit non-global session_id is a hard boundary on ALL channels -
    # bench_sess_A records must be invisible to bench_sess_B (KV, USearch, graph, HotBuffer).
    assert int(ch.get("kv", -1)) == 0, f"KV leaked bench_sess_A records into bench_sess_B: {ch}"
    assert int(ch.get("vec", -1)) == 0, f"VEC leaked bench_sess_A records into bench_sess_B: {ch}"
    assert int(ch.get("graph", -1)) == 0, f"GRAPH leaked bench_sess_A records into bench_sess_B: {ch}"
    assert int(ch.get("hot", -1)) == 0
    _record_kpi("S02", "Durability & Session Iso", "PASS", f"isolated cross-session: {ch}")
    # Positive control: the SAME durable facts recall fully inside their OWN session (post-restart).
    bench_daemon.rpc("recall", {"query": "payments gateway HTTPS billing service port", "limit": 6, "session_id": "bench_sess_A"})
    own_rows = bench_daemon.wait_for_recall_rows(lambda r: r.get("session_id") == "bench_sess_A")
    assert own_rows, "Expected recall row in metrics.jsonl for bench_sess_A"
    ch_own = (own_rows[-1].get("fields") or {}).get("channel_distribution") or {}
    assert int(ch_own.get("kv", 0)) > 0, f"own-session (bench_sess_A) KV recall must stay positive: {ch_own}"
    assert int(ch_own.get("vec", 0)) > 0, f"own-session (bench_sess_A) VEC recall must stay positive: {ch_own}"


@pytest.mark.requires_encoder
def test_s03_popperian_corroboration(bench_daemon: _BenchDaemon) -> None:
    """S03: Two independent confirmations increase confidence non-linearly without saturating at 1.0."""
    r0 = bench_daemon.rpc("remember", {
        "key": "infra:cache_ttl",
        "value": "Redis cache TTL equals 300 seconds.",
        "confidence": 0.70,
        "session_id": "bench_s03_a",
        "source_type": "user_fact",
    }).get("result") or {}
    assert r0.get("persisted") is True

    r1 = bench_daemon.rpc("remember", {
        "key": "infra:cache_ttl",
        "value": "Redis cache TTL equals 300 seconds.",
        "confidence": 0.80,
        "session_id": "bench_s03_b",
        "source_type": "tool_observation",
    }).get("result") or {}
    assert r1.get("action") == "corroborated"
    c1 = float((bench_daemon.rpc("atlas_get", {"key": "infra:cache_ttl"}).get("result") or {}).get("confidence", 0.0))

    r2 = bench_daemon.rpc("remember", {
        "key": "infra:cache_ttl",
        "value": "Redis cache TTL equals 300 seconds.",
        "confidence": 0.82,
        "session_id": "bench_s03_c",
        "source_type": "sensor_observation",
    }).get("result") or {}
    assert r2.get("action") == "corroborated"
    stored2 = bench_daemon.rpc("get", {"key": "infra:cache_ttl"}).get("result") or {}
    st2 = stored2.get("state") or {}
    c2 = float(st2.get("confidence", 0.0))
    meta2 = st2.get("metadata") or {}
    assert 0.70 < c1 < c2 < 1.0
    assert int(meta2.get("corroboration_count", 0)) >= 2
    _record_kpi("S03", "Popperian Corroboration", "PASS", f"0.70 -> {c1:.4f} -> {c2:.4f} (<1.0, n={meta2.get('corroboration_count')})")


@pytest.mark.requires_encoder
def test_s04_epoche_conflict_escalate_and_frontier(bench_daemon: _BenchDaemon) -> None:
    """S04: Comparable contradictions preserve both hypotheses, return CONFLICT_ESCALATE & u_contra_nats > 0."""
    bench_daemon.rpc("remember", {
        "key": "infra:reactor_limit",
        "value": "Reactor parameter X equals 5 units.",
        "confidence": 0.85,
        "session_id": "bench_s04",
        "source_type": "user_fact",
    })
    bench_daemon.rpc("remember", {
        "key": "infra:reactor_limit",
        "value": "Reactor parameter X equals 7 units.",
        "confidence": 0.84,
        "session_id": "bench_s04",
        "source_type": "user_fact",
    })

    pf = bench_daemon.rpc("prefetch", {
        "query": "Reactor parameter X units",
        "session_id": "bench_s04",
    }).get("result") or {}
    assert pf.get("decision_state") == "CONFLICT_ESCALATE"
    u_contra = float(pf.get("u_contra_nats", 0.0) or 0.0)
    assert u_contra > 0.0

    ctx_txt = str(pf.get("formatted_context") or "") + json.dumps(pf.get("records") or [], ensure_ascii=False)
    assert "5 units" in ctx_txt and "7 units" in ctx_txt

    frontier = bench_daemon.rpc("get_epistemic_frontier", {}).get("result") or {}
    assert int(frontier.get("open_count", 0)) > 0
    _record_kpi("S04", "Epoche Conflict Escalate", "PASS", f"state={pf.get('decision_state')}, u_contra={u_contra:.4f} nats, frontier={frontier.get('open_count')}")


@pytest.mark.requires_encoder
def test_s05_falsification_ctms_cascade_and_frontier_closure(bench_daemon: _BenchDaemon) -> None:
    """S05: Falsifying upstream node marks B->C as NEEDS_REVERIFICATION, spares independent D, closes frontier."""
    bench_daemon.rpc("remember", {
        "key": "ctms:node_a",
        "value": "Upstream BusA operational",
        "relation": "supports",
        "target": "ctms:node_b",
        "confidence": 0.95,
        "session_id": "bench_s05",
        "source_type": "user_fact",
    })
    bench_daemon.rpc("remember", {
        "key": "ctms:node_b",
        "value": "CoolingPumpB operational",
        "relation": "supports",
        "target": "ctms:node_c",
        "confidence": 0.90,
        "session_id": "bench_s05",
        "source_type": "user_fact",
    })
    bench_daemon.rpc("remember", {
        "key": "ctms:node_c",
        "value": "ReactorCoreC nominal",
        "confidence": 0.90,
        "session_id": "bench_s05",
        "source_type": "user_fact",
    })
    bench_daemon.rpc("remember", {
        "key": "ctms:node_d",
        "value": "Independent LoggingSinkD nominal",
        "confidence": 0.94,
        "session_id": "bench_s05",
        "source_type": "user_fact",
    })

    # Strong Popperian falsification on ctms:node_a
    falsif = bench_daemon.rpc("remember", {
        "key": "ctms:node_a",
        "value": "Upstream BusA falsified and offline",
        "confidence": 0.99,
        "metadata": {"falsified": True, "is_belief_revision": True},
        "reason": "falsification",
        "session_id": "bench_s05",
        "source_type": "user_fact",
    }).get("result") or {}
    assert falsif.get("persisted") is True

    st_b = ((bench_daemon.rpc("atlas_get", {"key": "ctms:node_b"}).get("result") or {}).get("record") or {}).get("epistemic_status")
    st_c = ((bench_daemon.rpc("atlas_get", {"key": "ctms:node_c"}).get("result") or {}).get("record") or {}).get("epistemic_status")
    st_d = ((bench_daemon.rpc("atlas_get", {"key": "ctms:node_d"}).get("result") or {}).get("record") or {}).get("epistemic_status")
    assert st_b == "NEEDS_REVERIFICATION"
    assert st_c == "NEEDS_REVERIFICATION"
    assert st_d == "active"

    # Trigger OOD epistemic frontier gap and auto-close it with grounding observation
    pf_gap = bench_daemon.rpc("prefetch", {
        "query": "cryo_manifold_valve_k9 calibration pressure",
        "session_id": "bench_s05",
    }).get("result") or {}
    assert pf_gap.get("decision_state") == "ABSTAIN_UNKNOWN"
    gap_id = (pf_gap.get("epistemic_inquiry") or {}).get("inquiry_id")
    assert gap_id

    f_before = bench_daemon.rpc("get_epistemic_frontier", {}).get("result") or {}
    assert any(it.get("inquiry_id") == gap_id for it in (f_before.get("frontier") or []))

    bench_daemon.rpc("remember", {
        "key": "fact:cryo_manifold_valve_k9:calibration",
        "value": "cryo_manifold_valve_k9 calibration pressure equals 4.2 bar.",
        "confidence": 0.96,
        "session_id": "bench_s05",
        "source_type": "user_fact",
    })
    f_after = bench_daemon.rpc("get_epistemic_frontier", {}).get("result") or {}
    assert not any(it.get("inquiry_id") == gap_id for it in (f_after.get("frontier") or []))
    _record_kpi("S05", "Falsification & CTMS", "PASS", f"B={st_b}, C={st_c}, D={st_d}, gap_closed={gap_id}")


@pytest.mark.requires_encoder
def test_s06_cpof_diffusion_to_mcts_hazard(bench_daemon: _BenchDaemon) -> None:
    """S06: Hub/articulation node raises CPoF count and increases destructive action hazard vs inspect."""
    hub_edges = [
        ("topo:cluster_l1", "HubBridge", "triggers", "ClusterL1 triggers HubBridge overload."),
        ("topo:hub_bridge", "ClusterR1", "causes", "HubBridge causes ClusterR1 saturation."),
        ("topo:cluster_r1", "ClusterL1", "triggers", "ClusterR1 triggers ClusterL1 feedback loop."),
        ("topo:hub_bridge_r2", "ClusterR2", "causes", "HubBridge causes ClusterR2 failover."),
    ]
    for key, tgt, pred, text in hub_edges:
        bench_daemon.rpc("remember", {
            "key": key,
            "value": text,
            "predicate": pred,
            "target": tgt,
            "confidence": 0.93,
            "session_id": "bench_s06",
            "source_type": "user_fact",
        })

    wi_dest = bench_daemon.rpc("what_if", {"entity": "HubBridge", "action": "delete HubBridge", "depth": 3}).get("result") or {}
    wi_safe = bench_daemon.rpc("what_if", {"entity": "HubBridge", "action": "inspect HubBridge", "depth": 3}).get("result") or {}

    assert int(wi_dest.get("cpof_count", 0)) > 0
    mcts_dest = wi_dest.get("mcts_plan") or {}
    mcts_safe = wi_safe.get("mcts_plan") or {}
    h_dest = float(mcts_dest.get("hazard_cost", 0.0) or 0.0)
    h_safe = float(mcts_safe.get("hazard_cost", 0.0) or 0.0)
    dest_map = mcts_dest.get("action_hazard_map") or {}
    safe_map = mcts_safe.get("action_hazard_map") or {}
    policy = wi_dest.get("optimal_counterfactual_policy") or []
    # HAZARD_SAFETY_CAP (0.60) filters out destructive action before MCTS search; safe inspect remains
    assert "delete HubBridge" not in dest_map
    assert "delete HubBridge" not in policy
    assert "inspect HubBridge" in safe_map and float(safe_map["inspect HubBridge"]) < 0.60
    cpof_bottleneck_haz = [float(v) for k, v in dest_map.items() if "cpof_bottleneck" in k]
    assert cpof_bottleneck_haz and max(cpof_bottleneck_haz) > float(safe_map["inspect HubBridge"])
    _record_kpi(
        "S06",
        "CPoF -> MCTS Hazard",
        "PASS",
        f"cpof={wi_dest.get('cpof_count')}, del_rejected=True, max_cpof_haz={max(cpof_bottleneck_haz):.3f} vs inspect={float(safe_map['inspect HubBridge']):.3f}, dest_cost={h_dest:.3f}, safe_cost={h_safe:.3f}",
    )


@pytest.mark.requires_encoder
def test_s07_closed_loop_credit_assignment(bench_daemon: _BenchDaemon) -> None:
    """S07: Three negative action outcomes elevate hazard, reduce calibration error, shift policy."""
    wi0 = bench_daemon.rpc("what_if", {"entity": "GatewayCore", "action": "route_alpha", "depth": 3}).get("result") or {}
    plan_id = str(wi0.get("plan_id") or "")
    assert plan_id

    hazards: list[float] = []
    brier_losses: list[float] = []
    for step in range(3):
        out_r = bench_daemon.rpc("record_action_outcome", {
            "plan_id": plan_id,
            "action": "route_alpha",
            "observed_outcome": f"Timeout failure #{step + 1} on route_alpha",
            "success": False,
            "actual_cost": 0.90,
        }).get("result") or {}
        assert out_r.get("status") == "ok"
        hazards.append(float(out_r["updated_hazard"]))
        brier_losses.append(float(out_r["brier_loss"]))

    bench_daemon.rpc("record_action_outcome", {
        "plan_id": plan_id,
        "action": "route_beta",
        "observed_outcome": "Healthy fast path on route_beta",
        "success": True,
        "actual_cost": 0.05,
    })

    assert hazards[0] < hazards[1] < hazards[2]
    assert brier_losses[2] < brier_losses[0]

    wi_a = bench_daemon.rpc("what_if", {"entity": "GatewayCore", "action": "route_alpha", "depth": 3}).get("result") or {}
    wi_b = bench_daemon.rpc("what_if", {"entity": "GatewayCore", "action": "route_beta", "depth": 3}).get("result") or {}
    m_a = wi_a.get("mcts_plan") or {}
    m_b = wi_b.get("mcts_plan") or {}
    haz_a = float((m_a.get("action_hazard_map") or {}).get("route_alpha", m_a.get("hazard_cost", 0.0)))
    haz_b = float((m_b.get("action_hazard_map") or {}).get("route_beta", m_b.get("hazard_cost", 0.0)))
    assert haz_a > haz_b
    _record_kpi("S07", "Credit Assignment Loop", "PASS", f"haz={hazards[0]:.3f}->{hazards[-1]:.3f}, alpha={haz_a:.3f} vs beta={haz_b:.3f}")


@pytest.mark.requires_encoder
def test_s08_fail_closed_active_sensing_and_mala(bench_daemon: _BenchDaemon) -> None:
    """S08: observed_value=None returns -32602 without state mutation; real mismatch drives MALA."""
    reg = bench_daemon.rpc("active_sensing", {
        "action": "register",
        "target_entity": "NodeSensorB",
        "expected_predicate": "state",
        "expected_value": "nominal",
    }).get("result") or {}
    assert reg.get("registered") is True

    bad_res = bench_daemon.rpc("active_sensing", {
        "target_entity": "NodeSensorB",
        "observed_value": None,
        "predicate": "state",
    })
    err = bad_res.get("error") or {}
    assert int(err.get("code", 0)) == -32602

    obs_kv = bench_daemon.rpc("atlas_get", {"key": "observation:nodesensorb:last_observed"}).get("result") or {}
    assert obs_kv.get("found") is False

    real_obs = bench_daemon.rpc("active_sensing", {
        "target_entity": "NodeSensorB",
        "observed_value": "overheating",
        "predicate": "state",
    }).get("result") or {}
    assert real_obs.get("severity") == "CRITICAL"
    assert float(real_obs.get("discrepancy_score", 0.0)) > 0.0

    ann = bench_daemon.rpc("anneal", {"steps": 16}, timeout=30.0).get("result") or {}
    acc = float(ann.get("mala_acceptance_rate", 0.0))
    assert 0.30 <= acc <= 0.75, f"MALA acceptance rate outside [0.30, 0.75]: {ann}"
    _record_kpi("S08", "Active Sensing & MALA", "PASS", f"none=-32602, sev={real_obs.get('severity')}, mala_acc={acc:.4f}")


@pytest.mark.requires_encoder
def test_s09_sleep_durability_and_audit_chain(bench_daemon: _BenchDaemon) -> None:
    """S09: session/end(trigger_sleep=True) consolidates coherence, flushes telemetry, and preserves audit chain."""
    se = bench_daemon.rpc("session/end", {
        "session_id": "bench_s06",
        "turn_count": 10,
        "trigger_sleep": True,
    }, timeout=60.0).get("result") or {}
    assert se.get("status") == "ok"

    sleep_rows = [row for row in bench_daemon.read_metrics() if row.get("event") == "sleep"]
    assert sleep_rows, "Expected sleep telemetry row in metrics.jsonl"
    f_sleep = sleep_rows[-1].get("fields") or {}
    coh_before = float(f_sleep.get("coh_l0_l1_before", 0.0))
    coh_after = float(f_sleep.get("coh_l0_l1_after", 0.0))
    assert coh_after >= coh_before - 1e-6 or coh_after >= 0.70

    artifacts = list(bench_daemon.iso_atlas.glob("*.zst")) + list(bench_daemon.iso_atlas.glob("*.parquet")) + list(bench_daemon.iso_atlas.glob("*.db"))
    wal_files = list((bench_daemon.iso_atlas / "telemetry").rglob("*.arrows")) + list((bench_daemon.iso_atlas / "telemetry").rglob("*.parquet"))
    assert len(artifacts) >= 1 and len(wal_files) >= 1

    audit = bench_daemon.rpc("verify_audit_log", {"deep": True}).get("result") or {}
    assert audit.get("valid") is True
    _record_kpi("S09", "Sleep & Audit Chain", "PASS", f"coh={coh_before:.3f}->{coh_after:.3f}, audit_valid={audit.get('valid')}")


@pytest.mark.requires_encoder
def test_s10_sla_budget_quality_and_zero_errors(bench_daemon: _BenchDaemon) -> None:
    """S10: Warm recall p50 < 50 ms, Shannon entropy in [1.5, 4.5], Stiefel err < 1e-12, 0 [ERROR] logs."""
    warm_queries = [
        "GatewayCore routes traffic AuthService DbPrimary",
        "HubBridge routes ClusterR1 ClusterR2 connects",
        "CacheLayer MetricsCollector RateLimiter TlsTerminator GatewayCore",
        "AuthService DbPrimary ReplicaNode NvmeRaid storage",
        "GatewayCore AuthService HubBridge ClusterL1",
    ]
    latencies_ms: list[float] = []
    # V353-C1: S10 originally measured SLA using bench_sess_A records that leaked into
    # bench_s10_* sessions (stary kontrakt wycieku). Izolacja jest teraz twarda, wiec S10
    # seeduje WLASNE globalne fakty (jawnie globalne sa widoczne w kazdej sesji).
    _s10_global_seeds = [
        ("infra:gateway_core", "infra:auth_service", "routes_to", "GatewayCore routes traffic to AuthService over mTLS."),
        ("infra:auth_service", "infra:db_primary", "depends_on", "AuthService depends on DbPrimary for session verification."),
        ("infra:db_primary", "infra:nvme_raid", "hosted_on", "DbPrimary storage is hosted on NvmeRaid array."),
        ("infra:replica_node", "infra:db_primary", "replicates", "ReplicaNode replicates WAL stream from DbPrimary."),
        ("infra:hub_bridge", "infra:cluster_r1", "connects", "HubBridge connects ClusterR1 in rack topology."),
        ("infra:cluster_r1", "infra:cluster_r2", "peers", "ClusterR1 peers with ClusterR2 over mesh fabric."),
        ("infra:cache_layer", "infra:metrics_collector", "monitors", "CacheLayer monitors MetricsCollector for eviction stats."),
        ("infra:rate_limiter", "infra:tls_terminator", "guards", "RateLimiter guards TlsTerminator from burst traffic."),
    ]
    for key, tgt, rel, text in _s10_global_seeds:
        r = bench_daemon.rpc("remember", {
            "key": key, "value": text, "relation": rel, "target": tgt,
            "confidence": 0.95, "session_id": "global", "source_type": "user_fact",
        }).get("result") or {}
        assert r.get("persisted") is True
    # 1 warmup + 5 measured warm recalls
    bench_daemon.rpc("prefetch", {"query": warm_queries[0], "session_id": "bench_s10"})
    for idx, q in enumerate(warm_queries):
        t0 = time.perf_counter()
        res = bench_daemon.rpc("prefetch", {"query": q, "session_id": f"bench_s10_{idx}"}).get("result") or {}
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        assert res.get("status") == "ok"

    p50_ms = statistics.median(latencies_ms)
    assert p50_ms < 50.0, f"Recall p50={p50_ms:.2f}ms >= 50ms"

    recall_rows = bench_daemon.wait_for_recall_rows(
        lambda row: str(row.get("session_id", "")).startswith("bench_s10_")
        and int((row.get("fields") or {}).get("winners_cnt", 0) or 0) >= 3
    )
    assert recall_rows
    metrics_rows = bench_daemon.read_metrics()
    entropies = [float((r.get("fields") or {}).get("diag_shannon_entropy_bits", 0.0)) for r in recall_rows]
    assert all(1.5 <= h <= 4.5 for h in entropies), f"Shannon entropy out of [1.5, 4.5]: {entropies}"

    stiefel_errs = [
        float((r.get("state") or {}).get("stiefel_ortho_err", 0.0) or 0.0)
        for r in metrics_rows
    ]
    max_stiefel = max(stiefel_errs) if stiefel_errs else 0.0
    assert max_stiefel < 1e-12

    log_lines = bench_daemon.daemon_log.read_text(encoding="utf-8", errors="replace").splitlines()
    err_lines = [line for line in log_lines if "[ERROR]" in line]
    assert len(err_lines) == 0, f"Found [ERROR] entries in daemon.log: {err_lines[:3]}"

    _record_kpi(
        "S10",
        "SLA & Quality Gate",
        "PASS",
        f"p50={p50_ms:.2f}ms, H=[{min(entropies):.2f},{max(entropies):.2f}], stiefel={max_stiefel:.2e}, err=0",
    )

    print("\n" + "=" * 96)
    print(f"{'#':<4} | {'Scenariusz':<26} | {'Status':<6} | {'Kluczowe KPI'}")
    print("-" * 96)
    for sid, sname, status, kpi in KPI_ROWS:
        print(f"{sid:<4} | {sname:<26} | {status:<6} | {kpi}")
    print("=" * 96)
    assert len(KPI_ROWS) == 10 and all(r[2] == "PASS" for r in KPI_ROWS)


def test_mcts_step_free_energy_contract() -> None:
    """Port v266 (System-2 MCTS EFE): Expected Free Energy w natach na syntetycznej parze state/goal."""
    import numpy as np

    from atlas_memory.math.mcts import LatentMCTSPlanner

    planner = LatentMCTSPlanner()
    state = np.ones(32, dtype=np.float64)
    goal = np.zeros(32, dtype=np.float64)
    g_low = planner.compute_step_free_energy(state, goal, action_hazard=0.02, action_epistemic=0.05)
    g_high = planner.compute_step_free_energy(state, goal, action_hazard=0.40, action_epistemic=0.05)
    for key in ("pragmatic_risk", "hazard_cost", "epistemic_info_gain", "step_g"):
        assert key in g_low and key in g_high
    assert g_high["step_g"] > g_low["step_g"], "EFE nie rośnie z hazardem"
    assert g_high["hazard_cost"] > g_low["hazard_cost"], "bariera hazardu niemonotoniczna"
    # akcja epistemiczna obniża step_g (info gain wchodzi ujemnie)
    g_info = planner.compute_step_free_energy(state, goal, action_hazard=0.02, action_epistemic=0.60)
    assert g_info["step_g"] < g_low["step_g"], "informacyjność nie redukuje EFE"


def test_voc_allocation_monotonicity_contract() -> None:
    """Port v350 (VoC): budżet compute rośnie z niepewnością epistemiczną/kontradykcją."""
    from atlas_memory.math.inference import allocate_compute_voc

    base = dict(max_cpof_severity=0.02, is_causal_or_mod=False, u_contra_nats=0.0, u_alea_nats=0.0, base_token_budget=2048)
    low = allocate_compute_voc(decision_state="ADMIT", u_epist_nats=0.10, **base)
    high = allocate_compute_voc(decision_state="ADMIT", u_epist_nats=1.10, **base)
    assert high.expected_voc_nats > low.expected_voc_nats, "expected_voc niemonotoniczny w u_epist"
    assert high.mcts_simulations >= low.mcts_simulations >= 0
    esc = allocate_compute_voc(
        max_cpof_severity=0.02, is_causal_or_mod=False,
        decision_state="CONFLICT_ESCALATE", u_epist_nats=0.10,
        u_contra_nats=2.0, u_alea_nats=0.0, base_token_budget=2048,
    )
    assert esc.mcts_simulations > 0
    assert esc.skip_mcts is False, "CONFLICT_ESCALATE nie może iść fast-path"


def test_select_epistemic_decision_contract() -> None:
    """Port v350: kontrakt ADMIT/ABSTAIN_UNKNOWN/CONFLICT_ESCALATE na mapie ortogonalnych budżetów."""
    from atlas_memory.math.inference import select_epistemic_decision

    kw = dict(gate_threshold=0.55, u_epist_nats=0.20, u_contra_nats=0.0, conflict_count=0, has_discriminative_signal=True, pool_size=5)
    assert select_epistemic_decision(max_score=0.90, **kw)[0] == "ADMIT"
    assert select_epistemic_decision(max_score=0.40, **kw)[0] == "ABSTAIN_UNKNOWN"
    kw_contra = dict(kw, u_contra_nats=2.5)
    assert select_epistemic_decision(max_score=0.90, **kw_contra)[0] == "CONFLICT_ESCALATE"
    kw_conf = dict(kw, conflict_count=1)
    assert select_epistemic_decision(max_score=0.90, **kw_conf)[0] == "CONFLICT_ESCALATE"
    kw_empty = dict(kw, pool_size=0)
    assert select_epistemic_decision(max_score=0.90, **kw_empty)[0] == "ABSTAIN_UNKNOWN"


def test_jtms_cascade_invalidation_contract() -> None:
    """Port v258_synaptic: JTMS kaskada unieważnień na syntetycznym, 100% in-memory KV stub."""
    from types import SimpleNamespace

    from atlas_memory.substrate.belief_revision import propagate_jtms_invalidation

    class _FakeKV:
        def __init__(self) -> None:
            self.rows: dict[str, dict] = {}

        def put(self, key: str, value, confidence: float = 0.9, metadata: dict | None = None) -> None:
            self.rows[key] = {"value": value, "confidence": confidence, "metadata": metadata or {}}

        def get_all_sync(self, limit: int = 5000, offset: int = 0, paged: bool = True) -> dict:
            items = list(self.rows.items())[offset:offset + limit]
            return dict(items)

        def set_sync(self, key: str, value, confidence: float = 0.9, metadata: dict | None = None) -> None:
            self.put(key, value, confidence, metadata)

    kv = _FakeKV()
    kv.put("zx_scz_alpha", {"c": 1}, 0.9, {"source_type": "agent_inference"})
    kv.put("zx_scz_beta", {"c": 2}, 0.9, {"source_type": "agent_inference", "premises": ["zx_scz_alpha"]})
    kv.put("zx_scz_gamma", {"c": 3}, 0.9, {"source_type": "agent_inference", "premises": ["zx_scz_beta"]})
    kv.put("zx_scz_delta", {"c": 4}, 0.9, {"source_type": "agent_inference", "premises": ["zx_scz_nieobecny"]})
    write_path = SimpleNamespace(
        kv_store=kv,
        graph_store=None,
        hot_buffer=None,
        vector_store=None,
        apply_epistemic_update=lambda key, value, confidence, metadata, reason="belief_revision": kv.set_sync(key, value, confidence, metadata),
    )

    cascaded = propagate_jtms_invalidation(write_path, "zx_scz_alpha", max_cascade_depth=2)
    assert cascaded == ["zx_scz_beta", "zx_scz_gamma"], f"kaskada niepoprawna: {cascaded}"
    assert "zx_scz_delta" not in cascaded, "klucz bez premises pola Alpha nie może kasować"
    meta = kv.rows["zx_scz_beta"]["metadata"]
    assert meta.get("jtms_stale_premise") == "zx_scz_alpha", "brak adnotacji stale premise"
    assert float(kv.rows["zx_scz_beta"]["confidence"]) < 0.9, "confidence nie został zdyskontowany"
    # gęstość = limit głębokości: depth 1 tnie kaskadę po pierwszej warstwie
    kv2 = _FakeKV()
    kv2.put("a", {"v": 1}, 0.9, {"source_type": "agent_inference"})
    kv2.put("b", {"v": 2}, 0.9, {"source_type": "agent_inference", "premises": ["a"]})
    kv2.put("c", {"v": 3}, 0.9, {"source_type": "agent_inference", "premises": ["b"]})
    casc = propagate_jtms_invalidation(
        SimpleNamespace(
            kv_store=kv2,
            graph_store=None,
            hot_buffer=None,
            vector_store=None,
            apply_epistemic_update=lambda key, value, confidence, metadata, reason="belief_revision": kv2.set_sync(key, value, confidence, metadata),
        ),
        "a",
        max_cascade_depth=1,
    )
    assert casc == ["b"], f"limit głębokości 1 złamany: {casc}"
