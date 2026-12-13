"""V351-PACK3: Zero-mock RED->GREEN gate for AF_UNIX #1, query_graph #6, what_if #7, memory_map determinism & NREM/NOTEARS bounds."""
from __future__ import annotations

import asyncio
import json
import os
import signal
import socket
import struct
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pytest
from conftest import atlas_test_models_dir

# CANONICAL_SLOW (konsolidacja 2026-12-03): ciężki kontrakt e2e — poza domyślnym `pixi run test`.
pytestmark = pytest.mark.slow

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))


def _uds_rpc(sock_path: Path, method: str, params: dict[str, Any] | None = None, timeout: float = 25.0) -> dict[str, Any]:
    req = {"jsonrpc": "2.0", "id": int(time.monotonic() * 1e6) % 1_000_000, "method": method, "params": params or {}}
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


class _Pack3IsoDaemon:
    """Isolated AtlasDaemon using short /tmp/atlas-v351-*.sock even under >100B TMPDIR."""

    def __init__(self, tmp_path: Path, *, sock_path: Path | None = None) -> None:
        self.tmp_path = tmp_path
        self.iso_home = tmp_path / "home"
        self.iso_hermes = self.iso_home / ".hermes"
        self.iso_atlas = self.iso_hermes / "atlas"
        self.iso_mnem = self.iso_hermes / "mnemosyne" / "data"
        self.iso_atlas.mkdir(parents=True, exist_ok=True)
        self.iso_mnem.mkdir(parents=True, exist_ok=True)

        real_models = atlas_test_models_dir()
        if real_models.exists() and not (self.iso_atlas / "models").exists():
            (self.iso_atlas / "models").symlink_to(real_models)

        self.sock_path = sock_path or Path(f"/tmp/atlas-v351-{uuid.uuid4().hex[:8]}.sock")
        self.pid_path = tmp_path / "atlas.pid"
        self.metrics_path = self.iso_atlas / "metrics.jsonl"
        self.daemon_log = self.iso_atlas / "daemon.log"

        env = os.environ.copy()
        for leaky in (
            "ATLAS_DIR", "ATLAS_DATA_DIR", "ATLAS_DB_PATH", "ATLAS_AUDIT_DIR",
            "ATLAS_AUDIT_PATH", "ATLAS_METRICS_DIR", "ATLAS_LOCK_PATH", "ATLAS_VECTOR_PATH",
        ):
            env.pop(leaky, None)
        _pp = [str(_REPO_ROOT / "src"), str(_REPO_ROOT)]
        if env.get("PYTHONPATH"):
            _pp.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(_pp)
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
        raise TimeoutError(f"Pack3 isolated daemon not ready at {self.sock_path}")

    def stop(self, grace: float = 6.0) -> None:
        proc = self.proc
        if proc is not None and proc.poll() is None:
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
        resp = _uds_rpc(self.sock_path, method, params or {}, timeout=timeout)
        assert resp.get("error") is None, f"RPC {method} error: {resp}"
        res = resp.get("result")
        assert isinstance(res, dict), f"RPC {method} missing dict result: {resp}"
        return res


@pytest.fixture()
def pack3_daemon(tmp_path: Path, request: pytest.FixtureRequest) -> Iterator[_Pack3IsoDaemon]:
    request.getfixturevalue("_v330_prod_isolation_barrier")
    daemon = _Pack3IsoDaemon(tmp_path)
    daemon.spawn()
    try:
        yield daemon
    finally:
        daemon.stop()


def test_t1_short_af_unix_socket_helper_long_tmpdir(tmp_path: Path, request: pytest.FixtureRequest) -> None:
    """T1 (#1): make_short_uds_socket_path generates <90B /tmp/atlas-iso-*.sock even with >100B tmp_path & daemon boots."""
    request.getfixturevalue("_v330_prod_isolation_barrier")
    import conftest as tests_conftest

    make_short = getattr(tests_conftest, "make_short_uds_socket_path", None)
    assert callable(make_short), "tests/conftest.py must expose make_short_uds_socket_path()"

    long_dir = tmp_path / ("very_long_nested_directory_" * 5)
    long_dir.mkdir(parents=True, exist_ok=True)
    assert len(str(long_dir).encode("utf-8")) > 104

    sock_path = make_short()
    try:
        assert sock_path.parent == Path("/tmp")
        assert sock_path.name.startswith("atlas-iso-") and sock_path.name.endswith(".sock")
        assert len(str(sock_path).encode("utf-8")) < 90

        d = _Pack3IsoDaemon(long_dir, sock_path=sock_path)
        d.spawn()
        try:
            assert d.rpc("ping", {}).get("status") == "ok"
        finally:
            d.stop()
    finally:
        sock_path.unlink(missing_ok=True)


def test_t2_query_graph_live_rpc_cypher_and_entity(pack3_daemon: _Pack3IsoDaemon) -> None:
    """T2 (#6): live query_graph returns real nodes/edges for Cypher queries and entity lookups (never no_graph_connection_or_empty_query)."""
    pack3_daemon.rpc(
        "commit_observation",
        {"subject": "v351_gateway_alpha", "predicate": "depends_on", "object": "v351_redis_cluster", "confidence": 0.92},
    )
    pack3_daemon.rpc(
        "remember",
        {
            "key": "fact:v351_graph_probe",
            "value": "v351_gateway_alpha routes telemetry toward v351_clickhouse_sink cleanly.",
            "confidence": 0.90,
            "session_id": "v351_t2",
        },
    )

    cypher_res = pack3_daemon.rpc(
        "query_graph",
        {"query": "MATCH (a:Entity)-[r:RELATION]->(b:Entity) RETURN a.name, r.predicate, b.name LIMIT 10"},
    )
    print(f"[T2 cypher_res] {cypher_res}")
    assert cypher_res.get("error") != "no_graph_connection_or_empty_query"
    assert cypher_res.get("status") == "ok"
    assert int(cypher_res.get("count") or 0) > 0, f"Expected Cypher results > 0, got {cypher_res}"

    entity_res = pack3_daemon.rpc("query_graph", {"entity": "v351_gateway_alpha"})
    print(f"[T2 entity_res] {entity_res}")
    assert entity_res.get("error") != "no_graph_connection_or_empty_query"
    assert entity_res.get("status") == "ok"
    assert int(entity_res.get("count") or 0) > 0, f"Expected entity lookup results > 0, got {entity_res}"


def test_t3_what_if_distinguishes_zero_action_paths_vs_global_cpof(pack3_daemon: _Pack3IsoDaemon) -> None:
    """T3 (#7): what_if on isolated entity with paths=0 cleanly separates no_action_paths_for_entity from global CPoF > 0."""
    art_edges = [
        ("v351_west_a", "routes_through", "v351_bridge_hub"),
        ("v351_west_b", "routes_through", "v351_bridge_hub"),
        ("v351_bridge_hub", "controls", "v351_vault_1"),
        ("v351_bridge_hub", "controls", "v351_vault_2"),
        ("v351_bridge_hub", "controls", "v351_vault_3"),
        ("v351_vault_1", "feeds", "v351_vault_4"),
    ]
    for idx, (s, p, o) in enumerate(art_edges):
        pack3_daemon.rpc("commit_observation", {"subject": s, "predicate": p, "object": o, "confidence": 0.90, "session_id": f"v351_t3_{idx}"})

    # Separate isolated scalar entity added in graph with 0 out-edges and 0 upstream articulation bottleneck
    pack3_daemon.rpc(
        "remember",
        {"key": "fact:v351_scalar_host", "value": "isolatedleaf", "confidence": 0.95, "session_id": "v351_t3_leaf"},
    )

    # Compute global articulation bottleneck CPoF first
    wi_global = pack3_daemon.rpc("what_if", {"entity": "v351_west_a", "action": "restart_service", "depth": 3})
    assert float(wi_global.get("cpof_severity") or 0.0) > 0.15

    # Now query what_if on leaf with 0 outgoing paths
    wi_leaf = pack3_daemon.rpc("what_if", {"entity": "isolatedleaf", "action": "restart_service", "depth": 2})
    print(f"[T3 wi_leaf] {wi_leaf}")
    assert int(wi_leaf.get("paths_count", -1)) == 0
    assert wi_leaf.get("action_paths_status") == "no_action_paths_for_entity"
    assert int(wi_leaf.get("global_cpof_count", 0)) > int(wi_leaf.get("local_cpof_count", -1))
    assert float(wi_leaf.get("global_cpof_severity", 0.0)) > float(wi_leaf.get("local_cpof_severity", 1.0))

    # Query what_if on nonexistent entity -> explicit zero local CPoF vs positive global CPoF
    wi_ghost = pack3_daemon.rpc("what_if", {"entity": "nonexistent_orphan_999", "action": "restart_service", "depth": 2})
    print(f"[T3 wi_ghost] {wi_ghost}")
    assert int(wi_ghost.get("paths_count", -1)) == 0
    assert wi_ghost.get("action_paths_status") == "entity_not_found"
    assert int(wi_ghost.get("local_cpof_count", -1)) == 0
    assert float(wi_ghost.get("local_cpof_severity", -1.0)) == 0.0
    assert int(wi_ghost.get("global_cpof_count", 0)) > 0
    assert float(wi_ghost.get("global_cpof_severity", 0.0)) > 0.0


def test_t4_memory_map_deterministic_vectors_and_ladybug_ro(tmp_path: Path) -> None:
    """T4 (§M.4): load_us_vectors_or_fallback is bit-exact across PYTHONHASHSEED and load_ladybug_edges_readonly reads real LadybugDB."""
    rows = [
        {"key": "fact:alpha", "text": "Roślina Alfa rośnie w zbiorniku Beta low-tech bez CO2"},
        {"key": "fact:beta", "text": "Brama sieciowa Gamma routing VLAN 10 firewall"},
    ]
    script = (
        "import json, sys; sys.path.insert(0, 'scripts'); "
        "from atlas_ds.memory_map import load_us_vectors_or_fallback; "
        f"X, mode = load_us_vectors_or_fallback({rows!r}); "
        "print(json.dumps({'mode': mode, 'x': X.tolist()}))"
    )
    out1 = json.loads(
        subprocess.check_output(
            [sys.executable, "-c", script],
            cwd=str(_REPO_ROOT),
            env={**os.environ, "PYTHONHASHSEED": "1"},
            text=True,
        )
    )
    out2 = json.loads(
        subprocess.check_output(
            [sys.executable, "-c", script],
            cwd=str(_REPO_ROOT),
            env={**os.environ, "PYTHONHASHSEED": "999"},
            text=True,
        )
    )
    x1 = np.array(out1["x"], dtype=np.float32)
    x2 = np.array(out2["x"], dtype=np.float32)
    assert np.array_equal(x1, x2), f"Vector fallback depends on PYTHONHASHSEED! max_diff={np.max(np.abs(x1 - x2))}"

    from atlas_ds.memory_map import load_ladybug_edges_readonly

    from atlas_memory.spec.bus import CausalEdge
    from atlas_memory.substrate.graph_store import LadybugGraphStore

    lb_dir = tmp_path / "ladybug_ro_db"
    gs = LadybugGraphStore(db_path=str(lb_dir))
    gs.commit_relations_batch_sync([CausalEdge(source="alpha_node_v351", predicate="depends_on", target="beta_node_v351", weight=0.91)])
    gs.close()

    edges = load_ladybug_edges_readonly(lb_dir, {"alpha_node_v351"})
    print(f"[T4 ladybug RO edges] {edges}")
    assert ("alpha_node_v351", "depends_on", "beta_node_v351") in edges


def test_t5_nrem_and_notears_bounded_budget(tmp_path: Path) -> None:
    """T5: NREM candidate scan and NOTEARS discovery operate inside bounded O(1) windows under 400ms."""
    from atlas_memory.cognition.sleep_pipeline import MemoryAuditor
    from atlas_memory.math.causal_discovery import InterventionalCausalDiscoveryEngine
    from atlas_memory.math.optimization import SalienceDecayEngine
    from atlas_memory.substrate.graph_store import LadybugGraphStore
    from atlas_memory.substrate.kv_wal import VerifiedKVStore
    from atlas_memory.substrate.vector_index import USearchVectorStore

    rng = np.random.default_rng(42)
    mat_large = rng.standard_normal((2000, 12)).astype(np.float32)
    names = [f"v351_ent_{i}" for i in range(12)]
    disc = InterventionalCausalDiscoveryEngine()

    t0 = time.perf_counter()
    _edges, _h = disc.discover_causal_dag(
        mat_large,
        names,
        require_grounded_entities=False,
        budget_ms=400.0,
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    print(f"[T5 NOTEARS 2000 rows] samples={disc.last_diag.get('samples')} dt={dt_ms:.1f} ms")
    assert int(disc.last_diag.get("samples") or 0) <= 256
    assert dt_ms < 390.0

    # NREM bounded candidate window check
    kv = VerifiedKVStore(db_path=str(tmp_path / "t5_nrem.db"))
    gs = LadybugGraphStore(db_path=":memory:")
    vs = USearchVectorStore(collection_name="t5", location=":memory:", dimension=32, encoder=None)
    try:
        for i in range(320):
            kv.set_sync(f"fact:nrem_scale_{i}", f"Scaled NREM item {i}", confidence=0.85, metadata={"source_type": "user_fact"})
        auditor = MemoryAuditor(gs, kv, vs, decay_engine=SalienceDecayEngine())
        stats = asyncio.run(auditor.run_sleep_cycle_consolidation())
        print(f"[T5 NREM] records_analyzed={stats.records_analyzed} duration_ms={stats.duration_ms:.1f}")
        assert stats.records_analyzed <= 256, f"NREM scanned unbounded candidates: {stats.records_analyzed}"
    finally:
        kv.close_sync()
        gs.close()
