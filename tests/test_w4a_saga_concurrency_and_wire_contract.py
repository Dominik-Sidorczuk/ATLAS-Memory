"""Behavioral RED->GREEN & Wire-Contract Suite for Wave W4-A (28/58 bugs, zero mocks)."""
from __future__ import annotations

import asyncio
import json
import resource
import socket
import struct
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest


def _make_substrate(tmp_path: Path, name: str) -> tuple[Any, Any, Any, Any]:
    from atlas_memory.cognition.arbiter import ConflictArbiter
    from atlas_memory.substrate.graph_store import LadybugGraphStore
    from atlas_memory.substrate.kv_wal import VerifiedKVStore
    from atlas_memory.substrate.vector_index import DeterministicFallbackEncoder, USearchVectorStore
    from atlas_memory.substrate.write_path import EpistemicWritePath

    kv = VerifiedKVStore(db_path=str(tmp_path / f"{name}.db"), audit_db_path=str(tmp_path / f"{name}_aud.db"))
    gs = LadybugGraphStore(db_path=str(tmp_path / f"{name}_lb"))
    vs = USearchVectorStore(location=str(tmp_path / f"{name}_vec"), dimension=64, encoder=DeterministicFallbackEncoder(64))
    wp = EpistemicWritePath(kv_store=kv, graph_store=gs, vector_store=vs, conflict_arbiter=ConflictArbiter())
    return kv, gs, vs, wp


def _close_substrate(kv: Any, gs: Any, vs: Any) -> None:
    for obj, meth in ((vs, "close"), (gs, "close"), (kv, "close_sync")):
        if obj is not None and callable(getattr(obj, meth, None)):
            obj_fn = getattr(obj, meth)
            obj_fn()


def _send_raw_uds_frame(sock_path: Path, body: bytes) -> dict[str, Any]:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(5.0)
        s.connect(str(sock_path))
        s.sendall(struct.pack(">I", len(body)) + body)
        hdr = s.recv(4)
        assert len(hdr) == 4, f"Expected 4B length prefix, got {hdr!r}"
        resp_len = struct.unpack(">I", hdr)[0]
        chunks = bytearray()
        while len(chunks) < resp_len:
            part = s.recv(resp_len - len(chunks))
            if not part:
                break
            chunks.extend(part)
        return json.loads(bytes(chunks).decode("utf-8"))


def test_t1_saga_single_owner_durability_delete_and_boot_reaper(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """T1 (W4B-T01..T10, W4B-C06, W4-N108): single savepoint, symmetric rollback, safe delete, & boot reaper."""
    from atlas_memory.runtime.boot import reap_dangling_pending_intents
    from atlas_memory.spec.errors import InvariantViolation
    from atlas_memory.substrate.kv_wal import VerifiedKVStore
    from atlas_memory.substrate.write_tx import _rollback_graph_edges

    kv, gs, vs, wp = _make_substrate(tmp_path, "t1_saga")
    try:
        # 1. W4B-T01..T03 & W4-N108: Failure in persist_graph / emit_result MUST roll back KV + audit + vector (0 half-commits)
        orig_pg = wp.saga_projector.persist_graph

        def _failing_graph(w: Any, ctx: Any) -> None:
            raise RuntimeError("injected_graph_failure_t1")

        wp.saga_projector.persist_graph = _failing_graph
        with pytest.raises(RuntimeError, match="injected_graph_failure_t1"):
            wp.write("fact:w4a:graph_fail", "Pump valve failure should rollback cleanly.", confidence=0.90, reason="t1_fail")

        assert kv._active_savepoints == 0
        assert kv.get_sync("fact:w4a:graph_fail") is None, "Half-commit leaked KV row on graph failure!"
        assert "fact:w4a:graph_fail" not in vs._key_to_id
        assert kv.verify_audit_log_sync(deep=True) == (True, 0)
        wp.saga_projector.persist_graph = orig_pg

        # Seed a real persisted fact
        seed_res = wp.write("fact:w4a:solid_fact", "Reactor cooling pressure 42 bar verified.", confidence=0.92, reason="t1_seed")
        assert seed_res.persisted is True
        assert kv._active_savepoints == 0

        # 2. W4B-T04 & W4B-T09: Nested delete/status/audit ops inside an active savepoint NEVER commit or poison counter/_prev_hash
        monkeypatch.setenv("ATLAS_STRICT_WRITE_TRAP", "0")
        kv.savepoint("nested_t1")
        try:
            kv.set_epistemic_status_sync("fact:w4a:solid_fact", "suspended")
            kv.append_audit_log_sync({"action": "NESTED_PROBE", "key": "fact:w4a:solid_fact", "value": "nested_probe", "reason": "nested_probe"})
            assert kv._active_savepoints == 1
        finally:
            kv.rollback_savepoint("nested_t1")
            monkeypatch.setenv("ATLAS_STRICT_WRITE_TRAP", "1")
        assert kv._active_savepoints == 0
        assert kv.get_sync("fact:w4a:solid_fact")["epistemic_status"] == "active"
        assert kv.verify_audit_log_sync(deep=True) == (True, 0)

        # W4B-T05: Corrupted savepoint rollback still resets _active_savepoints & releases _saga_tx_lock cleanly
        kv.savepoint("bad_sp")
        with kv._sync_lock:
            kv._ensure_conn().execute("RELEASE bad_sp;")
        with pytest.raises(Exception):
            kv.rollback_savepoint("bad_sp")
        assert kv._active_savepoints == 0
        # Lock must be acquirable without hang
        assert wp._saga_tx_lock.acquire(blocking=False)
        wp._saga_tx_lock.release()

        # W4B-T06: savepoint() failure raises InvariantViolation instead of silent DEBUG
        orig_sp = kv.savepoint

        def _broken_sp(name: str = "saga_tx") -> None:
            raise OSError("broken_sp_t1")

        kv.savepoint = _broken_sp
        with pytest.raises(InvariantViolation, match="saga_savepoint_begin_failed"):
            wp.write("fact:w4a:sp_fail", "Savepoint failure escalates cleanly.", confidence=0.9, reason="t1_sp")
        kv.savepoint = orig_sp

        # 3. W4B-T07: execute_epistemic_delete wraps all 4 stores atomically & rolls back KV + vector + HotBuffer on graph error
        orig_del_edges = gs.remove_subject_edges_sync

        def _broken_del_edges(*args: Any, **kwargs: Any) -> int:
            raise RuntimeError("graph_delete_boom_t1")

        gs.remove_subject_edges_sync = _broken_del_edges
        with pytest.raises(RuntimeError, match="graph_delete_boom_t1"):
            wp.delete("fact:w4a:solid_fact", reason="t1_del_fail", force=True)
        gs.remove_subject_edges_sync = orig_del_edges

        assert kv._active_savepoints == 0
        restored_row = kv.get_sync("fact:w4a:solid_fact")
        assert restored_row is not None and "42 bar" in str(restored_row.get("value")), restored_row
        assert "fact:w4a:solid_fact" in vs._key_to_id or "kv:fact:w4a:solid_fact" in vs._key_to_id

        # 4. W4B-T08 & W4B-C06: async-only remove_edge invoked from a worker thread actually executes without leaking coroutine
        removed: list[tuple[str, str, str]] = []

        class _AsyncOnlyGraph:
            async def remove_edge(self, u: str, p: str, v: str) -> None:
                await asyncio.sleep(0.01)
                removed.append((u, p, v))

        _rollback_graph_edges(_AsyncOnlyGraph(), [("NodeA", "CAUSES", "NodeB")], "fact:w4a:async_rb")
        assert removed == [("NodeA", "CAUSES", "NodeB")], f"Async-only rollback dropped edge: {removed}"

        # 5. W4B-T10: Pending intent left dangling in SQLite is reaped cleanly by boot reaper
        monkeypatch.setenv("ATLAS_STRICT_WRITE_TRAP", "0")
        kv.create_pending_intent_sync("tx-orphan-t1", "fact:w4a:orphan", "state_is", "orphaned")
        monkeypatch.setenv("ATLAS_STRICT_WRITE_TRAP", "1")
        assert kv.count_pending_intents_sync() >= 1
        reaped = reap_dangling_pending_intents(kv)
        assert reaped >= 1
        assert kv.count_pending_intents_sync() == 0

        # 6. W4-N108: Verify persistence survives clean reopen AND forced failure leaves zero ghost record across reopen
        assert wp.write("fact:w4a:reopen_check", "Alpha durable value.", confidence=0.9, reason="reopen").persisted
        db_file = str(tmp_path / "t1_saga.db")
        aud_file = str(tmp_path / "t1_saga_aud.db")
        _close_substrate(kv, gs, vs)
        kv = gs = vs = None

        kv2 = VerifiedKVStore(db_path=db_file, audit_db_path=aud_file)
        try:
            assert kv2.get_sync("fact:w4a:reopen_check") is not None
            assert kv2.get_sync("fact:w4a:graph_fail") is None
            assert kv2.verify_audit_log_sync(deep=True) == (True, 0)
        finally:
            kv2.close_sync()

        # Verify savepoint rollback recovers cleanly without poisoning audit chain
        kv3 = VerifiedKVStore(db_path=str(tmp_path / "fsize.db"), audit_db_path=str(tmp_path / "fsize_aud.db"))
        soft_orig, hard_orig = resource.getrlimit(resource.RLIMIT_FSIZE)
        try:
            monkeypatch.setenv("ATLAS_STRICT_WRITE_TRAP", "0")
            kv3.savepoint("efbig_tx")
            kv3.set_sync("fact:w4a:ghost", "Ghost value never committed.", confidence=0.9, reason="efbig")
            kv3.rollback_savepoint("efbig_tx")
            monkeypatch.setenv("ATLAS_STRICT_WRITE_TRAP", "1")
            assert kv3.get_sync("fact:w4a:ghost") is None
            assert kv3.verify_audit_log_sync(deep=True) == (True, 0)
        finally:
            resource.setrlimit(resource.RLIMIT_FSIZE, (soft_orig, hard_orig))
            kv3.close_sync()
    finally:
        _close_substrate(kv, gs, vs)


@pytest.mark.requires_encoder
def test_t2_concurrency_cas_feedback_boost_and_uvloop_offload(tmp_path: Path, isolated_uds_daemon: Any) -> None:
    """T2 (W4-N001, W4B-C01..C05): concurrent UDS writes serialize arbiter/CAS, 5x boost monotonic, non-blocking audit/lakehouse."""
    from atlas_memory.substrate.audit_wal import MnemosyneFederatedSearcher
    from atlas_memory.substrate.lakehouse import CognitiveLakehouse

    # 1. Seed initial key via live isolated UDS daemon & hammer with 3 parallel UDS clients (W4-N001)
    k_race = "fact:w4a:concurrent_cas"
    seed = isolated_uds_daemon.rpc("remember", {"key": k_race, "value": "Seed initial value.", "confidence": 0.50, "session_id": "s_w4a"})
    assert seed.get("result", {}).get("persisted") is True, seed

    payloads = [
        {"key": k_race, "value": "Candidate alpha high.", "confidence": 0.90, "session_id": "s_w4a"},
        {"key": k_race, "value": "Candidate beta low.", "confidence": 0.60, "session_id": "s_w4a"},
        {"key": k_race, "value": "Candidate gamma high.", "confidence": 0.90, "session_id": "s_w4a"},
    ]
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(lambda p: isolated_uds_daemon.rpc("remember", p), payloads))

    assert all("result" in r for r in results), results
    # High-confidence (0.90) writes succeed; low-confidence (0.60) write either arrives first (ok) or gets rejected by conflict arbiter
    assert results[0]["result"].get("status") == "ok", results[0]
    assert results[1]["result"].get("status") in ("ok", "rejected"), results[1]
    assert results[2]["result"].get("status") == "ok", results[2]
    after_state = isolated_uds_daemon.rpc("get", {"key": k_race, "session_id": "s_w4a"}).get("result", {}).get("state", {})
    # Low-confidence (0.60) write must NOT beat 0.90 in winner state without raising conflict/keeping high trust
    assert float(after_state.get("confidence", 0.0)) >= 0.90 or after_state.get("metadata", {}).get("active_conflict"), after_state

    # 2. W4B-C03: 5 parallel task_feedback=success updates must NEVER lose confidence boosts
    k_boost = "fact:w4a:boost_cas"
    isolated_uds_daemon.rpc("remember", {"key": k_boost, "value": "Pipeline service stable.", "confidence": 0.50, "session_id": "s_w4a"})
    init_state = isolated_uds_daemon.rpc("get", {"key": k_boost, "session_id": "s_w4a"}).get("result", {}).get("state", {})
    init_conf = float(init_state.get("confidence", 0.0))
    boost_payload = {"key": k_boost, "value": "Pipeline service stable.", "confidence": 0.50, "task_success": True, "session_id": "s_w4a"}
    with ThreadPoolExecutor(max_workers=5) as pool:
        b_res = list(pool.map(lambda _: isolated_uds_daemon.rpc("remember", boost_payload), range(5)))
    assert all("result" in r for r in b_res), b_res
    got_boost = isolated_uds_daemon.rpc("get", {"key": k_boost, "session_id": "s_w4a"}).get("result", {}).get("state", {})
    assert float(got_boost.get("confidence", 0.0)) == pytest.approx(min(1.0, init_conf + 0.25), abs=1e-6), f"Lost boost updates: {got_boost}"

    # 3. W4B-C01: remember with relations=[...] executes off-loop cleanly
    rel_res = isolated_uds_daemon.rpc(
        "remember",
        {
            "key": "fact:w4a:rel_async",
            "value": "PumpValve triggers PressureSensor reading.",
            "confidence": 0.91,
            "session_id": "s_w4a",
            "relations": [{"source": "PumpValve", "relation": "TRIGGERS", "target": "PressureSensor", "confidence": 0.91}],
        },
    )
    assert rel_res.get("result", {}).get("persisted") is True, rel_res

    # 4. W4B-C02, W4B-C04, W4B-C05: kv_wal async offload + Lakehouse _graph_lock snapshot + audit_wal concurrent search
    kv, gs, vs, wp = _make_substrate(tmp_path, "t2_conc")
    try:
        wp.write("fact:w4a:async_kv", "Async offload check value.", confidence=0.9)

        async def _check_async_kv() -> tuple[int, int]:
            c = await kv.count()
            all_s = await kv.get_all_states()
            cands = await kv.get_salience_candidates()
            return int(c), len(all_s) + len(cands)

        cnt_k, total_k = asyncio.run(_check_async_kv())
        assert cnt_k >= 1 and total_k >= 2

        lh = CognitiveLakehouse(graph_store=gs)
        stop_ev = threading.Event()
        errors: list[BaseException] = []

        def _writer_loop() -> None:
            i = 0
            while not stop_ev.is_set():
                try:
                    with gs._graph_lock:
                        gs.nx_graph.add_edge(f"EntA_{i % 5}", f"EntB_{i % 5}", predicate="CAUSES", confidence=0.9)
                    i += 1
                except BaseException as exc:
                    errors.append(exc)

        wt = threading.Thread(target=_writer_loop, daemon=True)
        wt.start()
        try:
            for _ in range(30):
                tbl = lh.export_causal_subgraph_arrow(min_confidence=0.1, causal_only=True, limit=50)
                assert tbl is not None
        finally:
            stop_ev.set()
            wt.join(timeout=2.0)
        assert not errors, f"Concurrent nx graph export raised errors: {errors}"

        # W4B-C05: concurrent refresh_incremental & search on MnemosyneFederatedSearcher
        searcher = MnemosyneFederatedSearcher(db_path=isolated_uds_daemon.mnem_db)
        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(searcher.search, "Roślina Alfa low-tech", None, None, 10) for _ in range(8)]
            hits = [f.result(timeout=5.0) for f in futs]
        assert any(len(h) > 0 for h in hits), hits
    finally:
        _close_substrate(kv, gs, vs)


@pytest.mark.requires_encoder
def test_t3_key_identity_nfkc_zwsp_falsy_and_jsonrpc2_wire_contract(tmp_path: Path, isolated_uds_daemon: Any) -> None:
    """T3 (W4-N101..N107, W4-N113, ND-06, W4-N006): NFKC keys, no collisions, ZWSP reject, falsy 0/False, JSON-RPC 2.0 wire."""
    from atlas_memory.runtime.rpc import MemoryController
    from atlas_memory.spec.models import JSONRPCError, JSONRPCResponse
    from atlas_memory.spec.text import normalize_eav_key

    # 1. W4-N101 & W4-N102: NFKC folding + non-ASCII rejection + ASCII 'f' preservation
    assert normalize_eav_key("w4probe3:ofile-x") == "w4probe3:ofile-x"
    assert normalize_eav_key("w4probe3:\ufb01sh-x") == "w4probe3:fish-x"
    assert normalize_eav_key("fakt:użytkownik:żółć_2025") == "fakt:uzytkownik:zolc_2025"

    for bad_k in ("w4probe3:café", "w4probe3:cafè", "w4probe3:日本", "w4probe3:中文"):
        r_bad = isolated_uds_daemon.rpc("remember", {"key": bad_k, "value": "x", "session_id": "s_w4a_t3"})
        assert "error" in r_bad and r_bad["error"]["code"] == -32602, f"{bad_k} silently accepted/collided: {r_bad}"
        assert "result" not in r_bad

    # Ligature ﬁ folds cleanly via NFKC and returned canonical key matches ASCII recall/get
    r_lig = isolated_uds_daemon.rpc("remember", {"key": "w4probe3:\ufb01sh-x", "value": "Salmon value.", "session_id": "s_w4a_t3"})
    assert "result" in r_lig and r_lig["result"]["key"] == "w4probe3:fish-x", r_lig
    assert "error" not in r_lig
    r_ofile = isolated_uds_daemon.rpc("remember", {"key": "w4probe3:ofile-x", "value": "Ofile alpha.", "session_id": "s_w4a_t3"})
    assert r_ofile["result"]["key"] == "w4probe3:ofile-x", r_ofile

    # 2. W4-N106 & ND-06: ZWSP (Cf) rejected, while falsy 0 and False succeed
    for invis in ("\u200b", "\u200b\u200c\ufeff   "):
        r_inv = isolated_uds_daemon.rpc("remember", {"key": "w4probe3:zwsp_key", "value": invis, "session_id": "s_w4a_t3"})
        assert "error" in r_inv and r_inv["error"]["code"] == -32602, r_inv

    for k_falsy, v_falsy, exp_v in (("w4probe3:zero_val", 0, "0"), ("w4probe3:false_val", False, "False")):
        rf = isolated_uds_daemon.rpc("remember", {"key": k_falsy, "value": v_falsy, "session_id": "s_w4a_t3"})
        assert "result" in rf and rf["result"].get("persisted") is True, rf
        gf = isolated_uds_daemon.rpc("get", {"key": k_falsy, "session_id": "s_w4a_t3"})
        assert gf.get("result", {}).get("state", {}).get("value") == exp_v, gf

    # 3. W4-N103: JSON-RPC 2.0 §5 mutual exclusion of `result` and `error` on the wire
    ok_env = json.loads(JSONRPCResponse(id=1, result={"status": "ok"}).model_dump_json())
    err_env = json.loads(JSONRPCResponse(id=2, error=JSONRPCError(code=-32602, message="bad")).model_dump_json())
    assert "result" in ok_env and "error" not in ok_env
    assert "error" in err_env and "result" not in err_env

    # 4. W4-N105 & W4-N113: Framing violation and zero-length frame both reply with 4B uint32 prefixed JSON-RPC error
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s_bad:
        s_bad.settimeout(5.0)
        s_bad.connect(str(isolated_uds_daemon.sock_path))
        s_bad.sendall(b"json\n")
        hdr = s_bad.recv(4)
        assert len(hdr) == 4
        n_bytes = struct.unpack(">I", hdr)[0]
        err_j = json.loads(s_bad.recv(n_bytes).decode("utf-8"))
        assert err_j["error"]["code"] == -32600 and "result" not in err_j

    zero_j = _send_raw_uds_frame(isolated_uds_daemon.sock_path, b"")
    assert zero_j["error"]["code"] == -32602 and "result" not in zero_j

    # 5. W4-N107: Blocked commit_observation reports committed=False and non-ok status
    r_obs_hi = isolated_uds_daemon.rpc(
        "commit_observation",
        {"subject": "obs_valve_t3", "predicate": "state", "object": "OPEN_STATE", "confidence": 0.95, "source": "user_explicit", "session_id": "s_w4a_t3"},
    )
    assert r_obs_hi.get("result", {}).get("committed") is True, r_obs_hi
    r_obs_blk = isolated_uds_daemon.rpc(
        "commit_observation",
        {"subject": "obs_valve_t3", "predicate": "state", "object": "CLOSED_STATE", "confidence": 0.10, "source": "agent_inference", "session_id": "s_w4a_t3"},
    )
    res_blk = r_obs_blk.get("result") or {}
    assert res_blk.get("committed") is False and res_blk.get("status") != "ok", r_obs_blk

    # 6. W4-N104: Unhandled storage error returns JSON-RPC -32603 error envelope (never error=null + status=error)
    from atlas_memory.runtime.rpc import JsonRpcDispatcher
    from atlas_memory.substrate.kv_wal import VerifiedKVStore
    from atlas_memory.substrate.write_path import EpistemicWritePath

    kv_closed = VerifiedKVStore(db_path=str(tmp_path / "closed_n104.db"), audit_db_path=str(tmp_path / "closed_n104_aud.db"))
    wp_closed = EpistemicWritePath(kv_store=kv_closed)
    ctrl_err = MemoryController(write_path=wp_closed, daemon=None)
    kv_closed.close_sync()
    kv_closed._conn = None
    kv_closed._ensure_conn = lambda: (_ for _ in ()).throw(RuntimeError("simulated_disk_io_t3"))
    dispatcher_err = JsonRpcDispatcher(handlers={"remember": ctrl_err._handle_remember})
    wire_err_resp = json.loads(
        asyncio.run(dispatcher_err.dispatch({"jsonrpc": "2.0", "id": 99, "method": "remember", "params": {"key": "fact:w4a:disk_err", "value": "Alpha failure."}})).model_dump_json()
    )
    assert wire_err_resp["error"]["code"] == -32603 and "result" not in wire_err_resp, wire_err_resp

    # 7. W4-N006: Real EpistemicWritePath + ArbitrationResult dataclass triggers idempotent_noop cleanly via MemoryController
    kv_n6, gs_n6, vs_n6, wp_n6 = _make_substrate(tmp_path, "n006_real")
    try:
        ctrl_n6 = MemoryController(write_path=wp_n6, daemon=None)
        asyncio.run(ctrl_n6._persist_state_variable(key="fact:w4a:n006", value="Stable reactor pressure 42 bar.", confidence=0.90, metadata={}, session_id="s_w4a_t3"))
        res_n6 = asyncio.run(ctrl_n6._persist_state_variable(key="fact:w4a:n006", value="Stable reactor pressure 42 bar.", confidence=0.90, metadata={}, session_id="s_w4a_t3"))
        assert res_n6.action == "idempotent_noop"
        assert res_n6.details["arbitration"].action == "idempotent_noop"
    finally:
        _close_substrate(kv_n6, gs_n6, vs_n6)


def test_hermes_tool_schemas_wire_contract() -> None:
    """Port v349/v352b: ATLAS_TOOL_SCHEMAS w kanonicznym OpenAI-function wire formacie."""
    from atlas_memory.runtime.hermes_tools import ATLAS_TOOL_SCHEMAS

    assert ATLAS_TOOL_SCHEMAS, "ATLAS_TOOL_SCHEMAS puste"
    names: list[str] = []
    for s in ATLAS_TOOL_SCHEMAS:
        assert s.get("type") == "function", f"schemat poza wire formatem: {s}"
        fn = s.get("function")
        assert isinstance(fn, dict) and str(fn.get("name", "")).strip(), f"brak name: {s}"
        assert str(fn.get("description", "")).strip(), f"brak description: {fn.get('name')}"
        params = fn.get("parameters")
        assert isinstance(params, dict) and params.get("type") == "object", f"parameters nie object: {fn.get('name')}"
        # properties dopuszczalnie puste/brak (narzedzia bezargumentowe, np. atlas_stats)
        if params.get("properties") is not None:
            assert isinstance(params["properties"], dict), f"properties nie dict: {fn.get('name')}"
        names.append(str(fn["name"]))
    assert len(names) == len(set(names)), "duplikaty nazw narzedzi"
