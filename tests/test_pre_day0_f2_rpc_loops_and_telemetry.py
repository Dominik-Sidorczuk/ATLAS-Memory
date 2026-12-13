"""Cycle F2 RED/GREEN E2E suite (1 isolated daemon in tmp_path, 0 mocks):
- F2-T1: Live external-truth join_asof calibration via RPC recall -> record_action_outcome -> sleep + vectorized read_calibration_pairs().
- F2-T2: ops_sleep emission and get_stats()['sleep_cycles_completed'] parity before and after daemon restart.
- F2-T3: RPC remember(premises=[...]) -> supersede P -> JTMS cascade NEEDS_REVERIFICATION on dependent Q.
- F2-T4: Conflict detection in recall for RPC-remembered facts (:note slot & attribute collision) + strict negative control.
"""
from __future__ import annotations

import inspect
import time
from typing import Any

import pytest

from atlas_memory.substrate.lakehouse import CognitiveLakehouse
from atlas_memory.telemetry.pipeline import TelemetryEngine

pytestmark = pytest.mark.requires_encoder


def _rpc_ok(handle: Any, method: str, params: dict[str, Any] | None = None, timeout: float = 30.0) -> dict[str, Any]:
    raw = handle.rpc(method, params or {}, timeout=timeout)
    assert "error" not in raw or raw["error"] is None, f"RPC {method} returned error: {raw}"
    return dict(raw.get("result") or {})


def test_f2_t1_live_external_truth_calibration_and_vectorized_pipeline(isolated_uds_daemon: Any) -> None:
    """F2-T1: recall -> record_action_outcome(True/False) -> trigger_sleep_consolidation pairs external truth + numpy dedupe."""
    src = inspect.getsource(TelemetryEngine.read_calibration_pairs)
    assert "to_pylist" not in src, "TelemetryEngine.read_calibration_pairs must use vectorized numpy/pyarrow dedupe, not to_pylist()"

    sess = "sess_f2_calib_live"
    rem = _rpc_ok(
        isolated_uds_daemon,
        "remember",
        {
            "key": "fact:f2:calib_bgp_gw",
            "value": "Gateway calib-bgp-f2 uses AS65001 peer 10.99.0.1 on vlan42.",
            "confidence": 0.92,
            "session_id": sess,
        },
    )
    assert rem.get("status") == "ok" and rem.get("persisted")

    for i in range(6):
        rec = _rpc_ok(
            isolated_uds_daemon,
            "recall",
            {
                "query": f"Gateway calib-bgp-f2 AS65001 vlan42 step {i}",
                "session_id": sess,
                "force": True,
                "limit": 4,
            },
        )
        assert rec.get("status") == "ok", rec
        time.sleep(0.01)
        ack = _rpc_ok(
            isolated_uds_daemon,
            "record_action_outcome",
            {
                "plan_id": "",
                "action": "verify_bgp_peer",
                "observed_outcome": "peer established" if (i % 2 == 0) else "timeout waiting peer",
                "success": bool(i % 2 == 0),
                "session_id": sess,
            },
        )
        assert "action" in ack, ack

    slp = _rpc_ok(
        isolated_uds_daemon,
        "trigger_sleep_consolidation",
        {"session_id": sess, "min_calib_samples": 4},
        timeout=60.0,
    )
    assert slp.get("status") == "ok", slp

    truth_map = CognitiveLakehouse(base_dir=isolated_uds_daemon.iso_atlas).extract_external_truth_map()
    assert len(truth_map) > 0, "extract_external_truth_map() returned 0 paired rows after 6 recall->outcome pairs"

    cal = slp.get("calibration") or {}
    assert int(cal.get("n_samples", 0) or 0) > 0, f"Sleep calibration refit saw n_samples=0: {cal}"
    assert cal.get("status") != "noop_no_external_ground_truth", cal


def test_f2_t3_rpc_supersede_jtms_cascade_with_premises(isolated_uds_daemon: Any) -> None:
    """F2-T3: RPC remember(premises=[P]) -> overwrite P -> Q enters NEEDS_REVERIFICATION with lowered confidence."""
    sess = "sess_f2_jtms"
    p_res = _rpc_ok(
        isolated_uds_daemon,
        "remember",
        {
            "key": "fact:f2:db_engine",
            "value": "postgres-alpha",
            "confidence": 0.85,
            "session_id": sess,
        },
    )
    assert p_res.get("persisted")

    q_res = _rpc_ok(
        isolated_uds_daemon,
        "remember",
        {
            "key": "fact:f2:app_cfg",
            "value": "uses postgres-alpha",
            "premises": ["fact:f2:db_engine:note"],
            "confidence": 0.90,
            "session_id": sess,
        },
    )
    assert q_res.get("persisted")

    sup_res = _rpc_ok(
        isolated_uds_daemon,
        "remember",
        {
            "key": "fact:f2:db_engine",
            "value": "postgres-beta",
            "supersedes": "fact:f2:db_engine",
            "confidence": 0.95,
            "session_id": sess,
        },
    )
    assert sup_res.get("status") == "ok"

    got_q = _rpc_ok(isolated_uds_daemon, "get", {"key": "fact:f2:app_cfg", "session_id": sess})
    assert got_q.get("found") is True, got_q
    state_q = got_q.get("state") or {}
    meta_q = state_q.get("metadata") or {}
    assert state_q.get("epistemic_status") == "NEEDS_REVERIFICATION", f"Q state after supersede P: {state_q}"
    assert meta_q.get("jtms_stale_premise"), f"Missing jtms_stale_premise on Q metadata: {meta_q}"
    assert float(state_q.get("confidence", 1.0)) < 0.90, f"Expected lowered confidence on Q, got {state_q}"


def test_f2_t4_recall_conflict_detection_and_negative_control(isolated_uds_daemon: Any) -> None:
    """F2-T4: Conflicting :note functional slots & shared entity attrs escalate to CONFLICT_ESCALATE; consistent attrs ADMIT."""
    sess_conf = "sess_f2_conflict"
    # Pair 1: distinct keys for the same resource, one ending in default :note and carrying a colliding attribute
    _rpc_ok(
        isolated_uds_daemon,
        "remember",
        {
            "key": "fact:f2svc_a:port",
            "value": "8080",
            "metadata": {"subject": "fact:f2svc_a"},
            "confidence": 0.92,
            "session_id": sess_conf,
        },
    )
    _rpc_ok(
        isolated_uds_daemon,
        "remember",
        {
            "key": "fact:f2svc_a:cfg_backup",
            "value": "f2svc_a port=9090",
            "metadata": {"subject": "fact:f2svc_a"},
            "confidence": 0.91,
            "session_id": sess_conf,
        },
    )

    rec_conf = _rpc_ok(
        isolated_uds_daemon,
        "recall",
        {"query": "f2svc_a port", "session_id": sess_conf, "force": True, "limit": 6},
    )
    diag = rec_conf.get("pool_diagnostics") or {}
    conf_cnt = int(rec_conf.get("conflict_count", diag.get("conflict_count", 0)) or 0)
    mcts_sims = int(rec_conf.get("mcts_simulations", diag.get("mcts_simulations", 0)) or 0)
    u_contra = float(rec_conf.get("u_contra_nats", diag.get("u_contra_nats", 0.0)) or 0.0)
    vals = " ".join(str(r.get("object") or r.get("value") or "") for r in (rec_conf.get("records") or []))

    assert conf_cnt >= 1, f"Expected conflict_count >= 1, got {rec_conf}"
    assert u_contra > 0.0, f"Expected u_contra_nats > 0.0, got {rec_conf}"
    assert rec_conf.get("decision_state") == "CONFLICT_ESCALATE", rec_conf
    assert mcts_sims > 0, f"Expected mcts_simulations > 0 on CONFLICT_ESCALATE, got {diag}"
    assert "8080" in vals and "9090" in vals, f"Both conflicting values must remain in records: {vals}"

    # Negative control (anti-false-positive): 3 complementary attributes + 1 consistent duplicate
    sess_ok = "sess_f2_consistent"
    for k, v in (
        ("fact:f2svc_ok:port", "8080"),
        ("fact:f2svc_ok:host", "10.0.0.1"),
        ("fact:f2svc_ok:tls", "enabled"),
        ("fact:f2svc_ok:replica_cfg", "f2svc_ok port=8080"),
    ):
        _rpc_ok(
            isolated_uds_daemon,
            "remember",
            {"key": k, "value": v, "metadata": {"subject": "fact:f2svc_ok"}, "confidence": 0.92, "session_id": sess_ok},
        )

    rec_ok = _rpc_ok(
        isolated_uds_daemon,
        "recall",
        {"query": "f2svc_ok port host tls", "session_id": sess_ok, "force": True, "limit": 8},
    )
    diag_ok = rec_ok.get("pool_diagnostics") or {}
    conf_cnt_ok = int(rec_ok.get("conflict_count", diag_ok.get("conflict_count", 0)) or 0)
    u_contra_ok = float(rec_ok.get("u_contra_nats", diag_ok.get("u_contra_nats", 0.0)) or 0.0)
    assert conf_cnt_ok == 0, f"False positive conflict on consistent complementary facts: {rec_ok}"
    assert u_contra_ok == 0.0, f"Expected u_contra_nats == 0.0, got {rec_ok}"
    assert rec_ok.get("decision_state") == "ADMIT", rec_ok

    # Pair 2 (:note suffix slot collision across two keys of the same resource)
    sess_note = "sess_f2_note_slot"
    _rpc_ok(
        isolated_uds_daemon,
        "remember",
        {
            "key": "fact:f2svc_n:primary:port:note",
            "value": "7070",
            "metadata": {"subject": "fact:f2svc_n"},
            "confidence": 0.92,
            "session_id": sess_note,
        },
    )
    _rpc_ok(
        isolated_uds_daemon,
        "remember",
        {
            "key": "fact:f2svc_n:backup:port:note",
            "value": "8081",
            "metadata": {"subject": "fact:f2svc_n"},
            "confidence": 0.91,
            "session_id": sess_note,
        },
    )
    rec_note = _rpc_ok(
        isolated_uds_daemon,
        "recall",
        {"query": "f2svc_n port", "session_id": sess_note, "force": True, "limit": 6},
    )
    assert int(rec_note.get("conflict_count", 0) or 0) >= 1, rec_note
    assert float(rec_note.get("u_contra_nats", 0.0) or 0.0) > 0.0, rec_note
    assert rec_note.get("decision_state") == "CONFLICT_ESCALATE", rec_note
    assert int(rec_note.get("mcts_simulations", 0) or 0) > 0, rec_note


def test_f2_t2_ops_sleep_and_sleep_cycles_completed_parity(isolated_uds_daemon: Any) -> None:
    """F2-T2: get_stats()['sleep_cycles_completed'] >= 1 after sleep both before AND after daemon restart."""
    slp = _rpc_ok(
        isolated_uds_daemon,
        "trigger_sleep_consolidation",
        {"session_id": "sess_f2_sleep_cnt"},
        timeout=60.0,
    )
    assert slp.get("status") == "ok", slp

    stats_before = _rpc_ok(isolated_uds_daemon, "get_stats", {})
    assert int(stats_before.get("sleep_cycles_completed", 0) or 0) >= 1, (
        f"sleep_cycles_completed before restart: {stats_before.get('sleep_cycles_completed')}"
    )

    isolated_uds_daemon.restart(timeout=30.0)
    stats_after = _rpc_ok(isolated_uds_daemon, "get_stats", {})
    assert int(stats_after.get("sleep_cycles_completed", 0) or 0) >= 1, (
        f"sleep_cycles_completed after restart: {stats_after.get('sleep_cycles_completed')}"
    )
