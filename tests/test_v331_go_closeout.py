"""V331-GO-CLOSEOUT Adversarial Verification Suite (Mock-Free).

Covers the 5 closeout invariants without unittest.mock or hardcoded production socket paths:
1. Default-ON single choke-point enforcement across KV, USearch, Ladybug, CausalDiscovery, RetroCausalEngine.
2. KeyPath traversal/unicode/control-char security & JSON-RPC -32602 validation + Polish diacritics preservation.
3. TrustTier privilege-escalation defense ('tool_user_scoped') & structural discourse grammar ('Punkty karne 2025').
4. HermesSessionHook boundary reset across session_start -> session_end -> next session_start.
5. Telemetry cpof_count == cpof_cycle_count != cpof_total_cumulative invariant across metrics ring & derivation envelope.
"""

from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from atlas_memory.cognition.ingest import MnemosyneIngestEngine, extract_working_memory_records
from atlas_memory.cognition.nlp import is_discourse_garbage_subject, is_valid_graph_entity
from atlas_memory.cognition.write_pipeline import populate_epistemic_envelope
from atlas_memory.math.causal import RetroCausalEngine
from atlas_memory.math.causal_discovery import InterventionalCausalDiscoveryEngine
from atlas_memory.runtime.hermes_bridge import _trust_to_source
from atlas_memory.runtime.rpc import JsonRpcDispatcher, MemoryController, validate_and_sanitize_kv_params
from atlas_memory.spec.bus import CausalEdge, SleepCycleReceipt
from atlas_memory.spec.errors import InvariantViolation
from atlas_memory.spec.models import (
    EpistemicSource,
    EpistemicTelemetrySnapshot,
    MemoryRecord,
    TrustTier,
)
from atlas_memory.spec.text import KeyPath, is_contaminated_version_fact
from atlas_memory.substrate.graph_store import LadybugGraphStore
from atlas_memory.substrate.hot_buffer import HermesSessionHook
from atlas_memory.substrate.kv_wal import VerifiedKVStore
from atlas_memory.substrate.vector_index import DeterministicFallbackEncoder, USearchVectorStore
from atlas_memory.substrate.write_path import EpistemicWritePath
from atlas_memory.telemetry import pipeline as telemetry_ring
from atlas_memory.telemetry.logging_sink import log_cognitive_pulse, log_recall, log_remember
from atlas_memory.telemetry.pipeline import (
    _emit_metrics_record,
    flush_metrics_ring,
    register_cognitive_sensors,
)


def test_01_default_on_single_choke_point(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test 1: ATLAS_STRICT_WRITE_TRAP defaults to ON when unset; direct store writes fail loud."""
    monkeypatch.delenv("ATLAS_STRICT_WRITE_TRAP", raising=False)

    kv = VerifiedKVStore(
        db_path=str(tmp_path / "atlas.db"),
        audit_db_path=str(tmp_path / "audit.db"),
    )
    vec = USearchVectorStore(
        location=str(tmp_path / "vec"),
        dimension=64,
        encoder=DeterministicFallbackEncoder(dimension=64),
    )
    graph = LadybugGraphStore(db_path=str(tmp_path / "ladybug"))

    try:
        with pytest.raises(InvariantViolation) as exc_kv:
            kv.set_sync("fakt:v331:direct_kv", "blocked", confidence=0.9)
        assert exc_kv.value.name == "direct_write_trap"

        rec = MemoryRecord(subject="ServiceAlpha", predicate="uses", object="Port8443")
        with pytest.raises(InvariantViolation) as exc_ins:
            vec.insert_sync(rec, upsert_key="fakt:v331:direct_vec_insert")
        assert exc_ins.value.name == "direct_write_trap"

        with pytest.raises(InvariantViolation) as exc_ups:
            vec.upsert_sync("fakt:v331:direct_vec_upsert", [0.1] * 64, {"key": "fakt:v331:direct_vec_upsert"})
        assert exc_ups.value.name == "direct_write_trap"

        with pytest.raises(InvariantViolation) as exc_ent:
            graph.add_entity("ServiceAlpha")
        assert exc_ent.value.name == "direct_write_trap"

        with pytest.raises(InvariantViolation) as exc_rel:
            graph.add_relation("ServiceAlpha", "depends_on", "ServiceBeta", confidence=0.9)
        assert exc_rel.value.name == "direct_write_trap"

        with pytest.raises(InvariantViolation) as exc_batch:
            graph.commit_relations_batch_sync([CausalEdge(source="ServiceAlpha", predicate="depends_on", target="ServiceBeta", weight=0.9)])
        assert exc_batch.value.name == "direct_write_trap"

        disc = InterventionalCausalDiscoveryEngine(graph_store=graph)
        with pytest.raises(InvariantViolation) as exc_disc:
            disc.inject_edges_to_graph(
                [CausalEdge(source="ServiceAlpha", predicate="causes", target="ServiceBeta", weight=0.9)]
            )
        assert exc_disc.value.name == "direct_write_trap"

        retro_no_wp = RetroCausalEngine(graph_client=graph, write_path=None)
        with pytest.raises(InvariantViolation) as exc_retro:
            retro_no_wp._commit_typed_causal_edge("ServiceAlpha", "CAUSES", "ServiceBeta", 0.9)
        assert exc_retro.value.name == "direct_write_trap"

        class _BoomWritePath:
            def commit_relation(
                self, subject: str, predicate: str, obj_val: str, confidence: float = 1.0
            ) -> bool:
                raise RuntimeError("boom")

        retro_boom = RetroCausalEngine(graph_client=graph, write_path=_BoomWritePath())
        with pytest.raises(RuntimeError, match="boom"):
            retro_boom._commit_typed_causal_edge("ServiceAlpha", "CAUSES", "ServiceBeta", 0.9)

        wp = EpistemicWritePath(kv_store=kv, graph_store=graph, vector_store=vec)
        res = wp.write(
            "fakt:v331_test:choke_ok",
            "ServiceAlpha depends on ServiceBeta over TLS port 8443.",
            confidence=0.92,
        )
        assert res.persisted is True, res
        assert res.status == "ok", res
        stored = kv.get_sync("fakt:v331_test:choke_ok")
        assert stored is not None
    finally:
        vec.close()
        graph.close()
        kv.close_sync()


def test_02_keypath_security_and_rpc_validation(tmp_path: Path) -> None:
    """Test 2: Malicious keys raise ValueError and RPC -32602; valid Polish keys stay intact."""
    malicious_keys = [
        "../etc/passwd",
        "..\\win",
        "%2e%2e/secret",
        "\uff0e\uff0e/fullwidth",
        "foo\u200bbar",
        "null\x00byte",
        ":empty_seg:",
        "a//b",
        "a::b",
        "%252e%252e/double",
    ]
    for bad_key in malicious_keys:
        with pytest.raises(ValueError):
            KeyPath.validate(bad_key)
        with pytest.raises(ValueError):
            validate_and_sanitize_kv_params(bad_key, "wartość", "sess_sec")

    kv = VerifiedKVStore(
        db_path=str(tmp_path / "atlas_sec.db"),
        audit_db_path=str(tmp_path / "audit_sec.db"),
    )
    wp = EpistemicWritePath(kv_store=kv)

    class _EngineHolder:
        def __init__(self, kv_store: VerifiedKVStore, write_path_obj: EpistemicWritePath) -> None:
            self.kv = kv_store
            self.write_path = write_path_obj
            self.graph = None
            self.vector_store = None
            self.hot_buffer = write_path_obj.hot_buffer

    ctrl = MemoryController(
        engine=_EngineHolder(kv, wp),
        write_path=wp,
        hot_buffer=wp.hot_buffer,
    )
    dispatcher = JsonRpcDispatcher(ctrl.get_handlers())

    try:
        async def _exercise_rpc() -> None:
            for bad_key in malicious_keys:
                for method in ("set", "get", "delete"):
                    params: dict[str, Any] = {"key": bad_key}
                    if method == "set":
                        params["value"] = "probe"
                    resp = await dispatcher.dispatch(
                        {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
                    )
                    assert resp is not None
                    assert resp.error is not None, f"{method} accepted malicious key {bad_key!r}"
                    assert resp.error.code == -32602, (
                        f"{method} returned {resp.error.code} instead of -32602 for {bad_key!r}"
                    )

            valid_keys = [
                "fakt:użytkownik:żółć_2025",
                "service:v2.1:port",
                "write_probe_0",
            ]
            for good_key in valid_keys:
                kp = KeyPath.validate(good_key)
                assert str(kp) == good_key
                k_clean, v_clean, s_clean = validate_and_sanitize_kv_params(
                    good_key, "zażółć gęślą jaźń", "sess_pl"
                )
                assert str(k_clean) == good_key
                assert v_clean == "zażółć gęślą jaźń"
                assert s_clean == "sess_pl"

            set_resp = await dispatcher.dispatch(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "set",
                    "params": {
                        "key": "fakt:użytkownik:żółć_2025",
                        "value": "zażółć gęślą jaźń 2025",
                        "confidence": 0.95,
                    },
                }
            )
            assert set_resp is not None and set_resp.error is None, set_resp
            assert set_resp.result and set_resp.result.get("status") == "ok"

            get_resp = await dispatcher.dispatch(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "get",
                    "params": {"key": "fakt:użytkownik:żółć_2025"},
                }
            )
            assert get_resp is not None and get_resp.error is None, get_resp
            assert get_resp.result and get_resp.result.get("found") is True
            assert get_resp.result["key"] == "fakt:użytkownik:żółć_2025"

        asyncio.run(_exercise_rpc())
    finally:
        kv.close_sync()


def test_03_trust_tier_and_structural_discourse_grammar(tmp_path: Path) -> None:
    """Test 3: tool_user_scoped cannot escalate to USER_EXPLICIT; domain noun phrases pass guard."""
    assert TrustTier.classify("tool_user_scoped") is TrustTier.TOOL
    assert TrustTier.classify("tool_user_scoped").to_epistemic_source() is EpistemicSource.TOOL_OUTPUT
    assert TrustTier.classify("tool_user_scoped", "user") is TrustTier.TOOL
    assert TrustTier.classify("tool_user_scoped", "user").to_epistemic_source() is EpistemicSource.TOOL_OUTPUT
    assert _trust_to_source("tool_user_scoped") is EpistemicSource.TOOL_OUTPUT

    beam_rec = MemoryRecord.from_beam_row(
        {"key": "k", "value": "v", "trust_tier": "tool_user_scoped"}
    )
    assert beam_rec.source_type is EpistemicSource.TOOL_OUTPUT
    assert beam_rec.source_type is not EpistemicSource.USER_EXPLICIT

    mnem_db = tmp_path / "mnemosyne.db"
    with sqlite3.connect(str(mnem_db)) as conn:
        conn.execute(
            "CREATE TABLE working_memory ("
            "id TEXT PRIMARY KEY, content TEXT, importance REAL, "
            "session_id TEXT, created_at TEXT, source TEXT, trust_tier TEXT, event_date TEXT)"
        )
        conn.execute(
            "INSERT INTO working_memory (id, content, importance, session_id, created_at, source, trust_tier, event_date) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "wm_tool_01",
                "[USER] service_port: 8443 TLS endpoint verified by tool output",
                0.95,
                "sess_wm_tool",
                "2026-11-22T10:00:00Z",
                "user",
                "tool_user_scoped",
                "2026-11-22",
            ),
        )
        conn.commit()

    wm_records = extract_working_memory_records(mnem_db, last_wm_watermark=0)
    assert wm_records, "Expected extracted working_memory record"
    for rec in wm_records:
        assert rec.source_type is not EpistemicSource.USER_EXPLICIT
        assert rec.source_type is EpistemicSource.TOOL_OUTPUT

    assert is_discourse_garbage_subject("Punkty karne 2025") is False
    assert is_discourse_garbage_subject("Punkty doświadczenia 2025") is False
    assert is_discourse_garbage_subject("Punkt dostępu WiFi") is False
    assert is_valid_graph_entity("Punkty karne 2025") is True

    for chatter in (
        "dzień dobry wszystkim",
        "czy możesz podsumować naszą rozmowę?",
        "świetna robota dzięki",
        "co o tym myślisz?",
    ):
        assert is_discourse_garbage_subject(chatter) is True, f"Chatter bypassed guard: {chatter!r}"

    for merged_key, sample_val in (
        ("mnemosyne:fact:real_default_version_latency_ms_test_version:1cd17c78", "real_default_version = 0.94"),
        ("mnemosyne:fact:ubuntu_version_ustworkx_version:358fe7f9", "ubuntu_version = 22.04 — rustworkx 0.17.1"),
        ("mnemosyne:fact:clang_version_nfo_python_version:45aee1d2", "clang_version = 22.1.3 — Python 3.13.13"),
        ("mnemosyne:fact:clang_version_python_version:ab69c000", "clang_version = 22.1.3 — Python 3.13.13"),
    ):
        assert is_contaminated_version_fact(merged_key, sample_val) is True, (
            f"Merged *_version key should be filtered: {merged_key}"
        )

    kv_tomb = VerifiedKVStore(
        db_path=str(tmp_path / "tomb_atlas.db"),
        audit_db_path=str(tmp_path / "tomb_audit.db"),
    )
    try:
        wp_tomb = EpistemicWritePath(kv_store=kv_tomb)
        ingester = MnemosyneIngestEngine(
            db_path=mnem_db,
            memory_md_path=tmp_path / "missing_MEMORY.md",
            write_path=wp_tomb,
        )
        eng_tomb = SimpleNamespace(kv=kv_tomb, write_path=wp_tomb, graph=None, vector_store=None)
        first_sync = ingester.sync_into_atlas_engine(eng_tomb, skip_memory_md=True)
        assert first_sync["kv_new_inserted"] >= 1
        var_key = ingester._determine_record_var_key(wm_records[0])
        assert var_key is not None and kv_tomb.get_sync(var_key) is not None
        kv_tomb.delete_sync(var_key, reason="v331_hygiene_purge")
        assert kv_tomb.get_sync(var_key) is None
        second_sync = ingester.sync_into_atlas_engine(eng_tomb, skip_memory_md=True)
        assert kv_tomb.get_sync(var_key) is None, f"Deleted tombstone resurrected: {second_sync}"
    finally:
        kv_tomb.close_sync()


def test_04_session_tracker_boundary_reset_across_sessions(tmp_path: Path) -> None:
    """Test 4: HermesSessionHook resets _boundary_reset_applied on session_end so next session resets L0/L1."""
    kv = VerifiedKVStore(
        db_path=str(tmp_path / "atlas_sess.db"),
        audit_db_path=str(tmp_path / "audit_sess.db"),
    )

    class _CountingTTT:
        def __init__(self) -> None:
            self.gammas: list[float] = []

        def reset_session(self, gamma: float = 0.90) -> None:
            self.gammas.append(float(gamma))

    class _CountingLatent:
        def __init__(self) -> None:
            self.gammas: list[float] = []

        def soft_session_reset(self, gamma: float = 0.85) -> None:
            self.gammas.append(float(gamma))

    class _DummyAuditor:
        async def run_sleep_cycle_consolidation(self, touched_keys: Any = None) -> SleepCycleReceipt:
            return SleepCycleReceipt(status="ok", consolidated_records=len(touched_keys or []))

    class _DummyWritePath:
        def __init__(self) -> None:
            self.session_touched_keys: dict[str, set[str]] = {}

    class _StatefulEngine:
        def __init__(self, kv_store: VerifiedKVStore) -> None:
            self.kv = kv_store
            self.ttt = _CountingTTT()
            self.latent = _CountingLatent()
            self.auditor = _DummyAuditor()
            self.write_path = _DummyWritePath()
            self.hot_buffer = None
            self.trajectory_buffer = None
            self.sleep_baker = None

    eng = _StatefulEngine(kv)
    hook = HermesSessionHook(eng)

    try:
        async def _run_sessions() -> None:
            await hook.on_session_start("sess_1", active_entities=[])
            assert hook._boundary_reset_applied is True
            assert len(eng.ttt.gammas) == 1
            assert len(eng.latent.gammas) == 1

            # Same session replay is idempotent (no duplicate reset while active)
            await hook.on_session_start("sess_1", active_entities=[])
            assert hook._boundary_reset_applied is True
            assert len(eng.ttt.gammas) == 1
            assert len(eng.latent.gammas) == 1

            # Ending sess_1 (fast-exit path) resets flag and triggers end-of-session decay
            stats_1 = await hook.on_session_end("sess_1")
            assert stats_1.status == "idempotent_noop"
            assert hook._boundary_reset_applied is False

            # Starting sess_2 must invoke L0/L1 boundary reset again
            await hook.on_session_start("sess_2", active_entities=[])
            assert hook._boundary_reset_applied is True
            assert len(eng.ttt.gammas) == 2
            assert len(eng.latent.gammas) == 2

            # Ending sess_2 (active consolidation path) also clears _boundary_reset_applied
            eng.write_path.session_touched_keys["sess_2"] = {"fakt:v331:sess2_key"}
            stats_2 = await hook.on_session_end("sess_2")
            assert stats_2.status == "ok"
            assert hook._boundary_reset_applied is False
            assert len(eng.ttt.gammas) == 3  # +1 from end of sess_2
            assert len(eng.latent.gammas) == 3

            await hook.on_session_start("sess_3", active_entities=[])
            assert hook._boundary_reset_applied is True
            assert len(eng.ttt.gammas) == 4
            assert len(eng.latent.gammas) == 4

        asyncio.run(_run_sessions())
    finally:
        kv.close_sync()


def test_05_cpof_cycle_count_telemetry_invariant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test 5: cpof_count always equals cpof_cycle_count (never cumulative 259) in JSONL and envelope."""
    metrics_file = tmp_path / "metrics.jsonl"
    monkeypatch.setenv("ATLAS_METRICS_PATH", str(metrics_file))
    monkeypatch.setenv("ATLAS_METRICS", "1")
    telemetry_ring.get_default_engine().clear_sensors()
    telemetry_ring.get_default_engine().reset_ring()

    register_cognitive_sensors(
        "v331_cpof_sensor",
        lambda: {
            "ttt_step": 11,
            "jepa_energy": 0.14,
            "cpof_count": 259,
            "cpof_total_cumulative": 259,
            "cpof_cycle_count": 3,
            "cpof_severity": 0.41,
            "epistemic_regime": "EXPLORING",
            "telemetry_provenance": "measured",
        },
    )

    log_remember(
        key="fakt:v331:cpof_probe",
        confidence=0.95,
        subject="fakt:v331:cpof_probe",
        predicate="state_value",
        object_="telemetry parity check",
        latency_ms=10.5,
    )
    log_recall(
        query="cpof_probe",
        mode="hybrid",
        pool_counts={"kv": 1, "vec": 1, "graph": 0, "hot": 0},
        gate_reason="admitted",
        threshold=0.35,
        tokens_used=12,
        token_budget=1500,
        winners=[{"key": "fakt:v331:cpof_probe", "score": 0.91}],
        latency_ms=7.2,
        onnx_q_cache_hit=False,
    )
    log_cognitive_pulse(
        "v331.cpof_pulse",
        {
            "cpof_count": 259.0,
            "cpof_total_cumulative": 259.0,
            "cpof_cycle_count": 3.0,
            "cpof_severity": 0.41,
            "epistemic_regime": "EXPLORING",
        },
    )
    _emit_metrics_record(
        event="remember",
        outcome="persisted",
        subsystem="v331.direct_emit",
        latency_ms=4.0,
        fields={"cpof_count": 259, "cpof_cycle_count": 3},
    )
    _emit_metrics_record(
        event="recall",
        outcome="admitted",
        subsystem="v331.direct_emit",
        latency_ms=3.0,
        fields={"onnx_q_cache_hit": True},
    )

    class _SnapEngine:
        def compute_free_energy(self) -> float:
            return 0.12

        def get_epistemic_telemetry_snapshot(self) -> EpistemicTelemetrySnapshot:
            return EpistemicTelemetrySnapshot(
                ttt_step=11,
                jepa_energy=0.14,
                cpof_count=259,
                cpof_total_cumulative=259,
                cpof_cycle_count=3,
                cpof_severity=0.41,
                epistemic_regime="EXPLORING",
                telemetry_provenance="measured",
            )

    class _EnvelopeWP:
        ttt_layer = None
        vector_store = None
        engine = _SnapEngine()

    meta: dict[str, Any] = {}
    populate_epistemic_envelope(
        _EnvelopeWP(), "fakt:v331:cpof_probe", 0.95, meta, "user_explicit"
    )
    env = meta["derivation_envelope"]
    assert env["cpof_count"] == env["cpof_cycle_count"] == 3
    assert env["cpof_total_cumulative"] == 259

    from tests.conftest import read_arrow_telemetry_rows
    flushed = flush_metrics_ring(max_batch=1000)
    assert flushed >= 5
    lines = read_arrow_telemetry_rows(tmp_path / "telemetry")
    assert len(lines) >= 5
    for idx, rec in enumerate(lines):
        state = rec["state"]
        assert state["cpof_count"] == state["cpof_cycle_count"] == 3, (
            f"Record {idx} state mismatch: {state}"
        )
        fields = rec.get("fields") or {}
        if "cpof_count" in fields and "cpof_cycle_count" in fields:
            assert float(fields["cpof_count"]) == float(fields["cpof_cycle_count"]) == 3.0, (
                f"Record {idx} leaked cumulative cpof_count into fields: {fields}"
            )
