"""Ring 4 telemetry AGI-qualitative invariants (T1-T6): zero-mock RED->GREEN gate.

Contract under test (mission 2026-12-04, scope `src/atlas_memory/telemetry/`):
  T1  collect_tensor evidences a raising sensor, never leaks TypeError.
  T2  calibration refuses decision-echo labels without an explicit external truth
      signal and unions the RAM ring with lakehouse history (no truncation).
  T3  WAL flushes as incremental append-only segments (no O(N^2) full rewrite),
      compaction is lossless with zero duplicates, and schema alignment is null-safe.
  T4  BulkFlushController keeps the event loop responsive during segment writes
      and never leaks flush credits on cancellation.
  T5  verifier/presentation expose real AGI observability: per-daemon graph stats
      cache, sleep-cycle-aware stats cache key, honest [DIAG] summary.
  T6  SLA budgets cover every emitted span name; ring_depth is bounded live
      fill; boot textnorm check uses RFC 5737 synthetic data (no host PII).

Zero unittest.mock: every fixture is a real class instance / hand-built stub with
real attribute names.
"""
from __future__ import annotations

import asyncio
import contextlib
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pyarrow as pa
import pytest

from atlas_memory.spec.events import RecallEvent, SleepEvent, make_eid
from atlas_memory.telemetry.arrow_ring import (
    TABLE_SCHEMAS,
    UnifiedArrowRing,
    _align_table_to_schema,
    read_lakehouse_table,
)
from atlas_memory.telemetry.pipeline import BulkFlushController, TelemetryEngine
from atlas_memory.telemetry.schemas import SLA_BUDGETS_MS

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PID = os.getpid()


@pytest.fixture()
def tel_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    d = tmp_path / "telemetry"
    monkeypatch.setenv("ATLAS_METRICS_PATH", str(d))
    return d


@pytest.fixture()
def engine(tel_dir: Path) -> Any:
    eng = TelemetryEngine(capacity=8192)
    try:
        yield eng
    finally:
        with contextlib.suppress(Exception):
            eng.stop()


def _recall_ev(seq_seed: int, *, admitted: bool, top: float = 0.75) -> RecallEvent:
    return RecallEvent(
        eid=make_eid(),
        cid=f"cid{seq_seed % 997:03d}",
        pid=_PID,
        outcome="admitted" if admitted else "skipped",
        decision="ADMIT" if admitted else "SKIP",
        gate_top_score=top,
        gate_threshold=0.5,
        query_type="prose",
    )


# ---------------------------------------------------------------------------
# T1 — record_swallow arity bug in collect_tensor
# ---------------------------------------------------------------------------


def test_t1_collect_tensor_evidences_failing_sensor_without_typeerror(engine: Any) -> None:
    def _bad_sensor() -> dict[str, Any]:
        raise RuntimeError("sensor exploded")

    def _good_sensor() -> dict[str, Any]:
        return {"healthy_probe": 1.0}

    engine.register_sensors("bad", _bad_sensor)
    engine.register_sensors("good", _good_sensor)

    result = engine.collect_tensor()  # RED: TypeError (record_swallow arity)

    assert result["healthy_probe"] == 1.0
    assert int(engine._anomalies["sensor_errors"]) == 1


# ---------------------------------------------------------------------------
# T2 — echo chamber end + RAM/lakehouse continuity
# ---------------------------------------------------------------------------


def test_t2_calibration_rejects_decision_echo_without_external_truth(engine: Any, tel_dir: Path) -> None:
    ring = engine.arrow_ring
    for i in range(6):
        ring.record_typed_event(_recall_ev(i, admitted=(i % 2 == 0)), seq_id=1000 + i)
    ring.flush_wal(tel_dir)

    pairs, stats = engine.read_calibration_pairs(str(tel_dir))

    assert stats.get("echo_rejected", 0) >= 6
    assert stats.get("used", -1) == 0
    assert pairs == []


def test_t2_calibration_unions_ram_ring_with_lakehouse_history(engine: Any, tel_dir: Path) -> None:
    ring = engine.arrow_ring
    seqs = list(range(2000, 2040))
    for seq in seqs:
        ring.record_typed_event(_recall_ev(seq, admitted=(seq % 2 == 0)), seq_id=seq)
    ring.flush_wal(tel_dir)

    new_seq = 2999
    ring.record_typed_event(_recall_ev(new_seq, admitted=True), seq_id=new_seq)

    truth_map = {(_PID, s): (1.0 if s % 2 == 0 else 0.0) for s in [*seqs, new_seq]}
    pairs, stats = engine.read_calibration_pairs(str(tel_dir), truth_map=truth_map)

    assert len(pairs) == len(seqs) + 1
    assert stats.get("used", 0) == len(seqs) + 1


# ---------------------------------------------------------------------------
# T3 — WAL rewrite O(N^2), lossless compaction, null-safe alignment
# ---------------------------------------------------------------------------


def _segment_state(wal_dir: Path) -> dict[str, tuple[int, int]]:
    return {
        p.name: (p.stat().st_size, p.stat().st_mtime_ns)
        for p in wal_dir.glob("*.arrows")
    }


def test_t3_wal_flush_appends_incremental_segments_without_rewriting_history(tmp_path: Path) -> None:
    ring = UnifiedArrowRing(capacity=65536)
    wal_dir = tmp_path / "wal"

    for seq in range(4000):
        ring.record_typed_event(_recall_ev(seq, admitted=True, top=0.9), seq_id=seq)
    ring.flush_wal(tmp_path)
    first = _segment_state(wal_dir)
    assert first, "first flush must materialize a WAL segment"

    for seq in range(4000, 4500):
        ring.record_typed_event(_recall_ev(seq, admitted=False, top=0.1), seq_id=seq)
    ring.flush_wal(tmp_path)
    second = _segment_state(wal_dir)

    for name, snapshot in first.items():
        assert name in second, f"previously written segment {name} vanished"
        assert second[name] == snapshot, f"segment {name} was rewritten (O(N^2) rewrite)"
    assert len(second) > len(first), "incremental flush must create a new segment"

    tbl = read_lakehouse_table(tmp_path, "ops_recall")
    keys = list(zip(tbl.column("pid").to_pylist(), tbl.column("seq_id").to_pylist(), strict=True))
    assert len(keys) == 4500
    assert len(set(keys)) == 4500, "duplicated rows across WAL segments"


def test_t3_compaction_is_lossless_and_consumes_wal_segments(tmp_path: Path) -> None:
    ring = UnifiedArrowRing(capacity=65536)
    wal_dir = tmp_path / "wal"

    for seq in range(3000):
        ring.record_typed_event(_recall_ev(seq, admitted=(seq % 3 == 0)), seq_id=seq)
    ring.flush_wal(tmp_path)
    for seq in range(3000, 3500):
        ring.record_typed_event(_recall_ev(seq, admitted=(seq % 3 == 0)), seq_id=seq)
    ring.flush_wal(tmp_path)
    assert any(wal_dir.glob("*.arrows"))

    ring.compact_to_parquet(tmp_path)
    assert not list(wal_dir.glob("*.arrows")), "WAL segments must be consumed by compaction"

    tbl = read_lakehouse_table(tmp_path, "ops_recall")
    keys = set(zip(tbl.column("pid").to_pylist(), tbl.column("seq_id").to_pylist(), strict=True))
    assert tbl.num_rows == 3500
    assert len(keys) == 3500, "compaction lost or duplicated rows"


def test_t3_align_table_to_schema_is_nullsafe() -> None:
    schema = TABLE_SCHEMAS["ops_recall"]
    tbl = pa.table(
        {
            "tokens_used": pa.array([7, None, 11], type=pa.int32()),
            "eid": pa.array(["a1", "b2", "c3"], type=pa.string()),
            "epoch_s": pa.array([time.time(), None, time.time()], type=pa.float64()),
        }
    )

    aligned = _align_table_to_schema(tbl, "ops_recall", schema)

    assert aligned.num_rows == 3
    for field_ in aligned.schema:
        col = aligned.column(field_.name)
        assert col.null_count == 0, f"{field_.name}: null survived alignment"


# ---------------------------------------------------------------------------
# T4 — BulkFlushController: loop liveness during flush + credit hygiene
# ---------------------------------------------------------------------------


def test_t4_segment_flush_does_not_freeze_event_loop(tmp_path: Path) -> None:
    ring = UnifiedArrowRing(capacity=262144)
    evs = [_recall_ev(i, admitted=True, top=0.8) for i in range(120000)]
    for seq, ev in enumerate(evs):
        ring.record_typed_event(ev, seq_id=seq)

    async def _scenario() -> tuple[float, float]:
        ctrl = BulkFlushController(ring, tmp_path, max_credits=1, flush_delay_s=0.0)
        stamps: list[float] = []

        async def _ticker() -> None:
            while True:
                stamps.append(time.monotonic())
                await asyncio.sleep(0.002)

        ticker = asyncio.create_task(_ticker())
        t0 = time.monotonic()
        await ctrl.produce("ops_recall", [evs[0]])
        await ctrl.drain()
        window = time.monotonic() - t0
        ticker.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await ticker
        with contextlib.suppress(Exception):
            await ctrl.aclose()
        gaps = [b - a for a, b in zip(stamps, stamps[1:], strict=False)]
        return window, (max(gaps) if gaps else 0.0)

    window, max_gap = asyncio.run(_scenario())
    assert window >= 0.05, f"flush window too short to discriminate ({window:.3f}s)"
    assert max_gap < 0.020, f"event loop frozen {max_gap * 1e3:.0f}ms during segment flush"


def test_t4_cancelled_flush_leaks_no_credits(tmp_path: Path) -> None:
    async def _scenario() -> dict[str, Any]:
        ring = UnifiedArrowRing(capacity=8192)
        wal = tmp_path / "leak"
        ctrl = BulkFlushController(ring, wal, max_credits=2, flush_delay_s=0.1)
        for seq in range(1500):
            ring.record_typed_event(_recall_ev(seq, admitted=True), seq_id=seq)
        p1 = asyncio.create_task(ctrl.produce("ops_recall", [_recall_ev(9000, admitted=True)]))
        p2 = asyncio.create_task(ctrl.produce("ops_recall", [_recall_ev(9001, admitted=True)]))
        await asyncio.gather(p1, p2)
        await asyncio.sleep(0.01)
        for task in list(ctrl._tasks):
            task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.gather(*list(ctrl._tasks), return_exceptions=True)
        metrics = ctrl.metrics()
        with contextlib.suppress(Exception):
            await ctrl.aclose()
        return metrics

    metrics = asyncio.run(_scenario())
    assert metrics["inflight"] == 0
    assert metrics["credits_free"] == 2
    assert metrics["inflight_peak"] <= 2


# ---------------------------------------------------------------------------
# T5 — AGI observability in verifier.py / presentation.py
# ---------------------------------------------------------------------------


@dataclass
class _StubGraph:
    ram_nodes: int

    def get_stats_sync(self) -> dict[str, Any]:
        return {
            "ram_nodes": self.ram_nodes,
            "ram_edges": self.ram_nodes + 1,
            "ladybug_nodes": self.ram_nodes,
            "ladybug_edges": self.ram_nodes + 1,
            "graph_drift": 0,
        }


@dataclass
class _StubKV:
    def count_sync(self) -> int:
        return 5

    def count_prefix_keys_sync(self, prefix: str) -> int:
        return 2 if prefix == "sop:" else 0


@dataclass
class _StubRing:
    ops_sleep: int = 0

    def table_counts(self) -> dict[str, int]:
        return {"ops_sleep": self.ops_sleep}


@dataclass
class _StubWP:
    facts_superseded: int = 0


@dataclass
class _StubTTT:
    lifetime_step_count: int = 12
    effective_weights_norm: float = 1.5


@dataclass
class _StubLatent:
    history: list[Any] = field(default_factory=lambda: [object() for _ in range(5)])
    last_divergence: float = 0.25
    last_pulse_metrics: dict[str, Any] = field(default_factory=lambda: {"history_len": 5.0})


@dataclass
class _StubEngine:
    kv: Any = field(default_factory=_StubKV)
    ttt: Any = field(default_factory=_StubTTT)
    latent: Any = field(default_factory=_StubLatent)
    write_path: Any = field(default_factory=_StubWP)
    arrow_ring: Any = field(default_factory=_StubRing)
    trajectory_buffer: list[Any] = field(default_factory=list)

    def get_epistemic_telemetry_snapshot(self) -> None:
        return None


@dataclass
class _StubDaemon:
    engine: Any = field(default_factory=_StubEngine)
    graph_client: Any = None


def test_t5_graph_stats_cache_is_per_daemon() -> None:
    from atlas_memory.telemetry import verifier as vf

    vf._VERIFIER_STATE.graph_stats_cache = None
    vf._VERIFIER_STATE.graph_stats_ts = 0.0
    daemon_a = _StubDaemon(graph_client=_StubGraph(7))
    daemon_b = _StubDaemon(graph_client=_StubGraph(99))

    stats_a = vf._graph_stats_sync(daemon_a)
    stats_b = vf._graph_stats_sync(daemon_b)

    assert stats_a["ram_nodes"] == 7
    assert stats_b["ram_nodes"] == 99, "graph stats cache leaked across daemon instances"


def test_t5_stats_cache_key_invalidates_on_agi_state_change() -> None:
    from atlas_memory.telemetry import verifier as vf

    daemon = _StubDaemon()
    base_key = vf._stats_cache_key(daemon, False)

    daemon.engine.arrow_ring.ops_sleep += 1
    after_sleep = vf._stats_cache_key(daemon, False)
    daemon.engine.write_path.facts_superseded += 1
    after_supersede = vf._stats_cache_key(daemon, False)

    assert after_sleep != base_key, "cache key blind to sleep cycles"
    assert after_supersede != after_sleep, "cache key blind to facts_superseded"


def test_t5_executive_summary_not_nominal_under_sink_or_drop_errors() -> None:
    from atlas_memory.telemetry.presentation import format_executive_telemetry_summary

    stats: dict[str, Any] = {
        "pid": 4242,
        "serving": True,
        "homeostasis": {"cognitive_entropy": 0.1, "adverse_ewma": 0.0, "ring_depth": 10},
        "layer_0_dynamic_ttt": {},
        "layer_1_working_jepa_hot": {},
        "sink_errors": 3,
        "dropped_overflow_events": 5,
        "kv_vector_divergence": {"divergent": 2},
    }
    metrics: dict[str, Any] = {"windows": {}, "by_event": {}, "by_outcome": {}}

    out = format_executive_telemetry_summary(stats, metrics)

    assert "[DIAG]" in out
    assert "NOMINAL" not in out


def test_t5_daemon_stats_payload_exposes_agi_fields(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from atlas_memory.telemetry import verifier as vf
    from atlas_memory.telemetry.arrow_ring import TABLE_SCHEMAS

    monkeypatch.setenv("ATLAS_DIR", str(tmp_path))
    artifact = {
        "tier": "refit",
        "version_id": "pava_test",
        "metrics": {"n_train": 991, "ece_raw": 0.041, "ece_calibrated": 0.017},
    }
    import json

    (tmp_path / "calibration_artifact.json").write_text(json.dumps(artifact), encoding="utf-8")

    daemon = _StubDaemon()
    daemon.socket_path = tmp_path / "atlas.sock"
    daemon._serving = True
    sleep_ev = SleepEvent(
        eid=make_eid(), cid="c1", pid=_PID, outcome="consolidated",
        lie_jepa_pairs=3, replay_episodes_n=4,
    )
    daemon.engine.arrow_ring = UnifiedArrowRing(capacity=512)
    daemon.engine.arrow_ring.record_typed_event(sleep_ev, seq_id=77)
    daemon.engine.arrow_ring.record_typed_event(
        _recall_ev(78, admitted=True), seq_id=78,
    )

    vf._reset_stats_payload_cache()
    payload = asyncio.run(vf.build_daemon_stats_payload(daemon, {}))

    assert payload["sleep_cycles_completed"] == 1
    assert payload["l0_ttt_weight_updates"] == 12
    l1 = payload["layer_1_working_jepa_hot"]
    assert {"jepa_steps", "history_len", "lie_jepa_pairs"} <= set(l1)
    assert int(l1["lie_jepa_pairs"]) == 3
    assert int(l1["history_len"]) == 5
    cal = payload["calibration"]
    assert cal["state"] == "CALIBRATED"
    assert int(cal["n_samples"]) == 991
    assert abs(float(cal["ece"]) - 0.017) < 1e-9
    del TABLE_SCHEMAS


# ---------------------------------------------------------------------------
# T6 — SLA bijection, bounded ring_depth, PII-free textnorm check
# ---------------------------------------------------------------------------

_RECALLOUT_SPANS = {"onnx_q", "gather_candidates", "score_bm25", "tensor_fuse_cpp23", "gate", "mcts", "knapsack"}
_SLEEP_SPANS = {"introspection", "nrem", "rem1", "rem2", "orphan_gc", "wal"}
_REMEMBER_SPANS = {"nlp", "arbitrate", "onnx_enc", "kv_wal", "usearch_hnsw", "ladybug_graph", "cpof_rx"}


def test_t6_sla_budgets_cover_all_emitted_span_names() -> None:
    emitted = _RECALLOUT_SPANS | _SLEEP_SPANS | _REMEMBER_SPANS
    missing = emitted - set(SLA_BUDGETS_MS)
    assert not missing, f"span names without SLA budget: {sorted(missing)}"
    assert "knapsack" in SLA_BUDGETS_MS
    assert "knapsack_render" not in SLA_BUDGETS_MS

    verifier_src = (_REPO_ROOT / "src" / "atlas_memory" / "telemetry" / "pipeline.py").read_text(encoding="utf-8")
    assert '"knapsack_render"' not in verifier_src, "emit_event must use the canonical knapsack span"


def test_t6_ring_depth_is_bounded_live_fill(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ATLAS_METRICS_PATH", str(tmp_path / "telemetry"))
    eng = TelemetryEngine(capacity=8192)
    try:
        for i in range(30000):
            seq = eng._next_seq() if hasattr(eng, "_next_seq") else i
            eng.arrow_ring.record_typed_event(_recall_ev(i, admitted=True), seq_id=seq)
        eng.arrow_ring.flush_wal(tmp_path / "telemetry")
        metrics = eng.get_homeostasis_metrics()
    finally:
        with contextlib.suppress(Exception):
            eng.stop()

    assert int(metrics["ring_depth"]) <= int(metrics["ring_capacity"])
    assert int(metrics["ring_unflushed"]) >= 0


def test_t6_textnorm_boot_check_uses_rfc5737_synthetic_data() -> None:
    src = (_REPO_ROOT / "src" / "atlas_memory" / "telemetry" / "verifier.py").read_text(encoding="utf-8")
    body = re.search(r"def _check_03_textnorm.*?\n\n", src, flags=re.DOTALL)
    assert body, "_check_03_textnorm not found"
    chunk = body.group(0)
    assert "192.0.2." in chunk, "RFC 5737 documentation range expected"
    assert "cachyos" not in chunk.lower()
    assert "192.168" not in chunk
