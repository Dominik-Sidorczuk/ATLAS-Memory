"""VECTOR 1 Lane A: external-truth calibration contracts (T1-T4), zero mocks, in-process.

RED->GREEN gate for the SOTA calibration workstream. Pinned inter-lane contract:

  T1  CognitiveLakehouse.extract_external_truth_calibration_pairs / _map: a recall
      (ops_recall) is labeled ONLY by a FUTURE external truth event (module_events
      tag='CALIB:TRUTH', event_kind='external_truth_pos'|'external_truth_neg',
      detail='src=action_outcome|corroboration|falsification') from the SAME session
      within tolerance_s. Negative controls: pre-recall truth (anti-leakage),
      cross-session truth, out-of-tolerance truth, and decision-echo (no truth
      events at all -> 0 pairs, echo_rejected > 0).

  T2  read_calibration_pairs(..., truth_map=...) is processed VECTOR-wise: the
      audited source of TelemetryEngine._calibration_from_arrow_table must not
      contain the banned pylist-conversion literals (to_pydict / to_pylist);
      NON_DECISION_REASONS filtering, window_s, exact vs censored_* provenance and
      (pid, seq_id) deduplication stay semantically identical.

  T3  Clean tmp_path without calibration_artifact.json: a real UnifiedArrowRing fed
      with >= MIN_CALIB_SAMPLES recall+external-outcome pairs (differentiated
      scores for success=True vs success=False) drives the real sleep-path refit
      (refit_calibration_engine, the hook invoked by runtime/rpc_sleep.py) through
      UNPUBLISHED_BOOTSTRAP -> CALIBRATED with a real ece and in-bounds thresholds.

  T4  A failure series via ActiveSensingEngine.record_action_outcome(success=False)
      reaches PrefetchEngine.record_conformal_feedback(covered=False) (fault
      injection: the real method of the live collaborator is swapped for a
      pass-through probe, W4A precedent): the conformal quantile goes UP with
      steps > 0; a success series relaxes it back into the homeostasis band.

Zero unittest.mock: every collaborator is a real class instance; fault injection
replaces a real method on a live instance (never a stand-in object). No PII: all
sessions/queries are synthetic (RFC 5737-style fixtures).
"""
from __future__ import annotations

import contextlib
import inspect
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import pyarrow as pa
import pytest

_PID = os.getpid()

_EXPECTED_PAIR_COLUMNS = {
    "pid": pa.int64(),
    "seq_id": pa.int64(),
    "session_id": pa.string(),
    "recall_epoch_s": pa.float64(),
    "truth_epoch_s": pa.float64(),
    "label": pa.float32(),
    "provenance": pa.string(),
    "score": pa.float64(),
}
_EXPECTED_PROVENANCES = {"external_outcome", "external_corroboration", "external_falsification"}


def _emit_recall(ring: Any, seq: int, *, session: str, epoch: float, top: float, outcome: str = "admitted",
                 threshold: float = 0.5, reason: str = "", query_type: str = "prose") -> None:
    """Emits ONE real ops_recall decision row through the existing typed-event bus."""
    from atlas_memory.spec.events import RecallEvent, make_cid, make_eid

    ring.record_typed_event(
        RecallEvent(
            eid=make_eid(),
            cid=make_cid(),
            pid=_PID,
            session_id=session,
            outcome=outcome,
            decision="ADMIT" if outcome == "admitted" else "SKIP",
            gate_threshold=threshold,
            gate_top_score=top,
            gate_reason=reason,
            query_type=query_type,
            epoch_s=epoch,
        ),
        seq_id=seq,
    )


def _emit_truth(ring: Any, seq: int, *, session: str, epoch: float, positive: bool, src: str) -> None:
    """Emits ONE real external-truth signal (ModuleEvent) through the existing module bus."""
    from atlas_memory.spec.events import ModuleEvent, make_cid, make_eid

    ring.record_typed_event(
        ModuleEvent(
            eid=make_eid(),
            cid=make_cid(),
            pid=_PID,
            session_id=session,
            subsystem="cognition.calibration",
            tag="CALIB:TRUTH",
            event_kind="external_truth_pos" if positive else "external_truth_neg",
            outcome="ok",
            detail=f"src={src}",
            epoch_s=epoch,
        ),
        seq_id=seq,
    )


def _row_for(tbl: pa.Table, pid: int, seq_id: int) -> dict[str, Any]:
    """Zero-copy filter by (pid, seq_id) identity key; returns the single row as a plain dict."""
    import pyarrow.compute as pc

    pid_type = tbl.schema.field("pid").type
    seq_type = tbl.schema.field("seq_id").type
    mask = pc.and_(
        pc.equal(tbl.column("pid"), pa.scalar(pid, pid_type)),
        pc.equal(tbl.column("seq_id"), pa.scalar(seq_id, seq_type)),
    )
    hit = tbl.filter(mask)
    assert hit.num_rows <= 1, f"duplicate pair rows for ({pid}, {seq_id})"
    if hit.num_rows == 0:
        return {}
    return {name: hit.column(name)[0].as_py() for name in hit.column_names}


def _assert_pair_contract(tbl: pa.Table) -> None:
    """Pinned V1 output contract: exact column set and Arrow dtypes."""
    assert set(tbl.column_names) == set(_EXPECTED_PAIR_COLUMNS), tbl.schema
    for name, dtype in _EXPECTED_PAIR_COLUMNS.items():
        assert tbl.schema.field(name).type == dtype, (name, tbl.schema.field(name).type)


# ---------------------------------------------------------------------------
# T1: external-truth pairing + negative controls (anti-leakage / cross-session /
# anti-echo / tolerance).
# ---------------------------------------------------------------------------


def test_v1_t1_external_truth_pairs_are_future_same_session_only(tmp_path: Path) -> None:
    from atlas_memory.substrate.lakehouse import CognitiveLakehouse
    from atlas_memory.telemetry.arrow_ring import UnifiedArrowRing

    tel = tmp_path / "telemetry"
    tel.mkdir(parents=True, exist_ok=True)
    ring = UnifiedArrowRing(capacity=1024)
    t0 = time.time() - 900.0  # all events in the recent past; differences drive pairing

    _emit_recall(ring, 1, session="sess_a", epoch=t0 + 0.0, top=0.82)  # -> paired, action_outcome pos
    _emit_truth(ring, 2, session="sess_a", epoch=t0 - 90.0, positive=False, src="falsification")  # BEFORE recall
    _emit_recall(ring, 3, session="sess_b", epoch=t0 + 5.0, top=0.55, outcome="skipped")  # cross-session NEG-CTRL
    _emit_recall(ring, 4, session="sess_c", epoch=t0 + 10.0, top=0.63)  # -> paired, corroboration pos
    _emit_recall(ring, 5, session="sess_d", epoch=t0 + 15.0, top=0.51)  # no truth at all -> unpaired
    _emit_truth(ring, 6, session="sess_c", epoch=t0 + 70.0, positive=True, src="corroboration")
    _emit_recall(ring, 7, session="sess_e", epoch=t0 + 20.0, top=0.41)  # -> paired, falsification neg
    _emit_truth(ring, 8, session="sess_e", epoch=t0 + 80.0, positive=False, src="falsification")
    _emit_truth(ring, 9, session="sess_a", epoch=t0 + 120.0, positive=True, src="action_outcome")
    _emit_recall(ring, 10, session="sess_f", epoch=t0 + 25.0, top=0.30)  # truth beyond tolerance -> unpaired
    _emit_truth(ring, 11, session="sess_f", epoch=t0 + 450.0, positive=True, src="action_outcome")

    ring.flush_wal(tel)
    lake = CognitiveLakehouse(telemetry_dir=tel)

    tbl, stats = lake.extract_external_truth_calibration_pairs(tolerance_s=300.0)

    _assert_pair_contract(tbl)
    assert set(stats) >= {"records", "paired", "echo_rejected", "no_truth"}
    assert stats["records"] >= 3
    assert stats["paired"] == 3, (stats, tbl.to_pydict() if tbl.num_rows < 20 else "too many rows")

    row_a = _row_for(tbl, _PID, 1)
    assert row_a, "recall sess_a (t0) must be paired with the future truth at t0+120"
    assert row_a["session_id"] == "sess_a"
    assert row_a["recall_epoch_s"] == pytest.approx(t0, abs=1e-3)
    assert row_a["truth_epoch_s"] == pytest.approx(t0 + 120.0, abs=1e-3)
    assert row_a["label"] == pytest.approx(1.0, abs=1e-6)
    assert row_a["provenance"] == "external_outcome"
    assert row_a["score"] == pytest.approx(0.82, abs=1e-6)

    row_c = _row_for(tbl, _PID, 4)
    assert row_c["provenance"] == "external_corroboration"
    assert row_c["truth_epoch_s"] == pytest.approx(t0 + 70.0, abs=1e-3)
    assert row_c["label"] == pytest.approx(1.0, abs=1e-6)

    row_e = _row_for(tbl, _PID, 7)
    assert row_e["provenance"] == "external_falsification"
    assert row_e["truth_epoch_s"] == pytest.approx(t0 + 80.0, abs=1e-3)
    assert row_e["label"] == pytest.approx(0.0, abs=1e-6)

    assert set(row["provenance"] for row in (row_a, row_c, row_e)) <= _EXPECTED_PROVENANCES

    # NEG-CTRL anti-leakage: the t0-90 falsification (BEFORE the recall) must never
    # label anything, and no pair may use a pre-recall truth epoch.
    for row_i in range(tbl.num_rows):
        assert tbl.column("truth_epoch_s")[row_i].as_py() > tbl.column("recall_epoch_s")[row_i].as_py()
        assert tbl.column("truth_epoch_s")[row_i].as_py() != pytest.approx(t0 - 90.0, abs=1e-3)

    # NEG-CTRL cross-session: sess_b has no own truth; truths of sess_a/c/e must
    # not leak into it. Same for sess_d (no truth) and sess_f (truth out of tolerance).
    assert _row_for(tbl, _PID, 3) == {}
    assert _row_for(tbl, _PID, 5) == {}
    assert _row_for(tbl, _PID, 10) == {}
    assert stats["echo_rejected"] + stats["no_truth"] >= 3

    truth_map = lake.extract_external_truth_map(tolerance_s=300.0)
    assert truth_map.get((_PID, 1)) == pytest.approx(1.0)
    assert truth_map.get((_PID, 4)) == pytest.approx(1.0)
    assert truth_map.get((_PID, 7)) == pytest.approx(0.0)
    assert (_PID, 3) not in truth_map
    assert (_PID, 5) not in truth_map
    assert (_PID, 10) not in truth_map

    # NEG-CTRL anti-echo: ADMITTED/SKIPPED decisions with ZERO external truth
    # events -> 0 pairs and echo_rejected > 0 (decision echo never becomes a label).
    tel_echo = tmp_path / "telemetry_echo"
    tel_echo.mkdir(parents=True, exist_ok=True)
    ring_echo = UnifiedArrowRing(capacity=1024)
    _emit_recall(ring_echo, 21, session="sess_echo_a", epoch=t0, top=0.90)
    _emit_recall(ring_echo, 22, session="sess_echo_b", epoch=t0 + 1.0, top=0.10, outcome="skipped")
    ring_echo.flush_wal(tel_echo)
    lake_echo = CognitiveLakehouse(telemetry_dir=tel_echo)
    tbl_echo, stats_echo = lake_echo.extract_external_truth_calibration_pairs(tolerance_s=300.0)
    assert tbl_echo.num_rows == 0
    assert stats_echo["paired"] == 0
    assert stats_echo["echo_rejected"] > 0


# ---------------------------------------------------------------------------
# T2: vectorized read_calibration_pairs(truth_map=...) + no banned pylist
# conversion literals in the audited source.
# ---------------------------------------------------------------------------


def test_v1_t2_read_calibration_pairs_is_vectorized_with_truth_map(tmp_path: Path) -> None:
    from atlas_memory.telemetry.pipeline import TelemetryEngine, read_calibration_pairs
    from atlas_memory.telemetry.schemas import NON_DECISION_REASONS

    # Pinned API stability: the module-level entry keeps the truth_map kwarg.
    assert "truth_map" in inspect.signature(read_calibration_pairs).parameters

    tel = tmp_path / "telemetry"
    tel.mkdir(parents=True, exist_ok=True)
    engine = TelemetryEngine(capacity=1024)
    try:
        ring = engine.arrow_ring
        now = time.time()
        non_decision_reason = sorted(NON_DECISION_REASONS)[0]
        _emit_recall(ring, 101, session="sess_vec", epoch=now - 10.0, top=0.80)  # exact
        _emit_recall(ring, 102, session="sess_vec", epoch=now - 20.0, top=-1.0, threshold=0.30)  # censored_lower
        _emit_recall(ring, 103, session="sess_vec", epoch=now - 30.0, top=-1.0, threshold=0.45, outcome="skipped")  # censored_upper
        _emit_recall(ring, 104, session="sess_vec", epoch=now - 40.0, top=0.90, reason=non_decision_reason)  # NON_DECISION_REASONS
        _emit_recall(ring, 105, session="sess_vec", epoch=now - 50.0, top=0.70)  # no truth -> echo_rejected
        _emit_recall(ring, 106, session="sess_vec", epoch=now - 100_000.0, top=0.60)  # outside window_s
        _emit_recall(ring, 107, session="sess_vec", epoch=now - 60.0, top=0.55)  # duplicate identity
        _emit_recall(ring, 107, session="sess_vec", epoch=now - 60.0, top=0.55)  # duplicate identity (2nd copy)

        truth_map: dict[tuple[int, int], float] = {
            (_PID, 101): 1.0,
            (_PID, 102): 1.0,
            (_PID, 103): 0.0,
            (_PID, 107): 1.0,
        }
        pairs, stats = engine.read_calibration_pairs(str(tel), window_s=100.0, truth_map=truth_map)

        assert stats["used"] == 4, stats
        assert stats["echo_rejected"] == 1, stats
        got = sorted((round(p.score, 6), round(p.label, 6), p.provenance, p.query_type) for p in pairs)
        assert got == [
            (0.3, 1.0, "censored_lower", "prose"),
            (0.45, 0.0, "censored_upper", "prose"),
            (0.55, 1.0, "exact", "prose"),  # deduplicated to ONE pair
            (0.8, 1.0, "exact", "prose"),
        ]
        assert all(p.provenance != "exact" or p.score >= 0.0 for p in pairs)
        assert all(p.label in (0.0, 1.0) for p in pairs)
        # NON_DECISION_REASONS row, echo row and stale-window row never produce pairs.
        assert not any(p.score == pytest.approx(0.90) for p in pairs)
        assert not any(p.score == pytest.approx(0.70) for p in pairs)
        assert not any(p.score == pytest.approx(0.60) for p in pairs)

        # VECTOR 1 hard gate: the audited function source is vector-only.
        # (Literal must not survive anywhere in the source, docstring included -
        # lesson R2-2. The src lane owns the fix; this test only asserts absence.)
        audited_src = inspect.getsource(TelemetryEngine._calibration_from_arrow_table)
        assert "to_pydict" not in audited_src
        assert "to_pylist" not in audited_src
    finally:
        with contextlib.suppress(Exception):
            engine.stop()


# ---------------------------------------------------------------------------
# T3: sleep-path refit on a clean tmp_path -> calibration_artifact.json with a
# real ece and published in-bounds thresholds (UNPUBLISHED_BOOTSTRAP ->
# CALIBRATED).
# ---------------------------------------------------------------------------


def _calibration_state(n_samples: int, published_types: list[str]) -> str:
    """Mirrors the repo's state rule (boot._m_calibration / verifier._calibration_block)."""
    return "CALIBRATED" if (n_samples > 0 and published_types) else "UNPUBLISHED_BOOTSTRAP"


def test_v1_t3_sleep_refit_bootstraps_calibration_artifact_from_external_truth(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from atlas_memory.math.inference import (
        MIN_CALIB_SAMPLES,
        CalibrationEngine,
        refit_calibration_engine,
    )
    from atlas_memory.runtime import rpc_sleep
    from atlas_memory.spec.protocols import bind_calibration_source, get_calibration_source
    from atlas_memory.telemetry.pipeline import TelemetryCalibrationSource, TelemetryEngine

    # Real sleep-path entry (runtime/rpc_sleep.py): the hook derives the echo-free
    # label map from the lakehouse and injects it into the bound CalibrationSource
    # before invoking the refit producer.
    truth_extract = getattr(rpc_sleep, "_external_truth_map", None)
    truth_adapter = getattr(rpc_sleep, "_ExternalTruthCalibrationSource", None)
    assert callable(truth_extract), "sleep path must expose the external truth extraction entry"
    assert truth_adapter is not None, "sleep path must expose the truth-injecting calibration source"

    tel = tmp_path / "telemetry"
    tel.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("ATLAS_TELEMETRY_DIR", str(tel))

    engine = TelemetryEngine(capacity=4096)
    try:
        ring = engine.arrow_ring
        now = time.time()
        n = MIN_CALIB_SAMPLES + 10
        for i in range(n):
            success = (i % 2 == 0)
            # Differentiated scores: high for success=True, low for success=False,
            # so isotonic regression learns a real separating threshold.
            top = 0.78 + 0.002 * (i // 2) if success else 0.14 + 0.004 * (i // 2)
            session = f"sess_{i % 3}"
            epoch = now - 1000.0 + i
            _emit_recall(ring, 881_000 + i, session=session, epoch=epoch, top=top)
            _emit_truth(ring, 882_000 + i, session=session, epoch=epoch + 2.0, positive=success, src="action_outcome")
        assert ring.flush_wal(tel) > 0

        # The sleep hook reads the lakehouse at <engine.base_dir>/telemetry.
        engine_like: Any = type("Vec1SleepEngineStub", (), {"base_dir": tmp_path})()
        truth_map = truth_extract(engine_like)
        assert len(truth_map) >= MIN_CALIB_SAMPLES, len(truth_map)
        assert all(label in (0.0, 1.0) for label in truth_map.values())

        artifact = tmp_path / "calibration_artifact.json"
        assert not artifact.exists()  # clean tmp_path: no pre-existing artifact
        cal = CalibrationEngine(artifact_path=str(artifact), enabled=True)
        assert cal.calibrator is None
        assert _calibration_state(0, []) == "UNPUBLISHED_BOOTSTRAP"

        bound_before = get_calibration_source()
        bind_calibration_source(truth_adapter(TelemetryCalibrationSource(engine), truth_map))
        try:
            res = refit_calibration_engine(cal, str(artifact))  # the real rpc_sleep.py hook entry
        finally:
            bind_calibration_source(bound_before)

        assert res.get("status") == "committed", res
        assert int(res.get("n_samples") or 0) >= MIN_CALIB_SAMPLES
        assert artifact.exists()

        raw = json.loads(artifact.read_text(encoding="utf-8"))
        metrics = raw.get("metrics") or {}
        n_samples = int(metrics.get("n_train", raw.get("n_samples") or 0) or 0)
        assert n_samples >= MIN_CALIB_SAMPLES
        ece = metrics.get("ece_calibrated", raw.get("ece"))
        assert ece is not None
        assert math.isfinite(float(ece))
        assert 0.0 <= float(ece) <= 1.0

        loaded = CalibrationEngine(artifact_path=str(artifact), enabled=True)
        assert loaded.calibrator is not None
        by_type = dict(loaded.calibrator.by_type or {})
        published = [q for q, cfg in by_type.items() if cfg.get("is_published")]
        assert published, raw
        assert _calibration_state(n_samples, published) == "CALIBRATED"
        for q_type in published:
            low, high = CalibrationEngine.HARD_THRESHOLD_BOUNDS.get(q_type, (0.10, 0.90))
            thr = float(loaded.calibrator.get_threshold(q_type))
            assert low - 1e-9 <= thr <= high + 1e-9, (q_type, thr, low, high)
    finally:
        with contextlib.suppress(Exception):
            engine.stop()


# ---------------------------------------------------------------------------
# T4: the record_action_outcome entry drives the PrefetchEngine conformal PID.
# The coupling point is the record_action_outcome entry over the live engine
# (runtime/rpc_handlers.py): engine.prefetch_engine.record_conformal_feedback
# receives covered=bool(success).
# ---------------------------------------------------------------------------


def test_v1_t4_action_outcomes_drive_conformal_pid_homeostasis(tmp_path: Path) -> None:
    import asyncio

    from atlas_memory.cognition.active_sensing import ActiveSensingEngine
    from atlas_memory.cognition.read_pipeline import PrefetchEngine
    from atlas_memory.runtime.rpc_handlers import CausalController
    from atlas_memory.spec.constants import HOMEO_BAND_MAX, HOMEO_BAND_MIN

    prefetch = PrefetchEngine()
    sensing = ActiveSensingEngine()
    # Hand-built real-attribute collaborator (zero mocks): the runtime engine
    # convention is engine.prefetch_engine (runtime/daemon.py, rpc_handlers.py).
    engine_like: Any = type(
        "Vec1EngineStub", (), {"prefetch_engine": prefetch, "active_sensing": sensing, "base_dir": tmp_path},
    )()
    handler = CausalController(engine=engine_like).get_handlers()["record_action_outcome"]

    calls: list[bool] = []
    original_feedback = prefetch.record_conformal_feedback

    def _probe(*, covered: bool) -> float:
        calls.append(bool(covered))
        return original_feedback(covered=bool(covered))  # pass-through to the REAL method

    prefetch.record_conformal_feedback = _probe  # fault injection on the live instance
    try:
        q0 = float(prefetch._conformal_pid.quantile)
        for i in range(8):
            asyncio.run(handler({
                "plan_id": f"vec1-fail-{i}",
                "observed_outcome": "action failed: timeout",
                "success": False,
                "actual_cost": 1.0,
                "action": "retry",
            }))
        assert calls == [False] * 8, calls
        assert prefetch._conformal_pid.steps >= 8
        q_fail = float(prefetch._last_conformal_quantile)
        assert q_fail > q0, (q0, q_fail)
        assert q_fail > HOMEO_BAND_MAX  # misses push the quantile beyond the band ceiling

        n_success = 0
        while float(prefetch._conformal_pid.quantile) >= HOMEO_BAND_MAX and n_success < 80:
            asyncio.run(handler({
                "plan_id": f"vec1-ok-{n_success}",
                "observed_outcome": "action succeeded",
                "success": True,
                "actual_cost": 0.0,
                "action": "retry",
            }))
            n_success += 1
        assert 0 < n_success < 80, n_success
        assert calls[-n_success:] == [True] * n_success
        q_relaxed = float(prefetch._conformal_pid.quantile)
        assert q_relaxed < q_fail
        assert HOMEO_BAND_MIN - 0.02 <= q_relaxed <= HOMEO_BAND_MAX + 1e-9, (
            HOMEO_BAND_MIN, HOMEO_BAND_MAX, q_relaxed,
        )
    finally:
        prefetch.record_conformal_feedback = original_feedback
