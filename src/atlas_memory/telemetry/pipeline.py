"""Ring 4 (telemetry): Zero-Copy Bytes Ring, Background I/O Writer & O(1) Streaming Stats Engine."""
from __future__ import annotations

import asyncio
import atexit
import collections
import contextlib
import contextvars
import math
import os
import statistics
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import msgspec
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from atlas_memory.spec.contracts import CalibrationPairEnvelope
from atlas_memory.spec.events import (
    EVENT_KIND_NAMES,
    OUTCOME_NAMES,
    DiagnosticEvent,
    EventStruct,
    LifecycleEvent,
    ModuleEvent,
    RecallEvent,
    RpcEvent,
    SleepEvent,
    StateTickEvent,
    System2Event,
    WriteEvent,
    make_eid,
)
from atlas_memory.spec.models import CognitiveStateSnapshot
from atlas_memory.spec.paths import (
    resolve_atlas_data_root,
    resolve_default_pid_path,
    resolve_hermes_home,
)
from atlas_memory.spec.protocols import (
    _CALL_ID,
    _SESSION_ID,
    bind_arrow_ring_provider,
    bind_calibration_source,
    current_request_context,
    emit_log_event,
)
from atlas_memory.telemetry.arrow_ring import UnifiedArrowRing, read_lakehouse_table
from atlas_memory.telemetry.schemas import (
    ADVERSE_OUTCOMES,
    BENIGN_OUTCOMES,
    JSON_ENCODER,
    NON_DECISION_REASONS,
    PULSE_KEY_ALIASES,
    SLA_BUDGETS_MS,
    STATE_TENSOR_FIELDS,
    SwallowMetrics,
)

_DAEMON_TELEMETRY_OWNER: bool = False
_CALIBRATION_DECISION_OUTCOMES = pa.array([2, 3], type=pa.int64())  # admitted=2, skipped=3
_CALIBRATION_NON_DECISION_REASONS = pa.array(sorted(NON_DECISION_REASONS), type=pa.string())
_CALIBRATION_QUERY_CODES = np.array([1, 2], dtype=np.int64)
_CALIBRATION_QUERY_NAMES = np.array(["prose", "symbolic"], dtype=object)

# R5-4 T1: per-task external truth signal. The sleep refit runs through the Ring 1
# `read_calibration_pairs` choke-point, which reaches the bound `CalibrationSource` with no
# truth argument; a ContextVar (copied into `asyncio.to_thread` workers) injects the lakehouse
# labels for that one refit WITHOUT mutating the global calibration-source DI slot.
_CALIBRATION_TRUTH_MAP: contextvars.ContextVar[dict[tuple[int, int], float] | None] = contextvars.ContextVar(
    "atlas_calibration_truth_map", default=None
)


def get_calibration_truth_map() -> dict[tuple[int, int], float] | None:
    """Returns the truth map bound to the current task/thread scope (None outside a refit)."""
    return _CALIBRATION_TRUTH_MAP.get()


@contextlib.contextmanager
def calibration_truth_scope(truth_map: dict[tuple[int, int], float] | None) -> Iterator[dict[tuple[int, int], float]]:
    """Binds an explicit external truth map for one refit scope (task/thread local, auto-restored)."""
    bound = dict(truth_map) if truth_map else {}
    token = _CALIBRATION_TRUTH_MAP.set(bound)
    try:
        yield bound
    finally:
        _CALIBRATION_TRUTH_MAP.reset(token)


def _calibration_column(table: pa.Table, name: str, data_type: pa.DataType, null_value: int | float) -> np.ndarray:
    """Reads one table column as numpy with `null_value` substituted for nulls (never materializes rows)."""
    column = pc.fill_null(pc.cast(table.column(name), data_type), pa.scalar(null_value, type=data_type))
    return column.to_numpy(zero_copy_only=False)


def _calibration_truth(
    table: pa.Table, row_indices: np.ndarray, truth_map: dict[tuple[int, int], float] | None
) -> tuple[np.ndarray, np.ndarray]:
    """Hash-joins the selected `(pid, seq_id)` keys onto the external truth signal, vectorized.

    Returns `(present, labels)` aligned with `row_indices`; `present` is False for rows whose
    key is absent from `truth_map` (echo_rejected), while a present NaN/0.5 label stays `present`
    and is rejected later by the strict 0.0/1.0 predicate. A `None` label is stored as an Arrow
    null so it joins the `present=False` (echo) class, exactly like the sequential `is None` check.
    """
    unlabeled = np.zeros(row_indices.size, dtype=np.bool_), np.zeros(row_indices.size, dtype=np.float64)
    if not truth_map or row_indices.size == 0:
        return unlabeled
    try:
        keys = pa.table({
            "pid": pa.array(_calibration_column(table, "pid", pa.int64(), 0)[row_indices], type=pa.int64()),
            "seq_id": pa.array(_calibration_column(table, "seq_id", pa.int64(), 0)[row_indices], type=pa.int64()),
            "row_index": pa.array(row_indices, type=pa.int64()),
        })
        entries = [
            (int(key[0]), int(key[1]), None if value is None else float(value))
            for key, value in truth_map.items()
            if isinstance(key, tuple) and len(key) == 2 and key == (int(key[0]), int(key[1]))
        ]
        signal = pa.table({
            "pid": pa.array([pid for pid, _, _ in entries], type=pa.int64()),
            "seq_id": pa.array([seq for _, seq, _ in entries], type=pa.int64()),
            "label": pa.array([label for _, _, label in entries], type=pa.float64()),
        })
        joined = keys.join(signal, keys=["pid", "seq_id"], join_type="left outer")
        labels = joined.take(pc.sort_indices(joined, sort_keys=[("row_index", "ascending")])).column("label")
    except (TypeError, ValueError, OverflowError, pa.ArrowInvalid, pa.ArrowNotImplementedError) as truth_exc:
        emit_log_event("l2_semantic", "DEBUG", "calibration truth signal unusable (%s); rows stay unlabeled", type(truth_exc).__name__)
        return unlabeled
    present = pc.is_valid(labels).to_numpy(zero_copy_only=False)
    return present, labels.to_numpy(zero_copy_only=False)


def _calibration_query_names(codes: np.ndarray) -> np.ndarray:
    """Maps query-type codes to names vectorized (unknown codes -> empty string)."""
    slots = np.clip(np.searchsorted(_CALIBRATION_QUERY_CODES, codes), 0, _CALIBRATION_QUERY_CODES.size - 1)
    return np.where(_CALIBRATION_QUERY_CODES[slots] == codes, _CALIBRATION_QUERY_NAMES[slots], "")


# V365: WAL growth guards for continuous 48h operation (env-tunable, sane defaults).
COMPACT_INTERVAL_S = max(30.0, float(os.environ.get("ATLAS_TELEMETRY_COMPACT_INTERVAL_S", "900")))
COMPACT_ROW_THRESHOLD = max(1000, int(os.environ.get("ATLAS_TELEMETRY_COMPACT_ROWS", "200000")))

# T2 (Native Columnar Vectorization): DEBUG ingest gate for the Arrow ring.
# Same source of truth as `logging_sink.log_event` uses to decide daemon.log writes:
# the "atlas.agi" logger level. logging_sink registers its `isEnabledFor(DEBUG)`
# predicate here via DI at import time; until then DEBUG counts as inactive
# (fail-closed default: zero DEBUG events in module_events).
_DEBUG_TELEMETRY_GATE: Callable[[], bool] | None = None


def set_debug_telemetry_gate(gate: Callable[[], bool] | None) -> None:
    """DI slot: logging_sink binds its `logger.isEnabledFor(DEBUG)` predicate (T2)."""
    global _DEBUG_TELEMETRY_GATE
    _DEBUG_TELEMETRY_GATE = gate


def _debug_telemetry_active() -> bool:
    gate = _DEBUG_TELEMETRY_GATE
    return bool(gate()) if gate is not None else False


def set_telemetry_daemon_owner(owned: bool = True) -> None:
    """Marks this process as an active AtlasDaemon owning telemetry persistence."""
    global _DAEMON_TELEMETRY_OWNER
    _DAEMON_TELEMETRY_OWNER = bool(owned)


def _is_telemetry_write_allowed(target_dir: Path) -> bool:
    """Prevents non-daemon CLI/test scripts from mutating ~/.hermes/atlas/telemetry/."""
    if os.environ.get("ATLAS_TELEMETRY_DIR", "").strip():
        return True
    prod_tel = (resolve_atlas_data_root() / "telemetry").resolve()
    if target_dir.resolve() != prod_tel:
        return True
    if _DAEMON_TELEMETRY_OWNER:
        return True
    pid_file = resolve_default_pid_path()
    if pid_file.exists():
        try:
            return pid_file.read_text(encoding="utf-8").strip() == str(os.getpid())
        except OSError:
            return False
    return False

WINDOW_S: float = 30.0 * 24.0 * 3600.0
TAIL_BYTES: int = 8 * 1024 * 1024
RING_CAPACITY: int = 8192
RING_BACKPRESSURE_THRESHOLD: int = int(0.95 * RING_CAPACITY)
SWALLOW_DEDUP_CAP: int = 1024


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        if val is None or isinstance(val, bool):
            return default
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _safe_int(val: Any, default: int = 0) -> int:
    try:
        if val is None or isinstance(val, bool):
            return default
        return int(val)
    except (TypeError, ValueError):
        return default


def _col_numpy(tbl: "pa.Table | pa.RecordBatch", name: str, default: Any = None) -> Any:
    """Zero-copy-friendly column read (numpy when contiguous, list fallback for nulls)."""
    if name not in tbl.schema.names:
        return [default] * int(tbl.num_rows)
    try:
        return tbl.column(name).to_numpy(zero_copy_only=False)
    except (pa.ArrowInvalid, pa.ArrowNotImplementedError, OSError, ValueError):
        col = tbl.column(name)
        return [default if v is None else v for v in (col[i].as_py() for i in range(len(col)))]


def _col_list(tbl: "pa.Table | pa.RecordBatch", name: str, default: str) -> list[Any]:
    if name not in tbl.schema.names:
        return [default] * int(tbl.num_rows)
    col = tbl.column(name)
    return [default if v is None else v for v in (col[i].as_py() for i in range(len(col)))]


def _quantile_sorted(sorted_vals: list[float], q: float) -> float | None:
    n = len(sorted_vals)
    if n == 0:
        return None
    if n == 1:
        return round(sorted_vals[0], 3)
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = min(n - 1, lo + 1)
    frac = pos - lo
    return round(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac, 3)


def _window_stats_from_samples(vals: list[float], window_secs: float) -> dict[str, Any]:
    cnt = len(vals)
    ops_per_min = round(cnt / (window_secs / 60.0), 2)
    if cnt == 0:
        return {"ops_per_min": 0.0, "p50_ms": None, "p90_ms": None, "p95_ms": None, "p99_ms": None, "cv_percent": 0.0}
    s_vals = sorted(vals)
    mean_v = sum(s_vals) / cnt
    std_v = statistics.pstdev(s_vals) if cnt > 1 else 0.0
    cv_pct = round((std_v / mean_v) * 100.0, 2) if mean_v > 1e-6 else 0.0
    return {
        "ops_per_min": ops_per_min,
        "p50_ms": _quantile_sorted(s_vals, 0.50),
        "p90_ms": _quantile_sorted(s_vals, 0.90),
        "p95_ms": _quantile_sorted(s_vals, 0.95),
        "p99_ms": _quantile_sorted(s_vals, 0.99),
        "cv_percent": cv_pct,
    }


def _spans_summary_from_reservoirs(span_map: dict[str, dict[str, list[float]]]) -> dict[str, Any]:
    out_spans: dict[str, Any] = {}
    for ev in ("remember", "recall", "sleep"):
        cols = span_map.get(ev)
        if not cols:
            continue
        avg_spans: dict[str, float] = {}
        p50_spans: dict[str, float] = {}
        p95_spans: dict[str, float] = {}
        tot_avg = 0.0
        sla_breaches: list[str] = []
        for col, raw_vals in cols.items():
            if not raw_vals:
                continue
            s_vals = sorted(raw_vals)
            m_val = round(sum(s_vals) / len(s_vals), 3)
            p50_val = _quantile_sorted(s_vals, 0.50) or 0.0
            p95_val = _quantile_sorted(s_vals, 0.95) or 0.0
            avg_spans[col] = m_val
            p50_spans[col] = p50_val
            p95_spans[col] = p95_val
            tot_avg += m_val
            sla = SLA_BUDGETS_MS.get(col)
            if sla is not None and p95_val > sla:
                sla_breaches.append(f"{col} ({p95_val:.1f}ms > {sla:.1f}ms SLA)")
        dom_span = "none"
        dom_pct = 0.0
        if p50_spans:
            dom_col = max(p50_spans, key=lambda k: p50_spans[k])
            tot_p50 = sum(p50_spans.values())
            dom_pct = round((p50_spans[dom_col] / max(tot_p50, 1e-6)) * 100.0, 1)
            dom_span = f"{dom_col} ({dom_pct}%)"
        out_spans[ev] = {
            "avg_spans_ms": avg_spans,
            "p50_spans_ms": p50_spans,
            "p95_spans_ms": p95_spans,
            "dominant_span": dom_span,
            "total_spans_avg_ms": round(tot_avg, 3),
            "bottleneck_diagnosis": {
                "dominant_span": dom_span,
                "dominant_percentage": dom_pct,
                "sla_breaches": sla_breaches,
                "status": "anomaly" if sla_breaches else "nominal",
            },
        }
    return out_spans


class _StreamingAggregator:
    """O(1) incremental RAM aggregator replacing DuckDB OLAP scans on live telemetry."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self.total_events: int = 0
            self.latency_n: int = 0
            self.by_event: dict[str, int] = {}
            self.by_outcome: dict[str, int] = {}
            self.sessions: set[str] = set()
            self.pids: set[int] = set()
            self.all_lat: collections.deque[float] = collections.deque(maxlen=4096)
            self.per_event_cnt: dict[str, int] = {}
            self.per_event_lat: dict[str, collections.deque[float]] = {}
            self.timed_lat: collections.deque[tuple[float, float]] = collections.deque(maxlen=8192)
            self.timed_events: collections.deque[float] = collections.deque(maxlen=8192)
            self.spans_reservoir: dict[str, dict[str, collections.deque[float]]] = {}

    def observe(
        self,
        *,
        event: str,
        outcome: str,
        epoch_s: float,
        session_id: str,
        pid: int,
        latency_ms: float | None,
        spans_ms: dict[str, float] | None,
    ) -> None:
        ev = event or "unknown"
        oc = outcome or "unknown"
        with self._lock:
            self.total_events += 1
            self.by_event[ev] = self.by_event.get(ev, 0) + 1
            self.by_outcome[oc] = self.by_outcome.get(oc, 0) + 1
            self.per_event_cnt[ev] = self.per_event_cnt.get(ev, 0) + 1
            if session_id and len(self.sessions) < 4096:
                self.sessions.add(session_id)
            if pid and len(self.pids) < 1024:
                self.pids.add(pid)
            self.timed_events.append(epoch_s)
            if latency_ms is not None and math.isfinite(latency_ms):
                lat = float(latency_ms)
                self.latency_n += 1
                self.all_lat.append(lat)
                dq = self.per_event_lat.get(ev)
                if dq is None:
                    dq = collections.deque(maxlen=2048)
                    self.per_event_lat[ev] = dq
                dq.append(lat)
                self.timed_lat.append((epoch_s, lat))
            if spans_ms:
                ev_cols = self.spans_reservoir.setdefault(ev, {})
                for col, val in spans_ms.items():
                    if isinstance(val, (int, float)) and math.isfinite(val):
                        c_dq = ev_cols.get(col)
                        if c_dq is None:
                            c_dq = collections.deque(maxlen=1024)
                            ev_cols[col] = c_dq
                        c_dq.append(float(val))

    def snapshot(self, anomalies: dict[str, int], now_s: float | None = None) -> dict[str, Any]:
        ts_now = time.time() if now_s is None else now_s
        with self._lock:
            tot = self.total_events
            by_ev = dict(self.by_event)
            by_oc = dict(self.by_outcome)
            lat_n = self.latency_n
            s_all = sorted(self.all_lat)
            sess_cnt = len(self.sessions)
            pid_cnt = len(self.pids)
            per_ev_copy = {ev: (self.per_event_cnt.get(ev, 0), list(dq)) for ev, dq in self.per_event_lat.items()}
            for ev, cnt in by_ev.items():
                per_ev_copy.setdefault(ev, (cnt, []))
            timed_events = list(self.timed_events)
            timed_lat = list(self.timed_lat)
            spans_copy = {
                ev: {col: list(dq) for col, dq in cols.items()}
                for ev, cols in self.spans_reservoir.items()
            }

        err = by_oc.get("error", 0) + by_oc.get("swallowed", 0)
        blocked = by_oc.get("blocked", 0)

        wins: dict[str, Any] = {}
        for w_name, w_secs in (("1m", 60.0), ("5m", 300.0), ("1h", 3600.0)):
            cutoff = ts_now - w_secs
            ev_cnt = sum(1 for t in timed_events if t >= cutoff)
            lats = [lat for t, lat in timed_lat if t >= cutoff]
            w_stats = _window_stats_from_samples(lats, w_secs)
            w_stats["ops_per_min"] = round(ev_cnt / (w_secs / 60.0), 2)
            wins[w_name] = w_stats

        per_event_q: dict[str, Any] = {}
        for ev_name, (n_tot, raw_lats) in per_ev_copy.items():
            s_ev = sorted(raw_lats)
            n_lat = len(s_ev)
            avg_e = round(sum(s_ev) / n_lat, 3) if n_lat else None
            std_e = statistics.pstdev(s_ev) if n_lat > 1 else 0.0
            cv_e = round((std_e / avg_e) * 100.0, 2) if avg_e and avg_e > 1e-6 else 0.0
            per_event_q[ev_name] = {
                "n": n_tot,
                "n_lat": n_lat,
                "p50_ms": _quantile_sorted(s_ev, 0.50),
                "p90_ms": _quantile_sorted(s_ev, 0.90),
                "p95_ms": _quantile_sorted(s_ev, 0.95),
                "p99_ms": _quantile_sorted(s_ev, 0.99),
                "mean_ms": avg_e,
                "cv_percent": cv_e,
            }

        spans_decomp = _spans_summary_from_reservoirs(spans_copy)
        return {
            "total_events": tot,
            "by_event": by_ev,
            "by_outcome": by_oc,
            "error_rate": err / tot if tot else 0.0,
            "block_rate": blocked / tot if tot else 0.0,
            "latency_p50_ms": _quantile_sorted(s_all, 0.50),
            "latency_p90_ms": _quantile_sorted(s_all, 0.90),
            "latency_p95_ms": _quantile_sorted(s_all, 0.95),
            "latency_p99_ms": _quantile_sorted(s_all, 0.99),
            "latency_n": lat_n,
            "session_count": sess_cnt,
            "pid_count": pid_cnt,
            "windows": wins,
            "anomalies": dict(anomalies),
            "spans_decomposition": spans_decomp,
            "spans": spans_decomp,
            "per_event_quantiles": per_event_q,
            "waterfall_spans": spans_decomp,
            "remember_spans": spans_decomp.get("remember", {}),
            "recall_spans": spans_decomp.get("recall", {}),
            "sleep_spans": spans_decomp.get("sleep", {}),
        }


def _build_cognitive_state_snapshot(tensor: dict[str, Any], raw_inputs: dict[str, Any]) -> CognitiveStateSnapshot:
    """Constructs validated `CognitiveStateSnapshot` prioritizing explicit call values over live sensors."""
    def _pick(key: str, default: Any = None) -> Any:
        if key in raw_inputs and raw_inputs[key] is not None:
            return raw_inputs[key]
        if key in tensor and tensor[key] is not None:
            return tensor[key]
        return default

    prov = str(_pick("telemetry_provenance", "uninitialized") or "uninitialized").strip().lower()
    lp = str(_pick("lifecycle_phase", "") or "").strip().upper()
    default_regime = "COLD_IDLE" if (lp == "BOOT" or prov == "uninitialized") else "CRYSTALLIZED"
    if lp == "BOOT" or prov == "uninitialized":
        regime_raw = "COLD_IDLE"
    else:
        regime_raw = str(_pick("epistemic_regime", default_regime) or default_regime).strip()
        if regime_raw.upper().startswith("EPISTEMICREGIME."):
            regime_raw = regime_raw.split(".", 1)[1]
    cp_cyc_val = _safe_int(_pick("cpof_cycle_count", _pick("cpof_count", 0)), 0)
    cp_tot_raw = _pick("cpof_total_cumulative")
    if cp_tot_raw is None:
        cp_tot_raw = tensor.get("cpof_count", cp_cyc_val) if tensor else cp_cyc_val
    cp_tot_val = _safe_int(cp_tot_raw, cp_cyc_val)
    cp_count_val = cp_cyc_val
    j_cos = round(_safe_float(_pick("jepa_energy_cosine_dist", _pick("jepa_energy", 0.0)), 0.0), 6)
    fe_nats = round(_safe_float(_pick("free_energy_nats", _pick("free_energy_F", 0.0)), 0.0), 6)
    cp_prob = round(_safe_float(_pick("cpof_severity_prob", _pick("cpof_severity", 0.0)), 0.0), 6)
    return CognitiveStateSnapshot(
        ttt_step=_safe_int(_pick("ttt_step", 0), 0),
        ttt_step_energy=round(_safe_float(_pick("ttt_step_energy", 0.0), 0.0), 6),
        ttt_lifetime_energy=round(_safe_float(_pick("ttt_lifetime_energy", 0.0), 0.0), 6),
        jepa_energy=j_cos,
        jepa_energy_cosine_dist=j_cos,
        jepa_divergence=round(_safe_float(_pick("jepa_divergence", 0.0), 0.0), 6),
        query_novelty_cosine_dist=round(_safe_float(_pick("query_novelty_cosine_dist", 0.0), 0.0), 6),
        f_hier_nats=round(_safe_float(_pick("f_hier_nats", 0.0), 0.0), 6),
        vicreg_loss=round(_safe_float(_pick("vicreg_loss", 0.0), 0.0), 6),
        hopfield_energy=round(_safe_float(_pick("hopfield_energy", 0.0), 0.0), 6),
        effective_rank=round(_safe_float(_pick("effective_rank", 1.0), 1.0), 6),
        free_energy_F=fe_nats,
        free_energy_nats=fe_nats,
        epistemic_regime=regime_raw or "CRYSTALLIZED",
        cpof_count=cp_count_val,
        cpof_total_cumulative=cp_tot_val,
        cpof_cycle_count=cp_cyc_val,
        cpof_severity=cp_prob,
        cpof_severity_prob=cp_prob,
        stiefel_ortho_err=_safe_float(_pick("stiefel_ortho_err", 0.0), 0.0),
        stiefel_evr_gain=round(_safe_float(_pick("stiefel_evr_gain", 0.0), 0.0), 6),
        hierarchy_coherence_l0_l1=round(_safe_float(_pick("hierarchy_coherence_l0_l1", 0.0), 0.0), 6),
        hierarchy_coherence_l1_l2=round(_safe_float(_pick("hierarchy_coherence_l1_l2", 0.0), 0.0), 6),
        tau0_delta=round(_safe_float(_pick("tau0_delta", 0.0), 0.0), 6),
        tau1_delta=round(_safe_float(_pick("tau1_delta", 0.0), 0.0), 6),
        tau2_delta=round(_safe_float(_pick("tau2_delta", 0.0), 0.0), 6),
        tau0_norm=round(_safe_float(_pick("tau0_norm", 0.0), 0.0), 6),
        tau1_norm=round(_safe_float(_pick("tau1_norm", 0.0), 0.0), 6),
        tau2_norm=round(_safe_float(_pick("tau2_norm", 0.0), 0.0), 6),
        tau0_sphere_norm=round(_safe_float(_pick("tau0_sphere_norm", _pick("tau0_norm", 0.0)), 0.0), 6),
        tau1_sphere_norm=round(_safe_float(_pick("tau1_sphere_norm", _pick("tau1_norm", 0.0)), 0.0), 6),
        tau2_sphere_norm=round(_safe_float(_pick("tau2_sphere_norm", _pick("tau2_norm", 0.0)), 0.0), 6),
        tau0_barycentric_chord_norm=round(min(1.0, max(0.0, _safe_float(_pick("tau0_barycentric_chord_norm", 0.0), 0.0))), 6),
        tau1_barycentric_chord_norm=round(min(1.0, max(0.0, _safe_float(_pick("tau1_barycentric_chord_norm", 0.0), 0.0))), 6),
        tau2_barycentric_chord_norm=round(min(1.0, max(0.0, _safe_float(_pick("tau2_barycentric_chord_norm", 0.0), 0.0))), 6),
        u_alea_nats=round(max(0.0, _safe_float(_pick("u_alea_nats", 0.0), 0.0)), 6),
        u_epist_nats=round(max(0.0, _safe_float(_pick("u_epist_nats", 0.0), 0.0)), 6),
        u_contra_nats=round(max(0.0, _safe_float(_pick("u_contra_nats", 0.0), 0.0)), 6),
        ttt_step_hash=str(_pick("ttt_step_hash", "") or ""),
        telemetry_provenance=str(_pick("telemetry_provenance", "uninitialized") or "uninitialized"),
    )


def _build_metrics_fields(
    fields: dict[str, Any] | None,
    event: str,
    tensor: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, float], dict[str, Any]]:
    """Extracts event-specific `fields` WITHOUT duplicating 35+ tensor fields owned by `state`.

    Returns `(keep_fields, spans_ms, state_inputs)`.
    """
    keep: dict[str, Any] = {}
    spans_ms_val: dict[str, float] = {}
    state_inputs: dict[str, Any] = {}
    if fields:
        raw_spans = fields.get("spans_ms")
        if raw_spans:
            spans_ms_val = {str(k): round(float(v), 3) for k, v in raw_spans.items() if isinstance(v, (int, float))}
        for k, v in fields.items():
            if k in ("spans_ms", "spans"):
                continue
            canon_k = PULSE_KEY_ALIASES.get(str(k)[:64], str(k)[:64])
            if canon_k in STATE_TENSOR_FIELDS:
                state_inputs[canon_k] = v
                continue
            if isinstance(v, (int, float, bool, str, list)) or hasattr(v, "items") or v is None:
                keep[canon_k] = v
    if "cpof_count" in state_inputs and state_inputs["cpof_count"] is not None and "cpof_cycle_count" not in state_inputs:
        state_inputs["cpof_cycle_count"] = state_inputs["cpof_count"]
    return keep, spans_ms_val, state_inputs


class BulkFlushController:
    """Tier-1/2 pull-based async backpressure for bulk telemetry producers (zero row loss).

    Credits are *pulled*, not pushed: ``await produce(table, batch)`` lands rows in the
    ring through the non-blocking System-1 path (``ring.record_typed_event``, pure
    memory writes, never blocked by I/O) and then takes one of ``max_credits`` segment
    flush credits. A single serial flush lane drains the segments — each flush costs
    ``flush_delay_s`` plus one WAL/Tier-1 shm publication — so a bulk producer is
    throttled to the drain rate (N batches take >= N * ``flush_delay_s``) while
    ``inflight`` never exceeds ``max_credits`` and System-1 ingest latency stays flat.
    ``await drain()`` joins every in-flight segment flush (zero row loss anchor); sync
    callers hook the same controller through ``TelemetryEngine.flush_sync``.
    """

    def __init__(
        self,
        ring: UnifiedArrowRing,
        telemetry_dir: Path | str,
        *,
        max_credits: int = 4,
        flush_delay_s: float = 0.0,
    ) -> None:
        self._ring = ring
        self._telemetry_dir = Path(telemetry_dir)
        self._max_credits = max(1, int(max_credits))
        self._flush_delay_s = max(0.0, float(flush_delay_s))
        self._credits = asyncio.Semaphore(self._max_credits)
        self._lane_lock = asyncio.Lock()
        self._tasks: set[asyncio.Task[int]] = set()
        self._drain_tasks: set[asyncio.Task[int]] = set()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._inflight = 0
        self._inflight_peak = 0
        self._produced_rows = 0
        self._flushed_rows = 0
        self._flush_count = 0
        self._flush_errors = 0
        self._producer_blocked_s = 0.0
        self._table_rows: dict[str, int] = {}
        self._closed = False

    async def produce(self, table_name: str, batch: Sequence[Any]) -> int:
        """Ingests one bulk batch (non-blocking) and schedules one paced segment flush.

        Suspends the producer while ``max_credits`` segment flushes are already in
        flight (pull-based credit); returns the number of rows appended.
        """
        if self._closed:
            raise RuntimeError("BulkFlushController is closed")
        rows = self._ingest(table_name, batch)
        self._loop = asyncio.get_running_loop()
        try:
            await self._pull_credit()
        except asyncio.CancelledError:
            # Producer cancelled at the credit gate: if the acquire already completed,
            # the credit must be returned or the semaphore drains to zero forever.
            with contextlib.suppress(ValueError):
                self._credits.release()
            raise
        task = asyncio.create_task(self._flush_segment(), name=f"atlas-bulk-flush:{table_name}")
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return rows

    async def drain(self) -> int:
        """Joins every in-flight segment flush; returns rows flushed in total."""
        while True:
            pending = [task for task in list(self._tasks) if not task.done()]
            if not pending:
                break
            await asyncio.gather(*pending)
        if self._inflight > 0:
            # Defensive convergence: every held credit must map to a live flush task;
            # release exactly what the counter still owns (never a bare zeroing that
            # would strand semaphore units without returning them).
            for _ in range(self._inflight):
                with contextlib.suppress(ValueError):
                    self._credits.release()
            self._inflight = 0
        return self._flushed_rows

    async def aclose(self) -> None:
        """Drains and closes the controller (idempotent)."""
        await self.drain()
        self._closed = True

    def metrics(self) -> dict[str, Any]:
        """Live controller metrics; ``inflight_peak`` is monotonic (never decreases)."""
        return {
            "max_credits": self._max_credits,
            "inflight": self._inflight,
            "inflight_peak": self._inflight_peak,
            "credits_free": max(0, self._max_credits - self._inflight),
            "produced_rows": self._produced_rows,
            "flushed_rows": self._flushed_rows,
            "flushes": self._flush_count,
            "flush_errors": self._flush_errors,
            "producer_blocked_s": round(self._producer_blocked_s, 6),
            "pending_flush_tasks": len(self._tasks),
            "tables": dict(self._table_rows),
        }

    # -- internals -----------------------------------------------------
    def _ingest(self, table_name: str, batch: Sequence[Any]) -> int:
        if table_name not in self._ring.table_counts():
            raise KeyError(f"Unknown telemetry table: {table_name!r}")
        rows = 0
        for event in batch:
            if hasattr(event, "__struct_fields__"):
                self._ring.record_typed_event(event)  # System-1 append: never blocks on I/O
            else:
                self._ring.record_event(**event)  # type: ignore[arg-type]
            rows += 1
        self._produced_rows += rows
        self._table_rows[table_name] = self._table_rows.get(table_name, 0) + rows
        return rows

    async def _pull_credit(self) -> None:
        started = time.monotonic()
        await self._credits.acquire()  # pull-based: blocks while max_credits are in flight
        self._producer_blocked_s += time.monotonic() - started
        # V365: loop-thread-confined counters — mutation must never suspend, otherwise a
        # cancellation between acquire and increment strands a credit forever.
        self._inflight += 1
        if self._inflight > self._inflight_peak:
            self._inflight_peak = self._inflight

    async def _flush_segment(self) -> int:
        try:
            async with self._lane_lock:
                if self._flush_delay_s > 0.0:
                    await asyncio.sleep(self._flush_delay_s)
                # V365: the segment write (WAL + shm publish, fsync-grade I/O) runs on a
                # worker thread — the event loop keeps ticking for System-1 ingest.
                written = await asyncio.to_thread(self._flush_segment_sync)
            return written
        except (OSError, ValueError, KeyError, RuntimeError, AttributeError, pa.ArrowException) as flush_exc:
            self._flush_errors += 1
            emit_log_event("telemetry.bulk_flush_controller", "ERROR", "flush task failed: %r", flush_exc)
            return 0
        finally:
            # Cancellation-safe release: synchronous bookkeeping only, no await that a
            # CancelledError could interrupt mid-transfer (credits are never leaked).
            self._inflight = max(0, self._inflight - 1)
            try:
                self._credits.release()
            except ValueError as rel_exc:  # already released (defensive over-release guard)
                emit_log_event("telemetry.bulk_flush_controller", "DEBUG", "credit already released: %r", rel_exc)

    def _flush_segment_sync(self) -> int:
        """One durable segment flush: WAL + Tier-1 shm publication inside ``ring.flush_wal``."""
        if not _is_telemetry_write_allowed(self._telemetry_dir):
            return 0
        written = int(self._ring.flush_wal(self._telemetry_dir))
        self._flush_count += 1
        self._flushed_rows += written
        return written

    def request_drain(self) -> None:
        """Sync-side hook for ``TelemetryEngine.flush_sync``: schedules a drain on the controller loop."""
        loop = self._loop
        if self._closed or loop is None or loop.is_closed():
            return
        pending = [task for task in list(self._tasks) if not task.done()]
        if not pending:
            return
        try:
            loop.call_soon_threadsafe(self._ensure_drain_task, tuple(pending))
        except RuntimeError as sched_exc:  # pragma: no cover — loop shutdown race
            emit_log_event(
                "telemetry.bulk_flush_controller",
                "DEBUG",
                "drain scheduling raced with controller loop shutdown: %s",
                sched_exc,
            )

    def _ensure_drain_task(self, pending: tuple[asyncio.Task[int], ...]) -> None:
        if not any(not task.done() for task in pending):
            return
        task = asyncio.get_running_loop().create_task(self.drain())
        task.add_done_callback(self._drain_tasks.discard)
        self._drain_tasks.add(task)


class TelemetryEngine:
    """Encapsulated DI-ready telemetry pipeline with double-buffered bytes ring and background I/O thread."""

    def __init__(self, *, capacity: int = RING_CAPACITY) -> None:
        self._capacity = max(64, int(capacity))
        self._backpressure_threshold = int(0.95 * self._capacity)
        self._buf_lock = threading.Lock()
        self._io_lock = threading.Lock()
        self._homeo_lock = threading.Lock()
        self._sensor_lock = threading.Lock()
        self._swallow_lock = threading.Lock()

        self._arrow_ring = UnifiedArrowRing(capacity=self._capacity)
        self._seq_id: int = 0
        self._lifecycle_phase: str = "RUNTIME"

        self._tensor_source: Callable[[], dict[str, Any]] | None = None
        self._tensor_fails: int = 0
        self._sensors: dict[str, Callable[[], dict[str, Any]]] = {}

        self._window: collections.deque[str] = collections.deque(maxlen=1000)
        self._adverse_ewma: float = 0.0
        self._persisted_ewma: float = 0.0
        self._last_ewma_ts: float = time.monotonic()

        self._anomalies: dict[str, int] = {
            "sink_errors": 0,
            "build_failures": 0,
            "flushed_total": 0,
            "formatting_errors": 0,
            "dropped_events": 0,
            "invalid_pulses": 0,
            "sensor_errors": 0,
        }

        self._agg = _StreamingAggregator()
        self._agg_active_path: str = ""
        self._file_agg_cache_key: tuple[str, int, int] | None = None
        self._file_agg_cache_val: dict[str, Any] | None = None

        self._swallow_sink: Callable[[dict[str, Any]], None] | None = None
        self._swallow_seen: set[tuple[str, str, str]] = set()
        self._swallow_pending: list[bytes] = []
        self._log_event_sink: Callable[[EventStruct], None] | None = None

        # T5 (Tier-1/2 bulk backpressure): optional BulkFlushController attached by
        # the daemon/runtime; flush_sync then drains its in-flight segment flushes.
        self._bulk_controller: BulkFlushController | None = None

        self._flush_wakeup = threading.Event()
        self._writer_stop = threading.Event()
        self._writer_thread: threading.Thread | None = None

    def set_log_event_sink(self, sink: Callable[[EventStruct], None] | None) -> None:
        """Binds formatter callback from `logging_sink.py` without introducing a DAG cycle."""
        self._log_event_sink = sink

    # API:reserved — Tier-1/2 bulk-producer wiring (v366 Multi-Tier Data Bus)
    def attach_bulk_flush_controller(self, controller: BulkFlushController | None) -> None:
        """DI slot (T5): binds a Tier-1/2 bulk producer controller for ``flush_sync`` drain."""
        self._bulk_controller = controller

    def bulk_flush_controller(self) -> BulkFlushController | None:
        return self._bulk_controller

    @staticmethod
    def metrics_enabled() -> bool:
        return os.environ.get("ATLAS_METRICS", "1").lower() not in ("0", "false", "off")

    @property
    def arrow_ring(self) -> UnifiedArrowRing:
        return self._arrow_ring

    @staticmethod
    def telemetry_dir() -> Path:
        override_dir = os.environ.get("ATLAS_TELEMETRY_DIR", "").strip()
        if override_dir:
            return Path(override_dir).expanduser()
        if "ATLAS_METRICS_PATH" in os.environ:
            mp = Path(os.environ["ATLAS_METRICS_PATH"]).expanduser()
            return (mp.parent / "telemetry") if mp.suffix == ".jsonl" else mp
        if "PYTEST_CURRENT_TEST" in os.environ or "pytest" in sys.modules:
            t_dir = Path(tempfile.gettempdir()) / "atlas_test_metrics" / "telemetry"
            t_dir.mkdir(parents=True, exist_ok=True)
            return t_dir
        return resolve_atlas_data_root() / "telemetry"

    @staticmethod
    def half_life_s() -> float:
        try:
            return max(0.001, float(os.environ.get("ATLAS_HALF_LIFE_S", "300.0")))
        except (TypeError, ValueError):
            return 300.0

    def set_lifecycle_phase(self, phase: str) -> None:
        self._lifecycle_phase = str(phase or "RUNTIME").upper()

    def get_lifecycle_phase(self) -> str:
        return self._lifecycle_phase

    def register_sensors(
        self,
        name: str | Callable[[], dict[str, Any]] | None = None,
        getter: Callable[[], dict[str, Any]] | None = None,
    ) -> Callable[[], dict[str, Any]] | None:
        with self._sensor_lock:
            if callable(name) and getter is None:
                prev = self._tensor_source
                self._tensor_source = name
                return prev
            if name is None and getter is None:
                prev = self._tensor_source
                self._tensor_source = None
                return prev
            if getter is None:
                return self._sensors.pop(str(name), None)
            self._sensors[str(name or "_default")] = getter
            return getter

    def clear_sensors(self) -> None:
        with self._sensor_lock:
            self._tensor_source = None
            self._sensors.clear()
            self._tensor_fails = 0

    def collect_tensor(self) -> dict[str, Any]:
        with self._sensor_lock:
            src_primary = self._tensor_source
            sensors = list(self._sensors.items())
        out: dict[str, Any] = {}

        def _read(fn: Any, err_key: str) -> None:
            try:
                data = fn()
                d = data.model_dump() if hasattr(data, "model_dump") else data
                if hasattr(d, "items"):
                    out.update(d)
                else:
                    self._tensor_fails += 1
                    out[err_key] = f"non-dict:{type(data).__name__}"
            except (OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                self._tensor_fails += 1
                self._anomalies["sensor_errors"] += 1
                # Sensor failures are expected to be partial telemetry degradation, not
                # unhandled product swallows: preserve the counter and payload evidence,
                # and route the exception to the diagnostic event stream only. Writing a
                # swallow-ledger entry here falsely classified expected sensor isolation
                # as hidden exception flow and polluted the production proof ledger.
                emit_log_event(
                    "telemetry.pipeline",
                    "WARNING",
                    "Sensor read failed (partial telemetry retained): %s",
                    exc,
                    fields={"sensor": err_key, "exception_type": type(exc).__name__},
                )
                out[err_key] = repr(exc)[:160]

        if src_primary is not None:
            _read(src_primary, "tensor_source_error")
            if self._tensor_fails > 0:
                out["tensor_fails"] = self._tensor_fails
        for name, fn in sensors:
            _read(fn, f"tensor_source_error_{name}")
        return out

    def homeostasis_update(self, outcome: str) -> None:
        now = time.monotonic()
        hl = self.half_life_s()
        adverse = outcome in ADVERSE_OUTCOMES
        benign = outcome in BENIGN_OUTCOMES
        with self._homeo_lock:
            self._window.append(outcome)
            dt = max(0.0, now - self._last_ewma_ts)
            self._last_ewma_ts = now
            decay = 0.5 ** (dt / hl)
            self._adverse_ewma = min(50.0, self._adverse_ewma * decay + (1.0 if adverse else 0.0))
            self._persisted_ewma = min(50.0, self._persisted_ewma * decay + (1.0 if benign else 0.0))

    def reset_homeostasis(self) -> None:
        with self._homeo_lock:
            self._window.clear()
            self._adverse_ewma = 0.0
            self._persisted_ewma = 0.0
            self._last_ewma_ts = time.monotonic()

    def reset_anomalies(self) -> None:
        for k in self._anomalies:
            self._anomalies[k] = 0

    def get_homeostasis_metrics(self) -> dict[str, Any]:
        with self._homeo_lock:
            window = list(self._window)
            adv_ewma = self._adverse_ewma
            per_ewma = self._persisted_ewma
        window_n = len(window)
        window_adverse = sum(1 for o in window if o in ADVERSE_OUTCOMES)
        mass = adv_ewma + per_ewma
        rate = (adv_ewma / mass) if mass > 1e-9 else 0.0
        ent = -(rate * math.log2(rate) + (1.0 - rate) * math.log2(1.0 - rate)) if 0.0 < rate < 1.0 else 0.0
        return {
            "block_error_rate": (window_adverse / window_n) if window_n else 0.0,
            "adverse_half_life_rate": round(rate, 6),
            "cognitive_entropy": round(ent, 6),
            "adverse_ewma": round(adv_ewma, 6),
            "persisted_ewma": round(per_ewma, 6),
            "half_life_s": self.half_life_s(),
            "window_size": window_n,
            "ring_depth": min(int(self._arrow_ring.live_row_count()), self._capacity),
            "ring_capacity": self._capacity,
            "ring_unflushed": int(self._arrow_ring.pending_wal_rows()),
            "sink_errors": self._anomalies["sink_errors"],
            "build_failures": self._anomalies["build_failures"],
            "formatting_errors": self._anomalies["formatting_errors"],
            "dropped_events": self._anomalies["dropped_events"],
            "invalid_pulses": self._anomalies["invalid_pulses"],
            "seq_id": self._seq_id,
        }

    def reset_ring(self) -> None:
        self._arrow_ring.reset()
        self._agg.reset()

    def emit_event(self, event: EventStruct, *, emit_log: bool = True) -> None:
        """Single-source emission: writes identical `eid`/`cid`/`outcome`/`spans` to ArrowRing AND daemon.log."""
        if isinstance(event, ModuleEvent):
            if str(event.level or "").strip().lower() == "debug" and not _debug_telemetry_active():
                return
        elif isinstance(event, DiagnosticEvent):
            if str(event.severity or "").strip().lower() == "debug" and not _debug_telemetry_active():
                return
        ctx = current_request_context()
        eff_eid = event.eid or make_eid()
        eff_cid = event.cid if (event.cid and event.cid != "00000000") else (ctx.cid or _CALL_ID.get() or "00000000")
        eff_pid = event.pid if event.pid else os.getpid()
        eff_mono = event.mono_ns if event.mono_ns else time.monotonic_ns()
        eff_epoch = event.epoch_s if event.epoch_s else round(time.time(), 3)
        eff_sid = (
            event.session_id
            if (event.session_id and event.session_id != "hermes_default")
            else (ctx.session_id or _SESSION_ID.get() or "hermes_default")
        )
        if (
            eff_eid != event.eid
            or eff_cid != event.cid
            or eff_pid != event.pid
            or eff_mono != event.mono_ns
            or eff_epoch != event.epoch_s
            or eff_sid != event.session_id
        ):
            event = msgspec.structs.replace(
                event,
                eid=eff_eid,
                cid=eff_cid,
                pid=eff_pid,
                mono_ns=eff_mono,
                epoch_s=eff_epoch,
                session_id=eff_sid,
            )

        if self.metrics_enabled():
            try:
                if isinstance(event, WriteEvent):
                    ev_kind = event.event_kind or "remember"
                    outcome_str = event.outcome or "persisted"
                    lat_val: float | None = float(event.latency_ms)
                    wsp = event.spans
                    spans_dict: dict[str, float] | None = {
                        "nlp": wsp.span_nlp_ms,
                        "arbitrate": wsp.span_arbitrate_ms,
                        "onnx_enc": wsp.span_onnx_enc_ms,
                        "kv_wal": wsp.span_kv_wal_ms,
                        "usearch_hnsw": wsp.span_usearch_ms,
                        "ladybug_graph": wsp.span_ladybug_ms,
                        "cpof_rx": wsp.span_cpof_ms,
                    }
                    lp_phase = self._lifecycle_phase
                elif isinstance(event, RecallEvent):
                    ev_kind = "recall"
                    outcome_str = event.outcome or "admitted"
                    lat_val = float(event.latency_ms)
                    rsp = event.spans
                    spans_dict = {
                        "onnx_q": rsp.span_onnx_q_ms,
                        "gather_candidates": rsp.span_gather_ms,
                        "score_bm25": rsp.span_bm25_ms,
                        "tensor_fuse_cpp23": rsp.span_fuse_ms,
                        "gate": rsp.span_gate_ms,
                        "mcts": rsp.span_mcts_ms,
                        "knapsack": rsp.span_knapsack_ms,
                    }
                    lp_phase = self._lifecycle_phase
                elif isinstance(event, System2Event):
                    ev_kind = "what_if"
                    outcome_str = event.outcome or "admitted"
                    lat_val = float(event.latency_ms)
                    spans_dict = None
                    lp_phase = self._lifecycle_phase
                elif isinstance(event, SleepEvent):
                    ev_kind = "sleep"
                    outcome_str = event.outcome or "consolidated"
                    lat_val = float(event.latency_ms)
                    ssp = event.spans
                    spans_dict = {
                        "introspection": ssp.span_introspection_ms,
                        "nrem": ssp.span_nrem_ms,
                        "rem1": ssp.span_rem1_ms,
                        "rem2": ssp.span_rem2_ms,
                        "orphan_gc": ssp.span_orphan_gc_ms,
                        "wal": ssp.span_wal_ms,
                    }
                    lp_phase = "SLEEP"
                elif isinstance(event, StateTickEvent):
                    ev_kind = event.event_kind or "cognitive_pulse"
                    outcome_str = "ok"
                    lat_val = None
                    spans_dict = None
                    lp_phase = event.lifecycle_phase or self._lifecycle_phase
                elif isinstance(event, RpcEvent):
                    ev_kind = f"rpc_{event.method}" if event.method else "rpc"
                    outcome_str = event.outcome or ("ok" if event.status == "ok" else "error")
                    lat_val = float(event.latency_ms)
                    spans_dict = None
                    lp_phase = self._lifecycle_phase
                elif isinstance(event, ModuleEvent):
                    ev_kind = event.event_kind or "module_event"
                    outcome_str = event.outcome or "ok"
                    lat_val = None
                    spans_dict = None
                    lp_phase = self._lifecycle_phase
                elif isinstance(event, DiagnosticEvent):
                    ev_kind = f"diag_{event.code}" if event.code else "diag"
                    outcome_str = event.outcome or "ok"
                    lat_val = None
                    spans_dict = None
                    lp_phase = self._lifecycle_phase
                else:
                    ev_kind = "subsystem_boot"
                    outcome_str = event.outcome or "ok"
                    lat_val = float(event.duration_ms)
                    spans_dict = None
                    lp_phase = "BOOT"

                st_tick: StateTickEvent | None = None
                if not isinstance(event, (StateTickEvent, LifecycleEvent, RpcEvent, ModuleEvent, DiagnosticEvent)):
                    tensor = self.collect_tensor()
                    state_overrides: dict[str, Any] = {"lifecycle_phase": lp_phase}
                    if isinstance(event, RecallEvent):
                        if event.cpof_severity_prob is not None:
                            state_overrides["cpof_severity_prob"] = float(event.cpof_severity_prob)
                        if event.u_alea_nats is not None:
                            state_overrides["u_alea_nats"] = float(event.u_alea_nats)
                        if event.u_epist_nats is not None:
                            state_overrides["u_epist_nats"] = float(event.u_epist_nats)
                        if event.u_contra_nats is not None:
                            state_overrides["u_contra_nats"] = float(event.u_contra_nats)
                    elif isinstance(event, System2Event):
                        if event.cpof_severity_prob is not None:
                            state_overrides["cpof_severity_prob"] = float(event.cpof_severity_prob)
                    snap = _build_cognitive_state_snapshot(tensor, state_overrides)
                    st_tick = StateTickEvent(
                        eid=eff_eid,
                        cid=eff_cid,
                        pid=eff_pid,
                        session_id=eff_sid,
                        subsystem=event.subsystem,
                        lifecycle_phase=lp_phase,
                        event_kind=ev_kind,
                        regime=snap.epistemic_regime,
                        ttt_step=snap.ttt_step,
                        ttt_step_energy=snap.ttt_step_energy,
                        ttt_lifetime_energy=snap.ttt_lifetime_energy,
                        jepa_cosine_dist=snap.jepa_energy_cosine_dist,
                        jepa_divergence=snap.jepa_divergence,
                        query_novelty_dist=snap.query_novelty_cosine_dist,
                        f_hier_nats=snap.f_hier_nats,
                        vicreg_loss=snap.vicreg_loss,
                        hopfield_energy=snap.hopfield_energy,
                        effective_rank=snap.effective_rank,
                        free_energy_nats=snap.free_energy_nats,
                        cpof_count=snap.cpof_cycle_count,
                        cpof_severity_prob=snap.cpof_severity_prob,
                        stiefel_ortho_err=snap.stiefel_ortho_err,
                        stiefel_evr_gain=snap.stiefel_evr_gain,
                        coh_l0_l1=snap.hierarchy_coherence_l0_l1,
                        coh_l1_l2=snap.hierarchy_coherence_l1_l2,
                        tau0_delta=snap.tau0_delta,
                        tau1_delta=snap.tau1_delta,
                        tau2_delta=snap.tau2_delta,
                        tau0_chord=snap.tau0_barycentric_chord_norm,
                        tau1_chord=snap.tau1_barycentric_chord_norm,
                        tau2_chord=snap.tau2_barycentric_chord_norm,
                        u_alea_nats=snap.u_alea_nats,
                        u_epist_nats=snap.u_epist_nats,
                        u_contra_nats=snap.u_contra_nats,
                        mono_ns=eff_mono,
                        epoch_s=eff_epoch,
                    )

                with self._buf_lock:
                    self._seq_id += 1
                    seq_val = self._seq_id

                self._arrow_ring.record_typed_event(event, seq_id=seq_val, state_tick=st_tick)
                if self._arrow_ring.pending_wal_rows() >= self._backpressure_threshold:
                    # V365: the threshold is a trigger, not decoration - hand the backlog
                    # to the background writer now, not at the next 0.25s poll tick.
                    self._flush_wakeup.set()

                if isinstance(event, (ModuleEvent, DiagnosticEvent)):
                    if outcome_str in ADVERSE_OUTCOMES:
                        self.homeostasis_update(outcome_str)
                elif not isinstance(event, RpcEvent):
                    cur_path = str(self.telemetry_dir())
                    if self._agg_active_path and self._agg_active_path != cur_path:
                        self._agg.reset()
                    self._agg_active_path = cur_path
                    self._agg.observe(
                        event=ev_kind,
                        outcome=outcome_str,
                        epoch_s=eff_epoch,
                        session_id=eff_sid,
                        pid=eff_pid,
                        latency_ms=lat_val,
                        spans_ms=spans_dict,
                    )
                    self.homeostasis_update(outcome_str)
            except (OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError, msgspec.ValidationError) as build_exc:
                self._anomalies["build_failures"] += 1
                if os.environ.get("ATLAS_METRICS_FAIL_LOUD", "") == "1":
                    raise
                if self._anomalies["build_failures"] <= 3 or self._anomalies["build_failures"] % 100 == 0:
                    sys.stderr.write(
                        f"[ERROR] sub=telemetry.pipeline.event_build fail={self._anomalies['build_failures']} err={build_exc!r}\n"
                    )

        if emit_log and self._log_event_sink is not None:
            self._log_event_sink(event)

    def emit(
        self,
        event: str,
        outcome: str,
        subsystem: str = "",
        latency_ms: float | None = None,
        fields: dict[str, Any] | None = None,
        *,
        eid: str | None = None,
        cid: str | None = None,
    ) -> None:
        """Records telemetry strictly into SoA UnifiedArrowRing (zero legacy JSONL emission)."""
        if not self.metrics_enabled():
            return
        try:
            tensor = self.collect_tensor()
            keep, spans_ms_val, state_inputs = _build_metrics_fields(fields, event, tensor=tensor)
            state_inputs["lifecycle_phase"] = self._lifecycle_phase
            ctx = current_request_context()
            raw_sid = (keep.get("session_id") if keep else None) or ctx.session_id or _SESSION_ID.get() or os.environ.get("ATLAS_SESSION", "")
            eff_sid = str(raw_sid).strip() if raw_sid and str(raw_sid).strip() else "hermes_default"
            keep["session_id"] = eff_sid
            state_snap = _build_cognitive_state_snapshot(tensor, state_inputs)
            now_epoch = round(time.time(), 3)
            now_mono = time.monotonic_ns()
            pid = os.getpid()
            eff_eid = str(eid or (keep.get("eid") if keep else None) or make_eid())
            eff_cid = str(cid or (ctx.cid if ctx.cid and ctx.cid != "00000000" else (_CALL_ID.get() or "00000000")))
            state_dict = msgspec.to_builtins(state_snap)

            with self._buf_lock:
                self._seq_id += 1
                seq_val = self._seq_id

            self._arrow_ring.record_event(
                pid=pid,
                seq_id=seq_val,
                eid=eff_eid,
                cid=eff_cid,
                mono_ns=now_mono,
                epoch_s=now_epoch,
                lifecycle_phase=self._lifecycle_phase,
                event=event,
                outcome=outcome,
                session_id=eff_sid,
                latency_ms=float(latency_ms) if latency_ms is not None else None,
                spans_ms=spans_ms_val if spans_ms_val else None,
                state=state_dict,
                fields=keep if keep else None,
            )

            cur_path = str(self.telemetry_dir())
            if self._agg_active_path and self._agg_active_path != cur_path:
                self._agg.reset()
            self._agg_active_path = cur_path
            self._agg.observe(
                event=event,
                outcome=outcome,
                epoch_s=now_epoch,
                session_id=eff_sid,
                pid=pid,
                latency_ms=float(latency_ms) if latency_ms is not None else None,
                spans_ms=spans_ms_val if spans_ms_val else None,
            )
            self.homeostasis_update(outcome)
        except (OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError, msgspec.ValidationError) as build_exc:
            self._anomalies["build_failures"] += 1
            if os.environ.get("ATLAS_METRICS_FAIL_LOUD", "") == "1":
                raise
            if self._anomalies["build_failures"] <= 3 or self._anomalies["build_failures"] % 100 == 0:
                sys.stderr.write(
                    f"[ERROR] sub=telemetry.pipeline.event_build fail={self._anomalies['build_failures']} err={build_exc!r}\n"
                )

    def flush_sync(self, max_batch: int = 512, *, telemetry_dir: Path | str | None = None) -> int:
        """Flushes UnifiedArrowRing records into Arrow IPC WAL and drains swallow ledger.

        `telemetry_dir` overrides the write target for one flush (isolated `base_dir/telemetry`
        during a sleep cycle); without it the engine's resolved telemetry dir is used.
        """
        del max_batch
        swallow_drained: list[bytes] = []
        with self._swallow_lock:
            if self._swallow_pending:
                swallow_drained = self._swallow_pending
                self._swallow_pending = []

        if swallow_drained:
            self._write_swallow_batch(swallow_drained)

        arrow_flushed = 0
        t_dir = Path(telemetry_dir) if telemetry_dir is not None else self.telemetry_dir()
        if _is_telemetry_write_allowed(t_dir):
            try:
                arrow_flushed = self._arrow_ring.flush_wal(t_dir)
            except OSError as arrow_exc:
                self._anomalies["sink_errors"] += 1
                sys.stderr.write(f"[ERROR] sub=telemetry.arrow_wal.flush err={arrow_exc!r}\n")

        # T5: a bound BulkFlushController drains its in-flight segment flushes on the
        # sync path too (credits are pulled by its own loop; never block here).
        bulk = self._bulk_controller
        if bulk is not None:
            bulk.request_drain()

        self._anomalies["flushed_total"] += arrow_flushed
        return arrow_flushed

    def _write_swallow_batch(self, batch: list[bytes]) -> None:
        spath = self.default_swallow_ledger_path()
        try:
            spath.parent.mkdir(parents=True, exist_ok=True)
            with spath.open("ab") as fh:
                fh.write(b"".join(batch))
        except OSError as file_exc:
            self._anomalies["sink_errors"] += 1
            sys.stderr.write(f"[WARN] sub=telemetry.swallow_ledger path={spath} err={file_exc!r}\n")

    def _ensure_writer_started(self) -> None:
        if self._writer_thread is not None and self._writer_thread.is_alive():
            return
        self._writer_stop.clear()
        th = threading.Thread(target=self._writer_loop, name="atlas_telemetry_writer", daemon=True)
        th.start()
        self._writer_thread = th

    def _writer_loop(self) -> None:
        last_compact = time.time()
        while not self._writer_stop.is_set():
            self._flush_wakeup.wait(timeout=0.25)
            self._flush_wakeup.clear()
            while self.flush_sync(max_batch=2048) > 0:
                if self._writer_stop.is_set():
                    break
            now = time.time()
            pending = self._arrow_ring.pending_wal_rows()
            if pending >= COMPACT_ROW_THRESHOLD or (pending > 0 and now - last_compact >= COMPACT_INTERVAL_S):
                # V365: bounded WAL growth over 48h horizons - consolidation runs on the
                # writer thread only and its I/O failure never kills the flush loop.
                last_compact = now
                try:
                    self.compact_to_parquet()
                except OSError as compact_exc:
                    self._anomalies["sink_errors"] += 1
                    emit_log_event(
                        "telemetry.pipeline.writer", "WARNING", "wal auto-compaction failed: %s", compact_exc
                    )
        self.flush_sync(max_batch=100_000)

    def compact_to_parquet(self) -> dict[str, int]:
        t_dir = self.telemetry_dir()
        if not _is_telemetry_write_allowed(t_dir):
            return {}
        return self._arrow_ring.compact_to_parquet(t_dir)

    def stop(self) -> None:
        self._writer_stop.set()
        self._flush_wakeup.set()
        if self._writer_thread is not None and self._writer_thread.is_alive():
            self._writer_thread.join(timeout=2.0)
        self.flush_sync(max_batch=1_000_000)
        try:
            self.compact_to_parquet()
        except OSError:
            self._anomalies["sink_errors"] += 1

    async def sink_worker(self, interval_s: float = 0.25) -> None:
        """Asyncio coordinator waking dedicated background writer thread (zero event-loop fsync blocking)."""
        self._ensure_writer_started()
        try:
            while True:
                await asyncio.sleep(interval_s)
                self._flush_wakeup.set()
        except asyncio.CancelledError:
            await asyncio.to_thread(self.flush_sync, 100_000)
            raise

    @staticmethod
    def _scan_arrow_metrics(tel_dir: Path, anomalies: dict[str, int]) -> dict[str, Any]:
        agg = _StreamingAggregator()
        tbl_st = read_lakehouse_table(tel_dir, "state_ticks")
        if tbl_st.num_rows > 0:
            meta_by_pk: dict[tuple[int, int], tuple[str, str, float | None]] = {}
            for tbl_name in ("ops_recall", "ops_system2", "ops_write", "ops_sleep"):
                sub = read_lakehouse_table(tel_dir, tbl_name)
                if sub.num_rows == 0:
                    continue
                pids_s = _col_numpy(sub, "pid")
                seqs_s = _col_numpy(sub, "seq_id")
                ocs_s = _col_numpy(sub, "outcome", default=1)
                sids_s = _col_list(sub, "session_id", "hermes_default")
                lats_s = _col_numpy(sub, "latency_ms", default=None)
                for pv, sv, ov, sidv, lv in zip(pids_s, seqs_s, ocs_s, sids_s, lats_s, strict=False):
                    pk = (_safe_int(pv, 0), _safe_int(sv, 0))
                    oc_s = OUTCOME_NAMES.get(_safe_int(ov, 1), "ok") if ov is not None else "ok"
                    sid_s = str(sidv or "hermes_default")
                    lat_f = float(lv) if lv is not None else None
                    meta_by_pk[pk] = (oc_s, sid_s, lat_f)

            ev_k_arr = _col_numpy(tbl_st, "event_kind")
            ep_v_arr = _col_numpy(tbl_st, "epoch_s")
            pid_v_arr = _col_numpy(tbl_st, "pid")
            seq_v_arr = _col_numpy(tbl_st, "seq_id")
            for ev_k, ep_v, pid_v, seq_v in zip(
                ev_k_arr, ep_v_arr, pid_v_arr, seq_v_arr, strict=False
            ):
                p_int = _safe_int(pid_v, 0)
                s_int = _safe_int(seq_v, 0)
                oc_s, sid_s, lat_f = meta_by_pk.get((p_int, s_int), ("ok", "hermes_default", None))
                agg.observe(
                    event=EVENT_KIND_NAMES.get(_safe_int(ev_k, 0), "unknown"),
                    outcome=oc_s,
                    epoch_s=float(ep_v or 0.0),
                    session_id=sid_s,
                    pid=p_int,
                    latency_ms=lat_f,
                    spans_ms=None,
                )
        return agg.snapshot(anomalies)

    def aggregate_metrics(self, path: str | None = None) -> dict[str, Any]:
        """O(1) RAM aggregator for active daemon telemetry, or Arrow/Parquet scan for offline lakehouse dirs."""
        target_dir = Path(path) if path is not None else self.telemetry_dir()
        if target_dir.suffix.lower() == ".jsonl":
            target_dir = target_dir.parent / "telemetry"
        if path is None and self._agg.total_events > 0 and self._agg_active_path == str(target_dir):
            return self._agg.snapshot(self._anomalies)
        if not ((target_dir / "wal").is_dir() or (target_dir / "parquet").is_dir()):
            return self._agg.snapshot(self._anomalies)
        return self._scan_arrow_metrics(target_dir, self._anomalies)

    def read_telemetry_window(
        self,
        window_s: float = 900.0,
        path: str | None = None,
        max_records: int = 4096,
    ) -> list[dict[str, Any]]:
        """Reads telemetry window strictly from RAM UnifiedArrowRing or Arrow/Parquet lakehouse (zero JSONL)."""
        horizon = time.time() - float(window_s)
        batch_rec: pa.RecordBatch | pa.Table | None = None
        batch_st: pa.RecordBatch | pa.Table | None = None
        if path is None:
            ram_st = self._arrow_ring.to_arrow("state_ticks", last_n=int(max_records))
            if ram_st.num_rows > 0:
                batch_st = ram_st
                batch_rec = self._arrow_ring.to_arrow("ops_recall", last_n=int(max_records))
        if batch_st is None:
            tel_dir = Path(path) if path is not None else self.telemetry_dir()
            if tel_dir.suffix.lower() == ".jsonl":
                tel_dir = tel_dir.parent / "telemetry"
            if not ((tel_dir / "wal").is_dir() or (tel_dir / "parquet").is_dir()):
                return []
            tbl_st = read_lakehouse_table(tel_dir, "state_ticks")
            if tbl_st.num_rows == 0:
                return []
            batch_st = tbl_st.slice(max(0, tbl_st.num_rows - int(max_records)))
            batch_rec = read_lakehouse_table(tel_dir, "ops_recall")

        rec_pruned: dict[int, float] = {}
        if batch_rec is not None and batch_rec.num_rows > 0:
            pruned_seq = _col_numpy(batch_rec, "seq_id")
            pruned_val = _col_numpy(batch_rec, "tokens_pruned")
            for sid_v, pr_v in zip(pruned_seq, pruned_val, strict=False):
                rec_pruned[int(sid_v)] = float(pr_v or 0.0)
        seq_arr = _col_numpy(batch_st, "seq_id")
        ep_arr = _col_numpy(batch_st, "epoch_s")
        jd_arr = _col_numpy(batch_st, "jepa_divergence")
        qn_arr = _col_numpy(batch_st, "query_novelty_dist")
        cp_arr = _col_numpy(batch_st, "cpof_severity_prob")
        rows_out: list[dict[str, Any]] = []
        for seq_v, ep_v, jd_v, qn_v, cp_v in zip(
            seq_arr, ep_arr, jd_arr, qn_arr, cp_arr, strict=False
        ):
            if float(ep_v) < horizon:
                continue
            flds_r: dict[str, Any] = {}
            sq = int(seq_v)
            if sq in rec_pruned:
                flds_r["tokens_pruned"] = rec_pruned[sq]
            rows_out.append({
                "epoch_s": float(ep_v),
                "seq_id": sq,
                "state": {
                    "jepa_divergence": float(jd_v),
                    "query_novelty_cosine_dist": float(qn_v),
                    "cpof_severity_prob": float(cp_v),
                },
                "fields": flds_r,
            })
        return rows_out

    @staticmethod
    def default_swallow_ledger_path() -> Path:
        """Ledger path with production isolation: env override > ATLAS_DIR-scoped root >
        HERMES_HOME fallback. Resolved at call time so a test (or an operator) that
        repoints ATLAS_DIR can never append to the live ``~/.hermes`` ledger through a
        config object cached earlier in the process."""
        override = os.environ.get("ATLAS_SWALLOW_LEDGER", "").strip()
        if override:
            return Path(override).expanduser()
        try:
            return resolve_atlas_data_root() / "swallow_ledger.jsonl"
        except (AttributeError, KeyError, RuntimeError, TypeError, OSError) as exc:
            emit_log_event("telemetry.swallow", "WARNING", "resolve_atlas_data_root failed for swallow ledger: %s", exc)
            return resolve_hermes_home() / "atlas" / "swallow_ledger.jsonl"

    def set_swallow_sink(self, sink: Callable[[dict[str, Any]], None] | None) -> None:
        with self._swallow_lock:
            self._swallow_sink = sink

    def reset_swallow_state(self) -> None:
        with self._swallow_lock:
            self._swallow_seen.clear()
            self._swallow_pending.clear()
            self._swallow_sink = None

    def record_swallow(self, module: str, key: str, exc: BaseException | None) -> None:
        """Records evidenced exception swallow with dedup; routes writes off hot path."""
        try:
            exc_type = type(exc).__name__ if exc is not None else "Unknown"
            sig = (str(module), str(key), exc_type)
            sink: Callable[[dict[str, Any]], None] | None = None
            with self._swallow_lock:
                already_seen = sig in self._swallow_seen
                if not already_seen:
                    if len(self._swallow_seen) >= SWALLOW_DEDUP_CAP:
                        self._swallow_seen.clear()
                    self._swallow_seen.add(sig)
                    sink = self._swallow_sink
            if already_seen:
                emit_log_event("l2_semantic", "DEBUG", "swallow repeats suppressed (dedupe): %s key=%s %s", module, key, exc_type)
                return
            exc_msg = str(exc)[:500] if exc is not None else ""
            emit_log_event("l2_semantic", "WARNING", "Swallowed exception (evidenced) in %s (key=%s): %s: %s", module, key, exc_type, exc_msg)
            env = SwallowMetrics(module=str(module), key=str(key), exc_type=exc_type, exc_msg=exc_msg, ts=time.time())
            if sink is not None:
                try:
                    sink(msgspec.to_builtins(env))
                except (OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as sink_exc:
                    emit_log_event("l2_semantic", "WARNING", "swallow sink failed for %s key=%s: %s", module, key, sink_exc)
                return
            line = JSON_ENCODER.encode(env) + b"\n"
            with self._swallow_lock:
                self._swallow_pending.append(line)
            if self._writer_thread is not None and self._writer_thread.is_alive():
                self._flush_wakeup.set()
            else:
                with self._swallow_lock:
                    batch = self._swallow_pending
                    self._swallow_pending = []
                if batch:
                    self._write_swallow_batch(batch)
        except (OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as outer_exc:
            emit_log_event("l2_semantic", "WARNING", "record_swallow internal failure in %s key=%s: %s", module, key, outer_exc)

    def _calibration_from_arrow_table(
        self,
        tbl: pa.Table,
        *,
        window_s: float,
        max_records: int,
        truth_map: dict[tuple[int, int], float] | None = None,
    ) -> tuple[list[CalibrationPairEnvelope], dict[str, int]]:
        """Builds calibration pairs ONLY from rows with an explicit external truth signal.

        V365+ anti-echo-chamber contract: the gate decision (`outcome` admitted/skipped)
        is the system's own verdict and can never serve as its label. A row contributes a
        pair only when `truth_map[(pid, seq_id)]` supplies an independent 0.0/1.0 signal;
        every decision row without one is counted in `echo_rejected` instead of silently
        receiving a synthetic label.

        Columnar implementation: window, decision, gate-reason, truth-join, label and
        score predicates run as vectorized numpy/pyarrow.compute masks over the bounded
        tail slice; pairs emerge in chronological order without a per-row pass.
        """
        pairs: list[CalibrationPairEnvelope] = []
        stats: dict[str, int] = {"records": 0, "used": 0, "dropped": 0, "bad_lines": 0, "missing": 0, "echo_rejected": 0}
        total_rows = int(tbl.num_rows)
        if total_rows == 0:
            return pairs, stats
        required = ("outcome", "epoch_s", "gate_threshold", "gate_top_score", "gate_reason", "query_type", "pid", "seq_id")
        absent = [name for name in required if name not in tbl.schema.names]
        if absent:
            emit_log_event("l2_semantic", "DEBUG", "calibration skip: arrow table lacks columns: %s", ",".join(absent))
            return pairs, stats
        scanned = min(total_rows, max(int(max_records), 0))
        if scanned <= 0:
            return pairs, stats
        tail = tbl.slice(total_rows - scanned, scanned)
        cutoff = time.time() - float(window_s)

        epoch_arr = _calibration_column(tail, "epoch_s", pa.float64(), 0.0)
        in_window = ~((epoch_arr != 0.0) & (epoch_arr < cutoff))
        outcome_arr = _calibration_column(tail, "outcome", pa.int64(), 0)
        matched = pc.is_in(pa.array(outcome_arr), value_set=_CALIBRATION_DECISION_OUTCOMES)
        is_decision = pc.fill_null(matched, pa.scalar(False, type=pa.bool_())).to_numpy(zero_copy_only=False)
        decided = in_window & is_decision
        reasons = pc.fill_null(pc.cast(tail.column("gate_reason"), pa.string()), pa.scalar("", type=pa.string()))
        non_decision = pc.fill_null(
            pc.is_in(reasons, value_set=_CALIBRATION_NON_DECISION_REASONS), pa.scalar(False, type=pa.bool_())
        ).to_numpy(zero_copy_only=False)
        candidates = np.flatnonzero(decided & ~non_decision)
        stats["records"] = scanned
        stats["dropped"] = int(np.count_nonzero(decided & non_decision))
        if candidates.size == 0:
            return pairs, stats

        has_truth, labels = _calibration_truth(tail, candidates, truth_map)
        cand_top = _calibration_column(tail, "gate_top_score", pa.float64(), -1.0)[candidates]
        cand_thr = _calibration_column(tail, "gate_threshold", pa.float64(), -1.0)[candidates]
        exact = cand_top >= 0.0
        censored = (~exact) & (cand_thr > 0.0)
        score_ok = exact | censored
        label_ok = has_truth & ((labels == 0.0) | (labels == 1.0))
        stats["echo_rejected"] = int(np.count_nonzero(~has_truth))
        stats["dropped"] += int(np.count_nonzero(has_truth & ~label_ok))
        stats["dropped"] += int(np.count_nonzero(label_ok & ~score_ok))
        keep = label_ok & score_ok
        if not keep.any():
            return pairs, stats

        sel = candidates[keep]
        sel_exact = exact[keep]
        scores = np.where(sel_exact, cand_top[keep], cand_thr[keep])
        provenance = np.where(sel_exact, "exact", np.where(outcome_arr[sel] == 2, "censored_lower", "censored_upper"))
        q_names = _calibration_query_names(_calibration_column(tail, "query_type", pa.int64(), 0)[sel])
        pairs = [
            CalibrationPairEnvelope(score=float(sc), label=float(lb), query_type=str(qt), provenance=str(pv))
            for sc, lb, qt, pv in zip(
                scores.tolist(), labels[keep].tolist(), q_names.tolist(), provenance.tolist(), strict=True
            )
        ]
        stats["used"] = len(pairs)
        return pairs, stats

    def read_calibration_pairs(
        self,
        metrics_path: str | None = None,
        *,
        window_s: float = WINDOW_S,
        tail_bytes: int = TAIL_BYTES,
        max_records: int = 50_000,
        truth_map: dict[tuple[int, int], float] | None = None,
    ) -> tuple[list[CalibrationPairEnvelope], dict[str, int]]:
        """Extracts `(score, label, query_type)` pairs from the RAM ring UNIONED with lakehouse history.

        V365+ continuity contract: unflushed RAM rows must never truncate the durable
        Parquet/WAL history (and vice versa); rows are merged and deduplicated on the
        `(pid, seq_id)` identity key with the freshest (RAM) copy winning.
        """
        del tail_bytes
        if truth_map is None:
            truth_map = get_calibration_truth_map()
        cand = Path(metrics_path) if metrics_path is not None else self.telemetry_dir()
        if cand.suffix.lower() == ".jsonl":
            cand = cand.parent / "telemetry"
        elif cand.is_file():
            cand = cand.parent
        if metrics_path is None:
            cand = self.telemetry_dir()

        parts: list[pa.Table] = []
        ram_batch = self._arrow_ring.to_arrow("ops_recall")
        if ram_batch.num_rows > 0:
            parts.append(pa.Table.from_batches([ram_batch]))
        if (cand / "wal").is_dir() or (cand / "parquet").is_dir():
            hist = read_lakehouse_table(cand, "ops_recall")
            if hist.num_rows > 0:
                parts.append(hist)
        if not parts:
            return [], {"records": 0, "used": 0, "dropped": 0, "bad_lines": 0, "missing": 0, "echo_rejected": 0}

        combined = parts[0] if len(parts) == 1 else pa.concat_tables(parts)
        pids = _calibration_column(combined, "pid", pa.int64(), 0)
        seqs = _calibration_column(combined, "seq_id", pa.int64(), 0)
        keys = np.empty(combined.num_rows, dtype=[("pid", np.int64), ("seq_id", np.int64)])
        keys["pid"] = pids
        keys["seq_id"] = seqs
        _, first_idx = np.unique(keys, return_index=True)
        if first_idx.size < combined.num_rows:
            first_idx.sort()
            combined = combined.take(pa.array(first_idx, type=pa.int64()))
        return self._calibration_from_arrow_table(
            combined, window_s=window_s, max_records=max_records, truth_map=truth_map
        )


class TelemetryCalibrationSource:
    """Ring 4 `CalibrationSource` backed by `TelemetryEngine`."""

    def __init__(self, engine: TelemetryEngine) -> None:
        self._engine = engine

    def read_calibration_pairs(
        self,
        metrics_path: str | None = None,
        *,
        window_s: float = WINDOW_S,
        tail_bytes: int = TAIL_BYTES,
        max_records: int = 50_000,
        truth_map: dict[tuple[int, int], float] | None = None,
    ) -> tuple[list[CalibrationPairEnvelope], dict[str, int]]:
        if truth_map is None:
            truth_map = get_calibration_truth_map()
        return self._engine.read_calibration_pairs(
            metrics_path, window_s=window_s, tail_bytes=tail_bytes, max_records=max_records, truth_map=truth_map
        )


_DEFAULT_ENGINE = TelemetryEngine()
bind_calibration_source(TelemetryCalibrationSource(_DEFAULT_ENGINE))
bind_arrow_ring_provider(lambda: _DEFAULT_ENGINE.arrow_ring)
atexit.register(_DEFAULT_ENGINE.stop)


def get_default_engine() -> TelemetryEngine:
    return _DEFAULT_ENGINE


def set_lifecycle_phase(phase: str) -> None:
    _DEFAULT_ENGINE.set_lifecycle_phase(phase)


def get_lifecycle_phase() -> str:
    return _DEFAULT_ENGINE.get_lifecycle_phase()


def get_metrics_path() -> str:
    return str(_DEFAULT_ENGINE.telemetry_dir())


def _metrics_enabled() -> bool:
    return _DEFAULT_ENGINE.metrics_enabled()


def register_cognitive_sensors(
    name: str | Callable[[], dict[str, Any]] | None = None,
    getter: Callable[[], dict[str, Any]] | None = None,
) -> Callable[[], dict[str, Any]] | None:
    return _DEFAULT_ENGINE.register_sensors(name, getter)


def get_cognitive_tensor() -> dict[str, Any]:
    return _DEFAULT_ENGINE.collect_tensor()


def collect_cognitive_tensor() -> dict[str, Any]:
    return _DEFAULT_ENGINE.collect_tensor()


def _homeostasis_update(outcome: str) -> None:
    _DEFAULT_ENGINE.homeostasis_update(outcome)


def reset_homeostasis() -> None:
    _DEFAULT_ENGINE.reset_homeostasis()


def reset_telemetry_anomalies() -> None:
    _DEFAULT_ENGINE.reset_anomalies()


def get_cognitive_homeostasis_metrics() -> dict[str, Any]:
    return _DEFAULT_ENGINE.get_homeostasis_metrics()


TelemetryPipeline = TelemetryEngine


def _emit_metrics_record(
    event: str,
    outcome: str,
    subsystem: str = "",
    latency_ms: float | None = None,
    fields: dict[str, Any] | None = None,
    *,
    eid: str | None = None,
    cid: str | None = None,
) -> None:
    _DEFAULT_ENGINE.emit(
        event=event,
        outcome=outcome,
        subsystem=subsystem,
        latency_ms=latency_ms,
        fields=fields,
        eid=eid,
        cid=cid,
    )


def emit_metrics_record(
    event: str,
    outcome: str,
    subsystem: str = "",
    latency_ms: float | None = None,
    fields: dict[str, Any] | None = None,
    *,
    eid: str | None = None,
    cid: str | None = None,
) -> None:
    _DEFAULT_ENGINE.emit(
        event=event,
        outcome=outcome,
        subsystem=subsystem,
        latency_ms=latency_ms,
        fields=fields,
        eid=eid,
        cid=cid,
    )


def flush_metrics_ring(max_batch: int = 512, *, telemetry_dir: Path | str | None = None) -> int:
    """Flushes the default ring; `telemetry_dir` pins the WAL target (sleep on isolated base_dir)."""
    return _DEFAULT_ENGINE.flush_sync(max_batch=max_batch, telemetry_dir=telemetry_dir)


def compact_telemetry_parquet() -> dict[str, int]:
    return _DEFAULT_ENGINE.compact_to_parquet()


async def metrics_sink_worker(interval_s: float = 0.25) -> None:
    await _DEFAULT_ENGINE.sink_worker(interval_s=interval_s)


def aggregate_metrics(path: str | None = None) -> dict[str, Any]:
    return _DEFAULT_ENGINE.aggregate_metrics(path=path)


def read_telemetry_window(
    window_s: float = 900.0,
    path: str | None = None,
    max_records: int = 4096,
) -> list[dict[str, Any]]:
    return _DEFAULT_ENGINE.read_telemetry_window(window_s=window_s, path=path, max_records=max_records)


def read_calibration_pairs(
    metrics_path: str | None = None,
    *,
    window_s: float = WINDOW_S,
    tail_bytes: int = TAIL_BYTES,
    max_records: int = 50_000,
    truth_map: dict[tuple[int, int], float] | None = None,
) -> tuple[list[CalibrationPairEnvelope], dict[str, int]]:
    return _DEFAULT_ENGINE.read_calibration_pairs(
        metrics_path, window_s=window_s, tail_bytes=tail_bytes, max_records=max_records, truth_map=truth_map
    )


def record_swallow(module: str, key: str, exc: BaseException | None) -> None:
    _DEFAULT_ENGINE.record_swallow(module, key, exc)


def set_swallow_sink(sink: Callable[[dict[str, Any]], None] | None) -> None:
    _DEFAULT_ENGINE.set_swallow_sink(sink)


def reset_swallow_state() -> None:
    _DEFAULT_ENGINE.reset_swallow_state()


def _envelope(subsystem: str) -> dict[str, str]:
    ctx = current_request_context()
    sid = ctx.session_id or _SESSION_ID.get() or os.environ.get("ATLAS_SESSION", "boot")
    cid = ctx.cid if (ctx.cid and ctx.cid != "00000000") else (_CALL_ID.get() or "00000000")
    return {"eid": make_eid(), "cid": cid, "pid": str(os.getpid()), "sid": sid}


__all__ = [
    "BulkFlushController",
    "RING_BACKPRESSURE_THRESHOLD",
    "RING_CAPACITY",
    "SWALLOW_DEDUP_CAP",
    "TAIL_BYTES",
    "TelemetryCalibrationSource",
    "TelemetryEngine",
    "TelemetryPipeline",
    "WINDOW_S",
    "_build_cognitive_state_snapshot",
    "_build_metrics_fields",
    "_emit_metrics_record",
    "_envelope",
    "_homeostasis_update",
    "_metrics_enabled",
    "aggregate_metrics",
    "collect_cognitive_tensor",
    "compact_telemetry_parquet",
    "calibration_truth_scope",
    "emit_metrics_record",
    "get_calibration_truth_map",
    "flush_metrics_ring",
    "get_cognitive_homeostasis_metrics",
    "get_cognitive_tensor",
    "get_default_engine",
    "get_lifecycle_phase",
    "get_metrics_path",
    "metrics_sink_worker",
    "read_calibration_pairs",
    "read_telemetry_window",
    "record_swallow",
    "register_cognitive_sensors",
    "reset_homeostasis",
    "reset_swallow_state",
    "reset_telemetry_anomalies",
    "set_lifecycle_phase",
    "set_swallow_sink",
    "set_telemetry_daemon_owner",
]
