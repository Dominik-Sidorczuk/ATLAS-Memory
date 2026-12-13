"""Ring 4 (telemetry): Zero-Copy Bytes Ring, O(1) Streaming Stats, Logging Sink & Boot Verifier."""
from __future__ import annotations

from atlas_memory.telemetry.arrow_ring import UnifiedArrowRing, read_lakehouse_table
from atlas_memory.telemetry.logging_sink import EngineTelemetrySink, log_event, pulse_coalescing
from atlas_memory.telemetry.pipeline import (
    TelemetryCalibrationSource,
    TelemetryEngine,
    aggregate_metrics,
    compact_telemetry_parquet,
    flush_metrics_ring,
    get_cognitive_homeostasis_metrics,
    get_default_engine,
    metrics_sink_worker,
    read_calibration_pairs,
    read_telemetry_window,
)
from atlas_memory.telemetry.presentation import format_executive_telemetry_summary
from atlas_memory.telemetry.verifier import build_daemon_stats_payload, run_18_module_boot_validation

__all__ = [
    "EngineTelemetrySink",
    "TelemetryCalibrationSource",
    "TelemetryEngine",
    "UnifiedArrowRing",
    "aggregate_metrics",
    "build_daemon_stats_payload",
    "compact_telemetry_parquet",
    "flush_metrics_ring",
    "format_executive_telemetry_summary",
    "get_cognitive_homeostasis_metrics",
    "get_default_engine",
    "log_event",
    "metrics_sink_worker",
    "pulse_coalescing",
    "read_calibration_pairs",
    "read_lakehouse_table",
    "read_telemetry_window",
    "run_18_module_boot_validation",
]
