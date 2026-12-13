"""Native Polars/Arrow & Vectorized Statistical Core for ATLAS Telemetry Data Science (V364)."""
from __future__ import annotations

from typing import Any

__version__ = "368.1.0"

__all__ = [
    "__version__",
    "EMPTY_SCHEMAS",
    "SLA_THRESHOLDS_MS",
    "TELEMETRY_TABLES",
    "TelemetryBundle",
    "build_cid_recall_trace",
    "build_cross_telemetry_report",
    "compute_tail_attribution",
    "compute_window_metadata",
    "diff_cross_telemetry_reports",
    "inspect_model_states_ro",
    "load_joined_telemetry_dicts",
    "load_telemetry_bundle",
    "read_swallow_ledger_ro",
    "render_ds_report_markdown",
    "render_eda_plots",
    "run_vectorized_census",
    "snapshot_telemetry_dir",
    "stratify_ops_recall",
    "stratify_ops_sleep",
    "stratify_ops_write",
    "stratify_state_ticks",
    "summarize_module_events",
    "summarize_ops_rpc",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "EMPTY_SCHEMAS": (".loader", "EMPTY_SCHEMAS"),
    "TELEMETRY_TABLES": (".loader", "TELEMETRY_TABLES"),
    "TelemetryBundle": (".loader", "TelemetryBundle"),
    "load_joined_telemetry_dicts": (".loader", "load_joined_telemetry_dicts"),
    "load_telemetry_bundle": (".loader", "load_telemetry_bundle"),
    "snapshot_telemetry_dir": (".loader", "snapshot_telemetry_dir"),
    "SLA_THRESHOLDS_MS": (".census", "SLA_THRESHOLDS_MS"),
    "run_vectorized_census": (".census", "run_vectorized_census"),
    "build_cross_telemetry_report": (".cross_telemetry", "build_cross_telemetry_report"),
    "diff_cross_telemetry_reports": (".cross_telemetry", "diff_cross_telemetry_reports"),
    "render_ds_report_markdown": (".cross_telemetry", "render_ds_report_markdown"),
    "render_eda_plots": (".eda_plots", "render_eda_plots"),
    "read_swallow_ledger_ro": (".ring_diagnostics", "read_swallow_ledger_ro"),
    "inspect_model_states_ro": (".ring_diagnostics", "inspect_model_states_ro"),
    "summarize_ops_rpc": (".ring_diagnostics", "summarize_ops_rpc"),
    "build_cid_recall_trace": (".ring_diagnostics", "build_cid_recall_trace"),
    "compute_window_metadata": (".ring_diagnostics", "compute_window_metadata"),
    "compute_tail_attribution": (".ring_diagnostics", "compute_tail_attribution"),
    "stratify_state_ticks": (".ring_diagnostics", "stratify_state_ticks"),
    "stratify_ops_recall": (".ring_diagnostics", "stratify_ops_recall"),
    "stratify_ops_write": (".ring_diagnostics", "stratify_ops_write"),
    "stratify_ops_sleep": (".ring_diagnostics", "stratify_ops_sleep"),
    "summarize_module_events": (".ring_diagnostics", "summarize_module_events"),
}


def __getattr__(name: str) -> Any:
    spec = _LAZY_EXPORTS.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = spec
    from importlib import import_module

    mod = import_module(mod_name, package=__name__)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val
