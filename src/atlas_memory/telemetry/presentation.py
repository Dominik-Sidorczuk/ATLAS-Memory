"""Ring 4 (telemetry): Human-Facing Presentation & Console/Report Renderers (Off RPC Hot-Path)."""
from __future__ import annotations

from typing import Any

from atlas_memory.telemetry.pipeline import aggregate_metrics


def format_pool_counts(counts: dict[str, int]) -> str:
    """Formats channel candidate counts `(kv, vec, graph, hot)` concisely."""
    kv = counts.get("kv", 0)
    vec = counts.get("vec", 0)
    graph = counts.get("graph", 0)
    hot = counts.get("hot", 0)
    total = kv + vec + graph + hot
    return f"{total} (kv={kv}, vec={vec}, graph={graph}, hot={hot})"


def format_executive_telemetry_summary(
    stats: dict[str, Any],
    metrics: dict[str, Any] | None = None,
) -> str:
    """Renders explicit-demand telemetry summary (CLI / `include_summary=True` only)."""
    eff_metrics = metrics if metrics is not None else aggregate_metrics()

    pid = stats.get("pid", "n/a")
    loop = stats.get("event_loop_backend", "asyncio")
    status = "SERVING" if stats.get("serving", False) else "STANDBY"
    homeo = stats.get("homeostasis") or {}
    entropy = homeo.get("cognitive_entropy", 0.0)
    adverse = homeo.get("adverse_ewma", 0.0)
    adv_hl = homeo.get("adverse_half_life_rate", 0.0)

    l0 = stats.get("layer_0_dynamic_ttt") or {}
    ttt_steps = l0.get("ttt_steps", stats.get("ttt_steps", 0))
    ttt_step_energy = l0.get("ttt_step_energy", stats.get("ttt_step_energy", 0.0))
    ttt_lifetime = l0.get("ttt_lifetime_energy", stats.get("ttt_lifetime_energy", 0.0))
    fe = l0.get("free_energy_F", stats.get("free_energy_F", 0.0))
    regime = l0.get("epistemic_regime", stats.get("epistemic_regime", "CRYSTALLIZED"))

    l1 = stats.get("layer_1_working_jepa_hot") or {}
    trajs = l1.get("trajectories_count", stats.get("trajectories_count", 0))
    act_trajs = l1.get("active_trajectories", stats.get("active_trajectories", 0))

    l2 = stats.get("layer_2_semantic_stores") or {}
    kv_recs = l2.get("kv_records", stats.get("kv_records", 0))
    vec_info = l2.get("vector_store", stats.get("vector_store", {})) or {}
    g_info = l2.get("graph", stats.get("graph", {})) or {}
    vec_pts = vec_info.get("points_count", "n/a")
    ram_nodes = g_info.get("ram_nodes", "n/a")
    ram_edges = g_info.get("ram_edges", "n/a")
    mat_ratio = g_info.get("materialization_ratio", 1.0)

    l3 = stats.get("layer_3_procedural_sleep") or {}
    sops = l3.get("sops_count", stats.get("l3_sops_count", 0))
    auditor = "ACTIVE" if l3.get("auditor_active", stats.get("l3_auditor_active", False)) else "INACTIVE"

    wins = eff_metrics.get("windows") or {}
    spans_decomp = eff_metrics.get("spans_decomposition") or eff_metrics.get("spans") or {}
    rem_spans = spans_decomp.get("remember", {})
    rec_spans = spans_decomp.get("recall", {})
    slp_spans = spans_decomp.get("sleep", {})

    sep = "-" * 78
    lines = [
        sep,
        "  ATLAS COGNITIVE SUBSTRATE // EXECUTIVE TELEMETRY SUMMARY",
        sep,
        f"  [RUNTIME] pid={pid} loop={loop} status={status} entropy={entropy:.3f} adverse={adverse:.3f} hl_rate={adv_hl:.3f}",
        f"  [L0 TTT]  steps={ttt_steps} step_E={ttt_step_energy:.4f} lifetime_E={ttt_lifetime:.1f} F={fe:.4f} regime={regime}",
        f"  [L1 JEPA] transitions={trajs} active={act_trajs}",
        f"  [L2 MEM]  kv={kv_recs} vectors={vec_pts} graph={ram_nodes}n/{ram_edges}e mat={float(mat_ratio):.1%}",
        f"  [L3 SLP]  sops={sops} auditor={auditor}",
        sep,
        "  [WINDOWS] (Streaming O(1) Aggregator)",
    ]
    for w_lbl in ("1m", "5m", "1h"):
        w_d = wins.get(w_lbl) or {}
        lines.append(
            f"    {w_lbl}: ops/min={w_d.get('ops_per_min', 0.0):>5.1f} | "
            f"p50={w_d.get('p50_ms') or 0.0:>5.2f}ms | p95={w_d.get('p95_ms') or 0.0:>5.2f}ms | "
            f"p99={w_d.get('p99_ms') or 0.0:>5.2f}ms | cv={w_d.get('cv_percent', 0.0):>5.1f}%"
        )

    by_ev = eff_metrics.get("by_event") or {}
    by_oc = eff_metrics.get("by_outcome") or {}
    lines.extend((
        sep,
        f"  [EVENTS]  total={eff_metrics.get('total_events', 0)} recall={by_ev.get('recall', 0)} "
        f"(admitted={by_oc.get('admitted', 0)}, skipped={by_oc.get('skipped', 0)}) remember={by_ev.get('remember', 0)}",
        f"  [RATES]   error={eff_metrics.get('error_rate', 0.0):.2%} block={eff_metrics.get('block_rate', 0.0):.2%}",
    ))
    breaches: list[str] = []
    for ev_name, sp_info in (("remember", rem_spans), ("recall", rec_spans), ("sleep", slp_spans)):
        diag = sp_info.get("bottleneck_diagnosis") or {}
        for b in diag.get("sla_breaches") or []:
            breaches.append(f"{ev_name}: {b}")
    # V353: a zero-error claim must consider every degradation channel, not just SLA spans.
    sink_errors = int(stats.get("sink_errors", 0) or 0)
    dropped_overflow = int(stats.get("dropped_overflow_events", 0) or 0)
    divergence = stats.get("kv_vector_divergence") or {}
    divergent = int(divergence.get("divergent", 0) or 0) if hasattr(divergence, "get") else int(divergence or 0)
    degradations = list(breaches)
    if sink_errors:
        degradations.append(f"sink_errors={sink_errors}")
    if dropped_overflow:
        degradations.append(f"dropped_overflow_events={dropped_overflow}")
    if divergent:
        degradations.append(f"kv_vector_divergence={divergent}")
    cal = stats.get("calibration") or {}
    diag_status = "DEGRADED: " + "; ".join(degradations) if degradations else "NOMINAL (within SLA)"
    lines.append(
        f"  [DIAG]    {diag_status}"
        f" | sleep_cycles_completed={stats.get('sleep_cycles_completed', 0)}"
        f" | cal_state={cal.get('state', 'UNPUBLISHED_BOOTSTRAP')}/n_samples={cal.get('n_samples', 0)}"
    )
    lines.append(sep)
    return "\n".join(lines)


__all__ = [
    "format_executive_telemetry_summary",
    "format_pool_counts",
]
