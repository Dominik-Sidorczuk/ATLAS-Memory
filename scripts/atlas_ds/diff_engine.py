"""Contract Diff Engine comparing baseline vs candidate ATLAS DS runs across 10 axes + FDR."""

from __future__ import annotations

import math
from typing import Any

from .cross_telemetry import diff_cross_telemetry_reports


def _sf(val: Any, digits: int | None = None) -> float | None:
    """Convert numeric value to finite JSON-safe float or None."""
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return round(f, digits) if digits is not None else f


def _get_nested(obj: dict[str, Any], *paths: tuple[str, ...]) -> Any:
    """Resolve the first existing value across candidate nested key paths."""
    for path in paths:
        cur: Any = obj
        found = True
        for key in path:
            if isinstance(cur, dict) and key in cur:
                cur = cur[key]
            else:
                found = False
                break
        if found and cur is not None:
            return cur
    return None


def _extract_run_label(contract: dict[str, Any], fallback: str) -> str:
    label = _get_nested(
        contract,
        ("run_id",),
        ("label",),
        ("meta", "run_id"),
        ("meta", "label"),
        ("meta", "src"),
    )
    return str(label) if label else fallback


def _kpi_entry(
    a_raw: Any,
    b_raw: Any,
    *,
    direction: str,
    abs_improve: float | None = None,
    abs_regress: float | None = None,
    rel_improve: float | None = None,
    rel_regress: float | None = None,
    min_abs_delta: float = 0.0,
) -> dict[str, Any]:
    """Compare a single scalar KPI between baseline A and candidate B."""
    a = _sf(a_raw)
    b = _sf(b_raw)
    if a is None or b is None:
        return {
            "baseline": _sf(a, 6),
            "candidate": _sf(b, 6),
            "delta": None,
            "rel_delta": None,
            "direction": direction,
            "verdict": "UNKNOWN",
        }

    delta = b - a
    rel_delta = (delta / abs(a)) if abs(a) > 1e-12 else None

    improved = False
    regressed = False
    if abs(delta) >= min_abs_delta:
        if direction == "higher_better":
            if abs_improve is not None and delta >= abs_improve:
                improved = True
            if abs_regress is not None and delta <= -abs_regress:
                regressed = True
            if rel_improve is not None:
                if (rel_delta is not None and rel_delta >= rel_improve) or (abs(a) <= 1e-12 and b > 0):
                    improved = True
            if rel_regress is not None and rel_delta is not None and rel_delta <= -rel_regress:
                regressed = True
        elif direction == "lower_better":
            if abs_improve is not None and delta <= -abs_improve:
                improved = True
            if abs_regress is not None and delta >= abs_regress:
                regressed = True
            if rel_improve is not None and rel_delta is not None and rel_delta <= -rel_improve:
                improved = True
            if rel_regress is not None:
                if (rel_delta is not None and rel_delta >= rel_regress) or (abs(a) <= 1e-12 and b > 0):
                    regressed = True

    if regressed:
        verdict = "REGRESSION"
    elif improved:
        verdict = "IMPROVED"
    else:
        verdict = "NEUTRAL"

    return {
        "baseline": round(a, 6),
        "candidate": round(b, 6),
        "delta": round(delta, 6),
        "rel_delta": round(rel_delta, 6) if rel_delta is not None else None,
        "direction": direction,
        "verdict": verdict,
    }


def _aggregate_verdicts(verdicts: list[str]) -> str:
    if any(v == "REGRESSION" for v in verdicts):
        return "REGRESSION"
    if any(v == "IMPROVED" for v in verdicts):
        return "IMPROVED"
    return "NEUTRAL"


def _diff_latency_sla(contract_a: dict[str, Any], contract_b: dict[str, Any]) -> dict[str, Any]:
    """Compare SLA checks (p95 & exceeded counts) across baseline and candidate contracts."""
    checks_a = _get_nested(
        contract_a,
        ("census", "sla_checks"),
        ("sla_checks",),
        ("latency_sla", "sla_checks"),
    )
    checks_b = _get_nested(
        contract_b,
        ("census", "sla_checks"),
        ("sla_checks",),
        ("latency_sla", "sla_checks"),
    )

    kpis: dict[str, Any] = {}
    verdicts: list[str] = []

    if isinstance(checks_a, dict) and isinstance(checks_b, dict):
        map_a = {
            str(k): {**v, "metric": str(v.get("metric") or k)}
            for k, v in checks_a.items()
            if isinstance(v, dict)
        }
        map_b = {
            str(k): {**v, "metric": str(v.get("metric") or k)}
            for k, v in checks_b.items()
            if isinstance(v, dict)
        }
    elif isinstance(checks_a, list) and isinstance(checks_b, list):
        map_a = {
            str(item.get("metric")): item
            for item in checks_a
            if isinstance(item, dict) and item.get("metric")
        }
        map_b = {
            str(item.get("metric")): item
            for item in checks_b
            if isinstance(item, dict) and item.get("metric")
        }
    else:
        map_a = {}
        map_b = {}

    if map_a and map_b:

        exc_a = sum(1 for item in map_a.values() if bool(item.get("exceeded")))
        exc_b = sum(1 for item in map_b.values() if bool(item.get("exceeded")))
        exc_kpi = _kpi_entry(
            exc_a,
            exc_b,
            direction="lower_better",
            abs_improve=1.0,
            abs_regress=1.0,
        )
        kpis["max_exceeded_count"] = exc_kpi
        verdicts.append(exc_kpi["verdict"])

        for metric in sorted(set(map_a) & set(map_b)):
            ia = map_a[metric]
            ib = map_b[metric]
            pa = _sf(ia.get("p95"))
            pb = _sf(ib.get("p95"))
            if pa is None or pb is None:
                continue
            thr_a = _sf(ia.get("threshold_ms"))
            thr_b = _sf(ib.get("threshold_ms"))
            exc_item_a = bool(ia.get("exceeded")) or (thr_a is not None and pa > thr_a)
            exc_item_b = bool(ib.get("exceeded")) or (thr_b is not None and pb > thr_b)

            delta = pb - pa
            ratio = (pb / pa) if pa > 1e-12 else None
            rel_delta = (delta / pa) if pa > 1e-12 else None

            if (ratio is not None and ratio > 1.20) or (not exc_item_a and exc_item_b):
                v = "REGRESSION"
            elif (ratio is not None and ratio < 0.85) or (exc_item_a and not exc_item_b):
                v = "IMPROVED"
            else:
                v = "NEUTRAL"

            kpis[f"{metric}.p95"] = {
                "baseline": round(pa, 6),
                "candidate": round(pb, 6),
                "delta": round(delta, 6),
                "rel_delta": round(rel_delta, 6) if rel_delta is not None else None,
                "threshold_ms": thr_b if thr_b is not None else thr_a,
                "exceeded_baseline": exc_item_a,
                "exceeded_candidate": exc_item_b,
                "direction": "lower_better",
                "verdict": v,
            }
            verdicts.append(v)
    else:
        exc_a = _get_nested(contract_a, ("latency_sla", "max_exceeded_count"))
        exc_b = _get_nested(contract_b, ("latency_sla", "max_exceeded_count"))
        exc_kpi = _kpi_entry(
            exc_a, exc_b, direction="lower_better", abs_improve=1.0, abs_regress=1.0
        )
        kpis["max_exceeded_count"] = exc_kpi
        verdicts.append(exc_kpi["verdict"])

    return {"verdict": _aggregate_verdicts(verdicts), "kpis": kpis}


def diff_contracts(contract_a: dict[str, Any], contract_b: dict[str, Any]) -> dict[str, Any]:
    """Compare baseline contract_a vs candidate contract_b across 6 ATLAS subsystems."""
    # 1. World Model (L1-JEPA)
    jepa_a = _get_nested(contract_a, ("world_model_jepa",), ("agi_eval", "jepa"), ("jepa",)) or {}
    jepa_b = _get_nested(contract_b, ("world_model_jepa",), ("agi_eval", "jepa"), ("jepa",)) or {}
    jepa_kpis = {
        "mean_cos": _kpi_entry(
            jepa_a.get("mean_cos"),
            jepa_b.get("mean_cos"),
            direction="higher_better",
            abs_improve=0.02,
            abs_regress=0.02,
        )
    }

    # 2. Calibration & Gate
    cal_a = _get_nested(
        contract_a, ("calibration_gate",), ("agi_eval", "calibration"), ("calibration",)
    ) or {}
    cal_b = _get_nested(
        contract_b, ("calibration_gate",), ("agi_eval", "calibration"), ("calibration",)
    ) or {}
    cal_kpis = {
        "ece": _kpi_entry(
            cal_a.get("ece"),
            cal_b.get("ece"),
            direction="lower_better",
            abs_improve=0.015,
            abs_regress=0.015,
        ),
        "brier_score": _kpi_entry(
            cal_a.get("brier_score"),
            cal_b.get("brier_score"),
            direction="lower_better",
            abs_improve=0.015,
            abs_regress=0.015,
        ),
    }

    # 3. System-2 / Z3 / OED & Cache
    s2_a = _get_nested(contract_a, ("system2_z3_oed",), ("agi_eval", "system2"), ("system2",)) or {}
    s2_b = _get_nested(contract_b, ("system2_z3_oed",), ("agi_eval", "system2"), ("system2",)) or {}
    s2_kpis = {
        "cache_hit_p50_ms": _kpi_entry(
            _get_nested(s2_a, ("cache_hit_p50_ms",), ("cache_detector", "cache_hit_p50_ms")),
            _get_nested(s2_b, ("cache_hit_p50_ms",), ("cache_detector", "cache_hit_p50_ms")),
            direction="lower_better",
            rel_improve=0.15,
            rel_regress=0.20,
            min_abs_delta=0.2,
        ),
        "oed_closure_ratio": _kpi_entry(
            _get_nested(s2_a, ("oed_closure_ratio",), ("oed_z3", "oed_closure_ratio")),
            _get_nested(s2_b, ("oed_closure_ratio",), ("oed_z3", "oed_closure_ratio")),
            direction="higher_better",
            abs_improve=0.05,
            abs_regress=0.05,
        ),
        "smt_unsat_rate": _kpi_entry(
            _get_nested(s2_a, ("smt_unsat_rate",), ("oed_z3", "smt_unsat_rate")),
            _get_nested(s2_b, ("smt_unsat_rate",), ("oed_z3", "smt_unsat_rate")),
            direction="lower_better",
            abs_improve=0.02,
            abs_regress=0.02,
        ),
    }

    # 4. Sleep L3
    slp_a = _get_nested(contract_a, ("sleep_l3",), ("causal_sleep", "sleep_its"), ("sleep_its",)) or {}
    slp_b = _get_nested(contract_b, ("sleep_l3",), ("causal_sleep", "sleep_its"), ("sleep_its",)) or {}
    slp_kpis = {
        "delta_coh_l0_l1": _kpi_entry(
            _get_nested(slp_a, ("delta_coh_l0_l1",), ("coh_l0_l1", "delta_mean")),
            _get_nested(slp_b, ("delta_coh_l0_l1",), ("coh_l0_l1", "delta_mean")),
            direction="higher_better",
            abs_improve=0.02,
            abs_regress=0.02,
        ),
        "mdl_bits_saved_total": _kpi_entry(
            _get_nested(slp_a, ("mdl_bits_saved_total",), ("mdl", "mdl_bits_saved_total")),
            _get_nested(slp_b, ("mdl_bits_saved_total",), ("mdl", "mdl_bits_saved_total")),
            direction="higher_better",
            rel_improve=0.15,
            rel_regress=0.15,
        ),
    }

    # 5. Latency & SLA
    latency_sub = _diff_latency_sla(contract_a, contract_b)

    # 6. Substrate Purity
    sub_a = _get_nested(
        contract_a, ("substrate_purity",), ("causal_sleep", "substrate"), ("substrate",)
    ) or {}
    sub_b = _get_nested(
        contract_b, ("substrate_purity",), ("causal_sleep", "substrate"), ("substrate",)
    ) or {}
    sub_kpis = {
        "h3_raw_chat_share": _kpi_entry(
            _get_nested(sub_a, ("h3_raw_chat_share",), ("sqlite", "h3_raw_chat_share")),
            _get_nested(sub_b, ("h3_raw_chat_share",), ("sqlite", "h3_raw_chat_share")),
            direction="lower_better",
            abs_improve=0.02,
            abs_regress=0.02,
        ),
        "tech_node_ratio": _kpi_entry(
            _get_nested(sub_a, ("tech_node_ratio",), ("ladybug", "tech_node_ratio")),
            _get_nested(sub_b, ("tech_node_ratio",), ("ladybug", "tech_node_ratio")),
            direction="lower_better",
            abs_improve=0.02,
            abs_regress=0.02,
        ),
        "audit_kv_ratio": _kpi_entry(
            _get_nested(contract_a, ("cross_telemetry", "audit_db", "audit_kv_ratio"), ("audit_db", "audit_kv_ratio")),
            _get_nested(contract_b, ("cross_telemetry", "audit_db", "audit_kv_ratio"), ("audit_db", "audit_kv_ratio")),
            direction="lower_better",
            rel_improve=0.25,
            rel_regress=0.50,
            min_abs_delta=0.25,
        ),
        "kv_vector_parity": _kpi_entry(
            _get_nested(contract_a, ("cross_telemetry", "atlas_state", "kv_vector_parity", "parity_ratio"), ("atlas_state", "kv_vector_parity", "parity_ratio")),
            _get_nested(contract_b, ("cross_telemetry", "atlas_state", "kv_vector_parity", "parity_ratio"), ("atlas_state", "kv_vector_parity", "parity_ratio")),
            direction="higher_better",
            abs_improve=0.02,
            abs_regress=0.02,
        ),
        "semantic_parity_ratio": _kpi_entry(
            _get_nested(contract_a, ("cross_telemetry", "atlas_state", "kv_vector_parity", "semantic_parity_ratio"), ("atlas_state", "kv_vector_parity", "semantic_parity_ratio")),
            _get_nested(contract_b, ("cross_telemetry", "atlas_state", "kv_vector_parity", "semantic_parity_ratio"), ("atlas_state", "kv_vector_parity", "semantic_parity_ratio")),
            direction="higher_better",
            abs_improve=0.02,
            abs_regress=0.02,
        ),
    }

    # 11. Operational Health (RPC Errors & Swallow Ledger)
    rd_a = contract_a.get("ring_diagnostics") or _get_nested(contract_a, ("cross_telemetry", "ring_diagnostics")) or {}
    rd_b = contract_b.get("ring_diagnostics") or _get_nested(contract_b, ("cross_telemetry", "ring_diagnostics")) or {}
    op_health_kpis = {
        "rpc_error_count": _kpi_entry(
            _get_nested(rd_a, ("rpc_summary", "rpc_errors", "total_errors")),
            _get_nested(rd_b, ("rpc_summary", "rpc_errors", "total_errors")),
            direction="lower_better",
            abs_improve=1.0,
            abs_regress=1.0,
        ),
        "swallow_ledger_count": _kpi_entry(
            _get_nested(rd_a, ("swallow_ledger", "total_swallowed")),
            _get_nested(rd_b, ("swallow_ledger", "total_swallowed")),
            direction="lower_better",
            abs_improve=1.0,
            abs_regress=1.0,
        ),
    }

    # 7. Uncertainty Simplex
    us_kpis = {
        "contradiction_share": _kpi_entry(
            _get_nested(cal_a, ("simplex_shares", "contradiction"), ("uncertainty_simplex", "simplex_shares", "contradiction")),
            _get_nested(cal_b, ("simplex_shares", "contradiction"), ("uncertainty_simplex", "simplex_shares", "contradiction")),
            direction="lower_better",
            abs_improve=0.05,
            abs_regress=0.05,
        ),
    }

    # 8. Dependence & Drift
    dep_a = contract_a.get("dependence_drift") or {}
    dep_b = contract_b.get("dependence_drift") or {}
    dep_kpis = {
        "max_psi": _kpi_entry(
            _get_nested(dep_a, ("max_psi",), ("drift", "max_psi")),
            _get_nested(dep_b, ("max_psi",), ("drift", "max_psi")),
            direction="lower_better",
            abs_improve=0.05,
            abs_regress=0.05,
        ),
    }

    # 9. Deep EDA (L1-L5)
    eda_a = contract_a.get("eda") or {}
    eda_b = contract_b.get("eda") or {}
    eda_kpis = {
        "drift_shift_count": _kpi_entry(
            _get_nested(eda_a, ("summary", "drift", "shift")),
            _get_nested(eda_b, ("summary", "drift", "shift")),
            direction="lower_better",
            abs_improve=1.0,
            abs_regress=1.0,
        ),
        "anomalies_ratio": _kpi_entry(
            _get_nested(eda_a, ("summary", "anomalies", "ratio")),
            _get_nested(eda_b, ("summary", "anomalies", "ratio")),
            direction="lower_better",
            abs_improve=0.02,
            abs_regress=0.02,
        ),
    }

    # 10. Closed-Loop Control (L1-L6)
    ctl_a = contract_a.get("control_loops") or {}
    ctl_b = contract_b.get("control_loops") or {}
    ctl_kpis = {
        "broken_count": _kpi_entry(
            _get_nested(ctl_a, ("counts", "BROKEN")),
            _get_nested(ctl_b, ("counts", "BROKEN")),
            direction="lower_better",
            abs_improve=1.0,
            abs_regress=1.0,
        ),
        "pass_count": _kpi_entry(
            _get_nested(ctl_a, ("counts", "PASS")),
            _get_nested(ctl_b, ("counts", "PASS")),
            direction="higher_better",
            abs_improve=1.0,
            abs_regress=1.0,
        ),
    }

    subsystems: dict[str, dict[str, Any]] = {
        "world_model_jepa": {
            "verdict": _aggregate_verdicts([k["verdict"] for k in jepa_kpis.values()]),
            "kpis": jepa_kpis,
        },
        "calibration_gate": {
            "verdict": _aggregate_verdicts([k["verdict"] for k in cal_kpis.values()]),
            "kpis": cal_kpis,
        },
        "system2_z3_oed": {
            "verdict": _aggregate_verdicts([k["verdict"] for k in s2_kpis.values()]),
            "kpis": s2_kpis,
        },
        "sleep_l3": {
            "verdict": _aggregate_verdicts([k["verdict"] for k in slp_kpis.values()]),
            "kpis": slp_kpis,
        },
        "latency_sla": latency_sub,
        "substrate_purity": {
            "verdict": _aggregate_verdicts([k["verdict"] for k in sub_kpis.values()]),
            "kpis": sub_kpis,
        },
        "uncertainty_simplex": {
            "verdict": _aggregate_verdicts([k["verdict"] for k in us_kpis.values()]),
            "kpis": us_kpis,
        },
        "dependence_drift": {
            "verdict": _aggregate_verdicts([k["verdict"] for k in dep_kpis.values()]),
            "kpis": dep_kpis,
        },
        "deep_eda": {
            "verdict": _aggregate_verdicts([k["verdict"] for k in eda_kpis.values()]),
            "kpis": eda_kpis,
        },
        "control_loops": {
            "verdict": _aggregate_verdicts([k["verdict"] for k in ctl_kpis.values()]),
            "kpis": ctl_kpis,
        },
        "operational_health": {
            "verdict": _aggregate_verdicts([k["verdict"] for k in op_health_kpis.values()]),
            "kpis": op_health_kpis,
        },
    }

    overall = _aggregate_verdicts([sub["verdict"] for sub in subsystems.values()])
    result: dict[str, Any] = {
        "overall_verdict": overall,
        "run_a": _extract_run_label(contract_a, "baseline"),
        "run_b": _extract_run_label(contract_b, "candidate"),
        "subsystems": subsystems,
    }
    raw_a = _get_nested(contract_a, ("cross_telemetry", "raw_samples"), ("raw_samples",))
    raw_b = _get_nested(contract_b, ("cross_telemetry", "raw_samples"), ("raw_samples",))
    if isinstance(raw_a, dict) and isinstance(raw_b, dict):
        result["hypothesis_tests"] = diff_cross_telemetry_reports(contract_a, contract_b)
    return result


def _fmt_num(val: Any) -> str:
    if val is None:
        return "n/a"
    if isinstance(val, float):
        return f"{val:.4f}"
    return str(val)


def render_diff_markdown(diff_res: dict[str, Any]) -> str:
    """Render a concise Markdown comparison table for a diff_contracts result."""
    run_a = diff_res.get("run_a", "baseline")
    run_b = diff_res.get("run_b", "candidate")
    overall = diff_res.get("overall_verdict", "NEUTRAL")
    subsystems = diff_res.get("subsystems", {})

    lines: list[str] = [
        f"# ATLAS Contract Diff: `{run_a}` -> `{run_b}`",
        "",
        f"**Overall Verdict:** `{overall}`",
        "",
        "## Subsystem Summary",
        "",
        "| Subsystem | Verdict | KPIs Checked | Regressions | Improvements |",
        "|---|---|---:|---:|---:|",
    ]

    for sub_name, sub_data in subsystems.items():
        kpis = sub_data.get("kpis", {})
        n_kpis = len(kpis)
        n_reg = sum(1 for k in kpis.values() if k.get("verdict") == "REGRESSION")
        n_imp = sum(1 for k in kpis.values() if k.get("verdict") == "IMPROVED")
        lines.append(
            f"| `{sub_name}` | `{sub_data.get('verdict', 'NEUTRAL')}` | {n_kpis} | {n_reg} | {n_imp} |"
        )

    lines.extend(
        [
            "",
            "## KPI Details",
            "",
            "| Subsystem | KPI | Baseline | Candidate | Delta | Verdict |",
            "|---|---|---:|---:|---:|---|",
        ]
    )

    for sub_name, sub_data in subsystems.items():
        for kpi_name, kpi in sub_data.get("kpis", {}).items():
            delta_str = _fmt_num(kpi.get("delta"))
            if kpi.get("delta") is not None and float(kpi["delta"]) > 0:
                delta_str = f"+{delta_str}"
            lines.append(
                f"| `{sub_name}` | `{kpi_name}` | {_fmt_num(kpi.get('baseline'))} | "
                f"{_fmt_num(kpi.get('candidate'))} | {delta_str} | `{kpi.get('verdict', 'UNKNOWN')}` |"
            )

    hyp = diff_res.get("hypothesis_tests") or {}
    if isinstance(hyp, dict) and hyp.get("metrics"):
        lines.extend([
            "",
            "## Hypothesis Tests (Mann-Whitney U + Cliff's delta + BH-FDR)",
            "",
            "| Metric | Median A | Median B | p-value | p-FDR | Cliff's delta | Verdict |",
            "|---|---:|---:|---:|---:|---:|---|",
        ])
        for mname, mval in hyp["metrics"].items():
            if not isinstance(mval, dict) or mval.get("status") == "insufficient_samples":
                continue
            lines.append(
                f"| `{mname}` | {mval.get('median_a')} | {mval.get('median_b')} | "
                f"{mval.get('p_value')} | {mval.get('p_value_fdr')} | "
                f"{mval.get('cliffs_delta')} ({mval.get('effect_magnitude')}) | `{mval.get('verdict')}` |"
            )

    lines.append("")
    return "\n".join(lines)
