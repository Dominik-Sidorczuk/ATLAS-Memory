"""Executive Scorecard, Census Appendix, Strict JSON Contract & Offline Dashboard (V364)."""
from __future__ import annotations

import html
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from .causal_sleep import H3_FAIL_THRESHOLD, H3_WARN_THRESHOLD
from .census import explain_column
from .loader import TELEMETRY_TABLES


def _resolve_active_records(sub: dict[str, Any]) -> Any:
    """Extracts active KV count uniformly from substrate purity payloads."""
    if sub.get("active_records") is not None:
        return sub.get("active_records")
    sq = sub.get("sqlite") or {}
    return sq.get("n_active") if sq.get("n_active") is not None else sq.get("active_count")


def _json_clean(obj: Any) -> Any:
    """Recursively converts NaN/Inf floats to None and NumPy/Polars types to JSON-safe primitives."""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return None if not math.isfinite(v) else v
    if isinstance(obj, np.ndarray):
        return [_json_clean(x) for x in obj.tolist()]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _json_clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_clean(v) for v in obj]
    return str(obj)


def _fmt(val: Any, digits: int = 4) -> str:
    if val is None:
        return "n/a"
    if isinstance(val, bool):
        return str(val)
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, (float, np.floating)):
        v = float(val)
        return "n/a" if not math.isfinite(v) else f"{v:.{digits}f}"
    return str(val)


def _num(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        v = float(val)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _bundle_table_counts(bundle: Any) -> dict[str, int]:
    counts: dict[str, int] = {}
    if bundle is None:
        return counts
    if isinstance(bundle, dict):
        src = bundle.get("tables") or bundle.get("frames") or bundle
        if isinstance(src, dict):
            for k, v in src.items():
                if isinstance(v, pl.DataFrame):
                    counts[str(k)] = int(v.height)
    else:
        tc = getattr(bundle, "table_counts", None)
        if isinstance(tc, dict):
            return {str(k): int(v) for k, v in tc.items()}
        for attr in ("tables", "frames"):
            src = getattr(bundle, attr, None)
            if callable(src):
                src = src()
            if isinstance(src, dict):
                for k, v in src.items():
                    if isinstance(v, pl.DataFrame):
                        counts[str(k)] = int(v.height)
        for name in TELEMETRY_TABLES:
            if name not in counts:
                v = getattr(bundle, name, None)
                if isinstance(v, pl.DataFrame):
                    counts[name] = int(v.height)
    return counts


def _drift_sections(contract: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Split the EDA drift payload into (intra_pid_temporal_drift, cross_pid_drift).

    halves_drift() computes the intra-PID temporal H1-vs-H2 split as the PRIMARY drift
    (aliased under the legacy `drift` key) and reports cross-PID drift in its own
    section; this reader understands both the new keys and the legacy alias.
    """
    layer5 = ((contract.get("eda") or {}).get("full") or {}).get("layer5") or {}
    if not isinstance(layer5, dict):
        return {}, {}
    intra = layer5.get("intra_pid_temporal_drift") or layer5.get("intra_pid_drift") or {}
    cross = layer5.get("cross_pid_drift") or {}
    if not intra:
        legacy = layer5.get("drift")
        if isinstance(legacy, list):
            intra = {"rows": len(legacy), "drift": legacy}
        elif isinstance(legacy, dict):
            intra = legacy
    return (intra if isinstance(intra, dict) else {}, cross if isinstance(cross, dict) else {})


def _drift_shift_moderate(payload: dict[str, Any]) -> tuple[int, int, int]:
    """Return (shift, moderate, rows) verdict counts from a drift payload."""
    if not isinstance(payload, dict) or not payload:
        return 0, 0, 0
    rows = payload.get("drift")
    if not isinstance(rows, list):
        rows = payload.get("rows")
    if not isinstance(rows, list):
        return int(_num(payload.get("shift")) or 0), int(_num(payload.get("moderate")) or 0), int(_num(payload.get("rows")) or 0)
    verdicts = [str(r.get("verdict") or r.get("status") or "").upper() for r in rows if isinstance(r, dict)]
    return verdicts.count("SHIFT"), verdicts.count("MODERATE"), len(rows)


def build_executive_scorecard_dict(contract: dict[str, Any]) -> dict[str, Any]:
    """Evaluates the 8 canonical AGI/Data-Science axes with PASS/WARN/FAIL verdicts and actions."""
    wm = contract.get("world_model_jepa") or {}
    cal = contract.get("calibration_gate") or {}
    sys2 = contract.get("system2_z3_oed") or {}
    slp = contract.get("sleep_l3") or {}
    cen = contract.get("census") or {}
    dep = contract.get("dependence_drift") or contract.get("dependence_and_drift") or {}
    sub = contract.get("substrate_purity") or {}
    topo = contract.get("topology") or {}

    axes: list[dict[str, Any]] = []

    # 1. World Model (Lie-JEPA)
    mean_cos = _num(wm.get("mean_cos"))
    dist_lag1_mae = _num(wm.get("dist_lag1_mae"))
    wm_stat = str(wm.get("status") or "").upper()
    if mean_cos is None:
        axes.append({
            "axis": "1. World Model (Lie-JEPA)",
            "status": "WARN",
            "evidence": "No state_ticks JEPA cosine observations",
            "action": "Collect state_ticks telemetry with jepa_cosine_dist active.",
        })
    elif wm_stat == "FAIL" or mean_cos < 0.35:
        axes.append({
            "axis": "1. World Model (Lie-JEPA)",
            "status": "FAIL",
            "evidence": f"mean_cos={_fmt(mean_cos, 3)}, dist_lag1_mae={_fmt(dist_lag1_mae, 4)}",
            "action": "Inspect JEPA predictor collapse / Stiefel ortho error and verify VICReg variance term.",
        })
    elif wm_stat == "WARN" or mean_cos < 0.65:
        axes.append({
            "axis": "1. World Model (Lie-JEPA)",
            "status": "WARN",
            "evidence": f"mean_cos={_fmt(mean_cos, 3)}, dist_lag1_mae={_fmt(dist_lag1_mae, 4)}",
            "action": "Tune L1-JEPA EMA target rate and verify predictor cosine stays above quality floor.",
        })
    else:
        axes.append({
            "axis": "1. World Model (Lie-JEPA)",
            "status": "PASS",
            "evidence": f"mean_cos={_fmt(mean_cos, 3)}, dist_lag1_mae={_fmt(dist_lag1_mae, 4)}",
            "action": "None — Lie-JEPA predictive alignment healthy.",
        })

    # 2. Gate & Calibration (ECE/Conformal PID)
    ece = _num(cal.get("ece"))
    brier = _num(cal.get("brier_score"))
    cov = _num(cal.get("conformal_coverage"))
    if ece is None or brier is None:
        axes.append({
            "axis": "2. Gate & Calibration (ECE/Conformal PID)",
            "status": "WARN",
            "evidence": "Insufficient ops_recall gate observations",
            "action": "Record >=20 ops_recall rows with gate_top_score and outcome.",
        })
    elif ece > 0.25 or brier > 0.35:
        axes.append({
            "axis": "2. Gate & Calibration (ECE/Conformal PID)",
            "status": "FAIL",
            "evidence": f"ECE={_fmt(ece, 4)}, Brier={_fmt(brier, 4)}, Cov={_fmt(cov, 3)}",
            "action": "Recalibrate PAVA isotonic curves via `pixi run calibrate` and tighten Conformal PID alpha.",
        })
    elif ece > 0.12 or (cov is not None and cov < 0.75):
        axes.append({
            "axis": "2. Gate & Calibration (ECE/Conformal PID)",
            "status": "WARN",
            "evidence": f"ECE={_fmt(ece, 4)}, Brier={_fmt(brier, 4)}, Cov={_fmt(cov, 3)}",
            "action": "Review Conformal PID threshold drift and symbolic/prose score separation.",
        })
    else:
        axes.append({
            "axis": "2. Gate & Calibration (ECE/Conformal PID)",
            "status": "PASS",
            "evidence": f"ECE={_fmt(ece, 4)}, Brier={_fmt(brier, 4)}, Cov={_fmt(cov, 3)}",
            "action": "None — gate calibration and conformal coverage within SLA.",
        })

    # 3. Uncertainty Simplex
    shares = cal.get("simplex_shares") or (cal.get("uncertainty_simplex") or {}).get("simplex_shares") or {}
    ua = _num(shares.get("aleatoric") or shares.get("u_alea"))
    ue = _num(shares.get("epistemic") or shares.get("u_epist"))
    uc = _num(shares.get("contradiction") or shares.get("u_contra"))
    if ua is None or ue is None or uc is None:
        axes.append({
            "axis": "3. Uncertainty Simplex",
            "status": "WARN",
            "evidence": "Uncertainty simplex shares unavailable",
            "action": "Verify u_alea_nats, u_epist_nats, u_contra_nats emission in state_ticks.",
        })
    else:
        tot = ua + ue + uc
        if abs(tot - 1.0) > 0.05 or max(ua, ue, uc) > 0.96:
            axes.append({
                "axis": "3. Uncertainty Simplex",
                "status": "WARN",
                "evidence": f"alea={ua:.3f}, epist={ue:.3f}, contra={uc:.3f} (sum={tot:.3f})",
                "action": "Inspect degenerate uncertainty component dominance or normalization.",
            })
        else:
            axes.append({
                "axis": "3. Uncertainty Simplex",
                "status": "PASS",
                "evidence": f"alea={ua:.3f}, epist={ue:.3f}, contra={uc:.3f}",
                "action": "None — balanced uncertainty decomposition.",
            })

    # 4. System-2 / Z3 SMT / OED
    mcts_sims = _num(
        sys2.get("mcts_mean_sims")
        or sys2.get("mean_mcts_simulations")
        or ((sys2.get("system2") or {}).get("mcts_simulations") or {}).get("mean")
    )
    smt_rate = _num(
        sys2.get("smt_unsat_rate")
        if sys2.get("smt_unsat_rate") is not None
        else (sys2.get("oed_z3") or {}).get("smt_unsat_rate")
    )
    oed_rate = _num(sys2.get("oed_frontier_closed_rate") or sys2.get("oed_closure_ratio"))
    sys2_stat = str(sys2.get("status") or "").upper()
    if mcts_sims is None and smt_rate is None and oed_rate is None:
        axes.append({
            "axis": "4. System-2 / Z3 SMT / OED",
            "status": "WARN",
            "evidence": "No ops_system2 / ops_write Z3 & OED observations",
            "action": "Verify System-2 MCTS and Z3 SMT telemetry emission.",
        })
    elif sys2_stat == "FAIL" or (smt_rate is not None and smt_rate >= 0.10):
        axes.append({
            "axis": "4. System-2 / Z3 SMT / OED",
            "status": "FAIL",
            "evidence": f"MCTS_mean={_fmt(mcts_sims, 1)}, SMT_unsat={_fmt(smt_rate, 3)}, OED_closed={_fmt(oed_rate, 3)}",
            "action": "Audit System-2 VoC gating and Z3 UNSAT conflict spikes.",
        })
    elif sys2_stat == "WARN" or (smt_rate is not None and smt_rate >= 0.03):
        axes.append({
            "axis": "4. System-2 / Z3 SMT / OED",
            "status": "WARN",
            "evidence": f"MCTS_mean={_fmt(mcts_sims, 1)}, SMT_unsat={_fmt(smt_rate, 3)}, OED_closed={_fmt(oed_rate, 3)}",
            "action": "Monitor System-2 VoC allocation and Z3 UNSAT conflict rate.",
        })
    else:
        axes.append({
            "axis": "4. System-2 / Z3 SMT / OED",
            "status": "PASS" if sys2_stat in ("PASS", "OK", "") else "WARN",
            "evidence": f"MCTS_mean={_fmt(mcts_sims, 1)}, SMT_unsat={_fmt(smt_rate, 3)}, OED_closed={_fmt(oed_rate, 3)}",
            "action": "None — System-2 / SMT / OED nominal." if sys2_stat in ("PASS", "OK", "") else "Monitor System-2 VoC allocation.",
        })

    # 5. Sleep L3 ITS & Plasticity
    d01 = _num(slp.get("delta_coh_l0_l1"))
    d12 = _num(slp.get("delta_coh_l1_l2"))
    mala = _num(slp.get("mala_acceptance_rate") or (slp.get("mala") or {}).get("acceptance_mean"))
    mdl = _num(slp.get("mdl_bits_saved") if slp.get("mdl_bits_saved") is not None else slp.get("mdl_bits_saved_total"))
    slp_stat = str(slp.get("status") or "").upper()
    if d01 is None and mala is None:
        axes.append({
            "axis": "5. Sleep L3 ITS & Plasticity",
            "status": "WARN",
            "evidence": "No ops_sleep cycles recorded",
            "action": "Trigger sleep consolidation cycle (`session/end`) to measure L3 ITS.",
        })
    elif slp_stat == "FAIL" or (d01 is not None and d01 < -0.10):
        axes.append({
            "axis": "5. Sleep L3 ITS & Plasticity",
            "status": "FAIL",
            "evidence": f"dCoh01={_fmt(d01, 4)}, dCoh12={_fmt(d12, 4)}, MALA={_fmt(mala, 3)}, MDL={_fmt(mdl, 2)}",
            "action": "Inspect sleep NREM/REM2 coherence regression and MALA step-size scaling.",
        })
    elif mala is not None and not (0.25 <= mala <= 0.85):
        axes.append({
            "axis": "5. Sleep L3 ITS & Plasticity",
            "status": "WARN",
            "evidence": f"dCoh01={_fmt(d01, 4)}, dCoh12={_fmt(d12, 4)}, MALA={_fmt(mala, 3)}, MDL={_fmt(mdl, 2)}",
            "action": "Tune MALA proposal variance toward target acceptance band [0.35, 0.75].",
        })
    else:
        axes.append({
            "axis": "5. Sleep L3 ITS & Plasticity",
            "status": "PASS",
            "evidence": f"dCoh01={_fmt(d01, 4)}, dCoh12={_fmt(d12, 4)}, MALA={_fmt(mala, 3)}, MDL={_fmt(mdl, 2)}",
            "action": "None — sleep consolidation and MALA acceptance healthy.",
        })

    # 6. System-1 Latency & Cache-Hit
    # Each RPC class carries its own threshold (hot / control_feedback / batch_sync), so no
    # single mixed key can mask a class-level breach. The legacy mixed RPC latency alias is
    # gone from census, and the `all_latency_ms` roll-up is shown but never scored twice.
    sla = cen.get("sla_checks") or {}
    breaches = [
        k
        for k, v in sla.items()
        if isinstance(v, dict)
        and k != "ops_rpc.all_latency_ms"
        and v.get("threshold_ms") is not None
        and _num(v.get("p95")) is not None
        and float(v["p95"]) > float(v["threshold_ms"])
    ]
    hit_p50 = _num(sys2.get("cache_hit_p50_ms"))
    miss_p50 = _num(sys2.get("cache_miss_p50_ms"))
    if not sla and hit_p50 is None:
        axes.append({
            "axis": "6. System-1 Latency & Cache-Hit",
            "status": "WARN",
            "evidence": "No span SLA telemetry recorded",
            "action": "Ensure ops_recall / ops_write span_*_ms columns are populated.",
        })
    elif breaches:
        worst = max(breaches, key=lambda k: float(sla[k]["p95"]) / max(1e-6, float(sla[k]["threshold_ms"])))
        axes.append({
            "axis": "6. System-1 Latency & Cache-Hit",
            "status": "FAIL" if len(breaches) >= 2 or float(sla[worst]["p95"]) > 2.0 * float(sla[worst]["threshold_ms"]) else "WARN",
            "evidence": f"SLA breaches={breaches}; worst {worst} p95={_fmt(sla[worst].get('p95'), 2)}ms vs {_fmt(sla[worst].get('threshold_ms'), 1)}ms; hit_p50={_fmt(hit_p50, 2)}ms",
            "action": f"Profile hot span `{worst}` and verify ONNX query cache-hit path.",
        })
    else:
        axes.append({
            "axis": "6. System-1 Latency & Cache-Hit",
            "status": "PASS",
            "evidence": f"0/{len(sla)} SLA breaches; hit_p50={_fmt(hit_p50, 2)}ms, miss_p50={_fmt(miss_p50, 2)}ms",
            "action": "None — System-1 latency within SLA budget.",
        })

    # 7. Dependence & Stationarity
    dep_stat = str(dep.get("status") or "").upper()
    max_psi = _num(dep.get("max_psi"))
    if max_psi is None and isinstance(dep.get("psi_drift"), dict):
        pvals = [_num(v.get("psi") if isinstance(v, dict) else v) for v in dep["psi_drift"].values()]
        pvals = [v for v in pvals if v is not None]
        max_psi = max(pvals) if pvals else None
    if max_psi is None and isinstance(dep.get("drift"), dict):
        pvals = []
        for scopes in dep["drift"].values():
            if isinstance(scopes, dict):
                for sc in scopes.values():
                    if isinstance(sc, dict):
                        pv = _num(sc.get("psi"))
                        if pv is not None:
                            pvals.append(pv)
        max_psi = max(pvals) if pvals else None
    mp_info = dep.get("marchenko_pastur") or dep.get("pca_spectrum") or {}
    n_sig = mp_info.get("n_signal_modes") if mp_info.get("n_signal_modes") is not None else mp_info.get("n_signal_axes")
    if dep_stat in ("INSUFFICIENT_DATA", "EMPTY", ""):
        axes.append({
            "axis": "7. Dependence & Stationarity",
            "status": "WARN" if not dep else "PASS",
            "evidence": f"status={dep_stat or 'n/a'}, max_PSI={_fmt(max_psi, 3)}, sig_axes={_fmt(n_sig, 0)}",
            "action": "Collect longer stationary trajectory window (>=40 state ticks)." if not dep else "None.",
        })
    elif max_psi is not None and max_psi >= 0.25:
        axes.append({
            "axis": "7. Dependence & Stationarity",
            "status": "WARN",
            "evidence": f"max_PSI={max_psi:.3f} >= 0.25, sig_axes={_fmt(n_sig, 0)}",
            "action": "Inspect distribution shift across PIDs / time windows and verify regime stability.",
        })
    else:
        axes.append({
            "axis": "7. Dependence & Stationarity",
            "status": "PASS",
            "evidence": f"max_PSI={_fmt(max_psi, 3)}, sig_axes={_fmt(n_sig, 0)}",
            "action": "None — manifold dependence & drift within bounds.",
        })

    # 8. Substrate Integrity (H3 & Ontology)
    h3 = _num(sub.get("h3_raw_chat_share"))
    sub_stat = str(sub.get("status") or "").upper()
    active_cnt = _resolve_active_records(sub)
    miss_vec = topo.get("missing_vectors_excluded")
    if not sub or sub_stat in ("SKIPPED", "MISSING", "EMPTY", "NO_DATA"):
        axes.append({
            "axis": "8. Substrate Integrity (H3 & Ontology)",
            "status": "WARN",
            "evidence": f"Substrate audit {sub_stat.lower() or 'skipped'}; topology_excluded_vec={_fmt(miss_vec, 0)}",
            "action": "Run without `--no-substrate` against atlas.db to audit H3 raw-chat leakage & ontology.",
        })
    elif sub_stat == "FAIL" or (h3 is not None and h3 > H3_FAIL_THRESHOLD):
        axes.append({
            "axis": "8. Substrate Integrity (H3 & Ontology)",
            "status": "FAIL",
            "evidence": f"H3 raw_chat_share={_fmt(h3, 3)}, status={sub_stat}",
            "action": "Purge raw chat leakage from durable KV and tighten write-path ontology guard.",
        })
    elif h3 is not None and h3 > H3_WARN_THRESHOLD:
        axes.append({
            "axis": "8. Substrate Integrity (H3 & Ontology)",
            "status": "WARN",
            "evidence": f"H3 raw_chat_share={_fmt(h3, 3)}, status={sub_stat}",
            "action": "Review shadow_worker extraction filters for conversational prose leakage.",
        })
    else:
        axes.append({
            "axis": "8. Substrate Integrity (H3 & Ontology)",
            "status": "PASS",
            "evidence": f"H3 raw_chat_share={_fmt(h3, 3)}, active={_fmt(active_cnt, 0)}, topo_nodes={_fmt(topo.get('n_nodes'), 0)}",
            "action": "None — substrate integrity & ontology clean.",
        })

    # 9. Deep EDA (L1-L5: KSG-MI/TE/lead-lag/DAG/regimes/drift/anomalies)
    eda = contract.get("eda") or {}
    es = eda.get("summary") or {}
    eda_stat = str(eda.get("status") or "not_run").lower()
    if eda_stat != "ok" or not es:
        axes.append({
            "axis": "9. Deep EDA (L1-L5)",
            "status": "WARN",
            "evidence": f"EDA {eda_stat}; reason={eda.get('reason') or 'n/a'}",
            "action": "Run without `--no-eda` so MI/TE/DAG/drift reach the scorecard.",
        })
    else:
        drift = es.get("drift") or {}
        intra_drift, cross_drift = _drift_sections(contract)
        intra_shift, intra_mod, intra_rows = _drift_shift_moderate(intra_drift)
        cross_shift, cross_mod, _cross_rows = _drift_shift_moderate(cross_drift)
        if not intra_drift:
            # Legacy callers only carried the EDA summary counters (no per-row payload).
            intra_shift = int(drift.get("shift") or 0)
            intra_mod = int(drift.get("moderate") or 0)
        mi_top_raw = (es.get("mi_top_pairs") or [None])[0]
        if isinstance(mi_top_raw, dict):
            mi_top = {
                "src": mi_top_raw.get("source") or mi_top_raw.get("src"),
                "dst": mi_top_raw.get("target") or mi_top_raw.get("dst"),
                "val": mi_top_raw.get("mi_ksg", mi_top_raw.get("value")),
            }
        elif isinstance(mi_top_raw, (list, tuple)) and len(mi_top_raw) >= 3:
            mi_top = {"src": mi_top_raw[0], "dst": mi_top_raw[1], "val": mi_top_raw[2]}
        else:
            mi_top = {}
        ev_eda = (
            f"rows={_fmt(es.get('runtime_rows'), 0)}, cols={_fmt(es.get('metric_cols_used'), 0)}/{_fmt(es.get('metric_cols_total'), 0)}, "
            f"dCor_max={_fmt(es.get('dcor_max'), 3)}, MI_top={_fmt(mi_top.get('val'), 3)} "
            f"({mi_top.get('src')}<->{mi_top.get('dst')}), "
            f"drift_intra SHIFT={intra_shift}/MODERATE={intra_mod} (n={intra_rows}), "
            f"drift_cross SHIFT={cross_shift}/MODERATE={cross_mod}, "
            f"DAG_edges={_fmt(es.get('dag_edges'), 0)}, anomalies={_fmt((es.get('anomalies') or {}).get('count'), 0)}"
        )
        if intra_shift > 0:
            axes.append({
                "axis": "9. Deep EDA (L1-L5)",
                "status": "WARN",
                "evidence": ev_eda,
                "action": "Intra-PID temporal H1/H2 SHIFT: re-estimate per half; pooled stats are invalid for shifted metrics.",
            })
        elif cross_shift > 0:
            axes.append({
                "axis": "9. Deep EDA (L1-L5)",
                "status": "WARN",
                "evidence": ev_eda,
                "action": "Cross-PID SHIFT: separate PID lineages, do not pool state_ticks across PIDs when comparing distributions.",
            })
        else:
            axes.append({
                "axis": "9. Deep EDA (L1-L5)",
                "status": "PASS",
                "evidence": ev_eda,
                "action": "None — dependence, dynamics and drift within bounds.",
            })

    # 10. Closed-Loop Control Laws (L1-L6)
    ctl = contract.get("control_loops") or {}
    ccounts = ctl.get("counts") or {}
    cverdicts = ctl.get("verdicts") or []
    broken_ids = [str(v.get("loop_id")) for v in cverdicts if str(v.get("status")).upper() == "BROKEN"]
    warn_ids = [str(v.get("loop_id")) for v in cverdicts if str(v.get("status")).upper() == "WARN"]
    insuff = int(ccounts.get("INSUFFICIENT_DATA") or 0)
    if not cverdicts:
        axes.append({
            "axis": "10. Closed-Loop Control (L1-L6)",
            "status": "WARN",
            "evidence": "control-law auditor not run",
            "action": "Run without `--no-control-loops` to audit L1-L6 against ops telemetry.",
        })
    elif broken_ids:
        axes.append({
            "axis": "10. Closed-Loop Control (L1-L6)",
            "status": "FAIL",
            "evidence": f"BROKEN={len(broken_ids)} {broken_ids}, WARN={len(warn_ids)} {warn_ids}, INSUFFICIENT={insuff}",
            "action": f"Re-open broken laws {broken_ids}: the written control law is not the law the actuator enforces.",
        })
    elif warn_ids or insuff:
        axes.append({
            "axis": "10. Closed-Loop Control (L1-L6)",
            "status": "WARN",
            "evidence": f"PASS={_fmt(ccounts.get('PASS'), 0)}, WARN={len(warn_ids)} {warn_ids}, INSUFFICIENT={insuff}",
            "action": "Tighten the weak loops or extend the telemetry window for insufficient-data laws.",
        })
    else:
        axes.append({
            "axis": "10. Closed-Loop Control (L1-L6)",
            "status": "PASS",
            "evidence": f"PASS={_fmt(ccounts.get('PASS'), 0)}/6 loops closed on live telemetry",
            "action": "None — all six control laws hold.",
        })

    counts = {
        "pass": sum(1 for a in axes if a["status"] == "PASS"),
        "warn": sum(1 for a in axes if a["status"] == "WARN"),
        "fail": sum(1 for a in axes if a["status"] == "FAIL"),
    }
    overall = "FAIL" if counts["fail"] > 0 else ("WARN" if counts["warn"] > 2 else "PASS")
    return _json_clean({
        "overall_verdict": overall,
        "counts": counts,
        "axes": axes,
    })


def _render_executive_scorecard_md(contract: dict[str, Any], scorecard: dict[str, Any]) -> str:
    meta = contract.get("meta") or {}
    tables = meta.get("tables") or {}
    counts = scorecard.get("counts") or {}
    lines = [
        "# ATLAS SOTA Data Science — Executive Scorecard",
        "",
        f"- **Overall Verdict:** **{scorecard.get('overall_verdict', 'WARN')}** "
        f"(PASS={counts.get('pass', 0)}, WARN={counts.get('warn', 0)}, FAIL={counts.get('fail', 0)})",
        f"- **Total Telemetry Rows:** `{meta.get('total_rows', 0)}` | **Tables:** `{tables}`",
        f"- **Qualifying PIDs:** `{meta.get('qualifying_pids', [])}` | **Generated:** `{meta.get('generated_at', 'n/a')}`",
        "",
        f"## {len(scorecard.get('axes') or [])}-Axis Engineering Scorecard",
        "",
        "| Axis | Verdict | Quantitative Evidence | Recommended Action |",
        "|---|---|---|---|",
    ]
    for ax in scorecard.get("axes") or []:
        lines.append(
            f"| {ax['axis']} | **{ax['status']}** | {ax['evidence']} | {ax['action']} |"
        )
    lines.append("")
    return "\n".join(lines)


def _render_census_appendix_md(contract: dict[str, Any], bundle: Any) -> str:
    meta = contract.get("meta") or {}
    cen = contract.get("census") or {}
    sla = cen.get("sla_checks") or {}
    raw_tables = meta.get("tables") or _bundle_table_counts(bundle)
    tables = {tbl: int(raw_tables.get(tbl, 0)) for tbl in TELEMETRY_TABLES}
    for tbl, cnt in raw_tables.items():
        if tbl not in tables:
            tables[tbl] = int(cnt)
    sub = contract.get("substrate_purity") or {}
    topo = contract.get("topology") or {}
    active_cnt = _resolve_active_records(sub)

    lines = [
        "# ATLAS Telemetry Census & Substrate Appendix",
        "",
        "## 1. Ingestion & Table Volume",
        "",
        "| Table | Rows |",
        "|---|---:|",
    ]
    for tbl, cnt in tables.items():
        lines.append(f"| `{tbl}` | {cnt} |")
    if not tables:
        lines.append("| *(no tables)* | 0 |")

    lines.extend([
        "",
        "## 2. Latency Span SLA Checks",
        "",
        "| Span | N | p50 (ms) | p95 (ms) | Threshold (ms) | Status |",
        "|---|---:|---:|---:|---:|---|",
    ])
    for span, item in sorted(sla.items()):
        if not isinstance(item, dict):
            continue
        p95 = _num(item.get("p95"))
        thr = _num(item.get("threshold_ms"))
        st_lbl = item.get("status") or ("FAIL" if (p95 is not None and thr is not None and p95 > thr) else "PASS")
        lines.append(
            f"| `{span}` | {_fmt(item.get('n'), 0)} | {_fmt(item.get('p50'), 3)} | {_fmt(p95, 3)} | {_fmt(thr, 1)} | {st_lbl} |"
        )
    if not sla:
        lines.append("| *(no span SLA entries)* | 0 | n/a | n/a | n/a | n/a |")

    lines.extend([
        "",
        "## 3. Substrate Purity & Memory Topology Summary",
        "",
        f"- **Substrate Status:** `{sub.get('status', 'skipped')}` | **Active Records:** `{active_cnt if active_cnt is not None else 'n/a'}` | **H3 Raw Chat Share:** `{_fmt(sub.get('h3_raw_chat_share'), 4)}`",
        f"- **Topology Status:** `{topo.get('status', 'not_run')}` | **Nodes:** `{topo.get('n_nodes', 0)}` | **Excluded (missing vec):** `{topo.get('missing_vectors_excluded', 0)}` | **Silhouette:** `{_fmt(topo.get('silhouette'), 4)}` | **Trustworthiness:** `{_fmt(topo.get('trustworthiness'), 4)}` | **Modularity Q:** `{_fmt(topo.get('modularity_q'), 4)}`",
        "",
        "## 4. Census Diagnostics",
        "",
    ])
    for heading, key in (
        ("Constant Columns", "constant_columns"),
        ("Saturated Columns", "saturated_columns"),
        ("Empty Subspans", "empty_subspans"),
    ):
        bucket = cen.get(key) or {}
        if isinstance(bucket, dict) and bucket:
            summary = ", ".join(f"`{t}`: {', '.join(str(c) for c in cols)}" for t, cols in sorted(bucket.items()) if cols)
            lines.append(f"- **{heading}:** {summary or 'none'}")
        else:
            lines.append(f"- **{heading}:** none")
    miss = cen.get("missingness_by_event") or {}
    if isinstance(miss, dict) and miss:
        high_miss = {
            t: [f"{c} ({v * 100:.1f}%)" for c, v in cols.items() if isinstance(v, (int, float)) and v > 0.0]
            for t, cols in miss.items()
            if isinstance(cols, dict)
        }
        high_str = ", ".join(f"`{t}`: {', '.join(items[:8])}" for t, items in sorted(high_miss.items()) if items)
        lines.append(f"- **Missingness:** {high_str or '0% NULLs across populated tables'}")
    else:
        lines.append("- **Missingness:** n/a")
    lines.append("")
    lines.extend(_render_full_metric_profiles_md(contract))
    return "\n".join(lines)


_TIME_LIKE_EXACT = frozenset({
    "epoch_s", "mono_ns", "ts", "ts_dt", "dt_s", "seq_id", "t_mono", "monotonic_ns",
})
_ID_LIKE_EXACT = frozenset({"pid", "cid", "session_id", "event_id", "segment_id", "rev"})
_TIME_SUFFIXES = ("_ns", "_ms", "_s", "_us")


def _column_class(name: str) -> str:
    """Classifies a telemetry column: `czasowa`, `identyfikator` or `metryka`."""
    bare = name.split(".")[-1]
    if bare in _TIME_LIKE_EXACT:
        return "czasowa"
    if bare in _ID_LIKE_EXACT:
        return "identyfikator"
    if bare.startswith("span_") or bare.endswith(_TIME_SUFFIXES):
        return "czasowa"
    return "metryka"


def _column_meaning(name: str) -> str:
    """Returns the documented meaning of a column by delegating directly to `census.explain_column`."""
    return explain_column(name) or "—"


def _render_full_metric_profiles_md(contract: dict[str, Any]) -> list[str]:
    """PROFIL KAŻDEJ kolumny z census (n/null%/mean/std/min/p50/p95/p99/max + klasa + objaśnienie).

    Bramka V366: appendix raportuje pełny inwentarz metryk, nie wyłącznie 16 spanów SLA.
    """
    cen = contract.get("census") or {}
    tables = cen.get("tables") or {}
    if not isinstance(tables, dict) or not tables:
        return ["## 5. Full Census Column Profiles", "", "*Brak danych census w kontrakcie.*", ""]

    total_cols = 0
    metric_cols = 0
    out: list[str] = [
        "## 5. Full Census Column Profiles (all tables, all columns)",
        "",
        "Każda kolumna liczbowa z census jest profilowana poniżej: pokrycie (`n`, `null%`), "
        "rozkład (`min`/`p50`/`p95`/`p99`/`max`), dyspersja (`std`) oraz objaśnienie. "
        "Klasa `czasowa`/`identyfikator` oznacza kolumnę wyłączoną z orzekania o metrykach.",
        "",
    ]
    for tbl, payload in sorted(tables.items()):
        cols = (payload or {}).get("columns") or {}
        if not cols:
            continue
        rows_count = (payload or {}).get("rows", "n/a")
        out.extend([
            f"### 5.{len([1 for line in out if line.startswith('### 5.')]) + 1} `{tbl}` (rows={rows_count}, cols={len(cols)})",
            "",
            "| Column | n | null% | mean | std | min | p50 | p95 | p99 | max | Class | Meaning |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
        ])
        for col, prof in cols.items():
            if not isinstance(prof, dict):
                continue
            cls = _column_class(col)
            total_cols += 1
            if cls == "metryka":
                metric_cols += 1
            out.append(
                f"| `{tbl}.{col}` | {_fmt(prof.get('n'), 0)} | {_fmt(prof.get('null_pct'), 2)} | "
                f"{_fmt(prof.get('mean'), 4)} | {_fmt(prof.get('std'), 4)} | {_fmt(prof.get('min'), 4)} | "
                f"{_fmt(prof.get('p50'), 4)} | {_fmt(prof.get('p95'), 4)} | {_fmt(prof.get('p99'), 4)} | "
                f"{_fmt(prof.get('max'), 4)} | {cls} | {_column_meaning(col)} |"
            )
        out.append("")

    consts = cen.get("constant_columns") or {}
    out.extend([
        "### 5.Z Inventory Totals & Constant Columns",
        "",
        f"- Kolumny sprofilowane łącznie: **{total_cols}** (metryki: **{metric_cols}**, czasowe/identyfikatory: **{total_cols - metric_cols}**)",
    ])
    if isinstance(consts, dict) and consts:
        for tbl, vals in sorted(consts.items()):
            if isinstance(vals, dict) and vals:
                joined = ", ".join(f"`{k}`={v!r}" for k, v in sorted(vals.items())[:40])
                out.append(f"- `{tbl}` stałe (uniq=1): {joined}")
            elif isinstance(vals, list) and vals:
                joined = ", ".join(f"`{c}`" for c in sorted(vals)[:40])
                out.append(f"- `{tbl}` stałe (uniq=1): {joined}")
    else:
        out.append("- Brak kolumn o unikalnej wartości (census.constant_columns puste).")
    out.append("")
    return out


def _nested(value: Any, key: str) -> Any:
    """Returns value[key] for dict payloads, otherwise the value itself (int/str shapes vary)."""
    if isinstance(value, dict):
        return value.get(key)
    return value


def build_evidence_cards(contract: dict[str, Any]) -> list[dict[str, Any]]:
    """Build concise root-cause Evidence Cards for every FAIL/WARN axis in scorecard."""
    scorecard = contract.get("scorecard") or {}
    axes = scorecard.get("axes") or []
    rd = contract.get("ring_diagnostics") or {}
    sub = contract.get("substrate_purity") or {}
    cross = contract.get("cross_telemetry") or {}
    eda = contract.get("eda") or {}
    ctl = contract.get("control_loops") or {}

    sq = sub.get("sqlite") or {}
    at_st = cross.get("atlas_state") or {}
    parity = at_st.get("kv_vector_parity") or {}
    wr_strat = rd.get("ops_write_stratified") or {}
    rec_strat = rd.get("ops_recall_stratified") or {}
    tail = rd.get("tail_attribution") or {}
    rpc_sum = rd.get("rpc_summary") or {}
    model_st = rd.get("model_states") or {}
    me_sum = rd.get("module_events_summary") or {}

    cards: list[dict[str, Any]] = []
    for ax in axes:
        status = str(ax.get("status") or "").upper()
        if status not in ("FAIL", "WARN"):
            continue
        axis_name = str(ax.get("axis") or "")
        details: list[str] = [str(ax.get("evidence") or "")]
        top_offenders: list[str] = []

        if "JEPA" in axis_name:
            l1_m = model_st.get("l1_jepa_hopfield") or {}
            w_s = l1_m.get("w_s_stats") or {}
            if w_s.get("available"):
                details.append(f"w_s frob={w_s.get('frob_norm')} eff_rank={w_s.get('effective_rank')}")
            for rg in ((rd.get("state_ticks_stratified") or {}).get("by_regime") or [])[:4]:
                m_j = (rg.get("metrics") or {}).get("jepa_cosine_dist") or {}
                dist_p50 = _num(m_j.get("p50"))
                # jepa_cosine_dist is a DISTANCE: report it as cosine similarity (1 - dist).
                cos_p50 = round(1.0 - dist_p50, 4) if dist_p50 is not None else None
                top_offenders.append(f"{rg.get('regime_name')} (n={rg.get('n')}, cos_p50={cos_p50})")
        elif "System-2" in axis_name or "SMT" in axis_name:
            sigs = me_sum.get("operational_signatures") or {}
            if sigs.get("SMT_BLOCK"):
                details.append(f"SMT_BLOCK warnings={sigs['SMT_BLOCK']}")
            for pat in (wr_strat.get("top_block_patterns") or [])[:5]:
                top_offenders.append(f"{pat.get('pattern')} ({pat.get('count')}x)")
            for src in (wr_strat.get("by_source") or [])[:3]:
                details.append(f"write_source={src.get('source')} n={src.get('n')} ({src.get('share_pct')}%)")
        elif "Latency" in axis_name:
            rtail = tail.get("recall_tail") or {}
            if rtail.get("n_tail"):
                details.append(
                    f"recall >p95 (n={rtail.get('n_tail')}): cache_miss={rtail.get('cache_miss_pct')}%, "
                    f"gather_share={rtail.get('gather_share_pct')}%, concurrent_sleep_sync={rtail.get('concurrent_sleep_or_sync_pct')}%"
                )
            cache_sum = rec_strat.get("cache_summary") or {}
            if cache_sum.get("onnx_q_speedup_ms") is not None:
                details.append(f"cache hit speedup onnx_q={cache_sum.get('onnx_q_speedup_ms')}ms")
            errs = (rpc_sum.get("rpc_errors") or {}).get("total_errors", 0)
            if errs:
                top_offenders.append(f"rpc_errors={errs}")
            for bm in ((rpc_sum.get("rpc_errors") or {}).get("by_method") or [])[:3]:
                top_offenders.append(f"err:{bm.get('method')} ({bm.get('count')}x)")
            rejects = (rpc_sum.get("functional_rejects") or {}).get("total_rejects", 0)
            if rejects:
                top_offenders.append(f"functional_rejects={rejects} (intended epistemic, not failures)")
            for row in (rpc_sum.get("by_method_status") or [])[:4]:
                if row.get("rpc_class") == "batch_sync_rpc":
                    top_offenders.append(f"batch_sync:{row.get('method')} p95={row.get('p95_ms')}ms")
        elif "Substrate" in axis_name:
            details.append(
                f"semantic_parity={parity.get('semantic_parity_ratio')} vs raw_parity={parity.get('raw_parity_ratio')}"
            )
            miss_pref = parity.get("missing_in_vector_by_prefix") or {}
            if miss_pref:
                top_offenders.append(
                    "missing_vec=" + ", ".join(f"{k}{v}" for k, v in list(miss_pref.items())[:5])
                )
            for pk, pv in list((sq.get("h3_by_prefix") or {}).items())[:4]:
                top_offenders.append(f"H3 {pk} ({pv.get('raw_records')} rec, {round(100.0 * float(pv.get('share_of_raw_bytes') or 0.0), 1)}%)")
            for sk, sv in list((sq.get("h3_by_source") or {}).items())[:3]:
                details.append(f"H3 source={sk}: {sv.get('raw_records')} rec")
        elif "Deep EDA" in axis_name:
            incs = ((eda.get("full") or {}).get("layer4") or {}).get("incidents") or []
            details.append(f"clustered_incidents={len(incs)}")
            for inc in incs[:3]:
                top_offenders.append(
                    f"inc#{inc.get('incident_id')} reg={inc.get('regime_id')} trigger={inc.get('trigger_metric')} D2={inc.get('peak_d2')}"
                )
        elif "Control" in axis_name:
            for v in ctl.get("verdicts") or []:
                if str(v.get("status") or "").upper() in ("BROKEN", "WARN"):
                    top_offenders.append(f"{v.get('loop_id')} ({v.get('status')}): {v.get('detail') or v.get('evidence')}")

        cards.append({
            "axis": axis_name,
            "status": status,
            "headline": str(ax.get("evidence") or ""),
            "action": str(ax.get("action") or ""),
            "details": [d for d in details if d],
            "top_offenders": top_offenders,
        })
    return cards


def _sla_category(span_name: str) -> str:
    if span_name == "ops_rpc.control_feedback_latency_ms":
        return "control_feedback_rpc"
    if span_name == "ops_rpc.hot_latency_ms":
        return "hot_rpc"
    if span_name == "ops_rpc.batch_sync_latency_ms":
        return "batch_sync_rpc"
    if span_name.startswith("ops_rpc."):
        return "rpc_all"
    return "span"


def _render_dashboard_html(
    contract: dict[str, Any],
    scorecard: dict[str, Any] | None = None,
    figures: list[str] | None = None,
    *,
    export_dir: Path | None = None,
) -> str:
    """Renders the ONE Evidence-First DS dashboard: window/ops bar, Scorecard, Evidence Cards, SLA, EDA & Control."""
    if scorecard is None:
        scorecard = contract.get("scorecard") or {}
    if figures is None:
        figures = list(contract.get("figures") or [])
    meta = contract.get("meta") or {}
    cen = contract.get("census") or {}
    sla = cen.get("sla_checks") or {}
    topo = contract.get("topology") or {}
    rd = contract.get("ring_diagnostics") or {}
    win = meta.get("window") or rd.get("window") or {}

    badge_colors = {"PASS": "#3fb950", "WARN": "#d29922", "FAIL": "#f85149"}
    axis_rows = []
    for ax in scorecard.get("axes") or []:
        col = badge_colors.get(ax["status"], "#8b949e")
        axis_rows.append(
            "<tr>"
            f"<td>{html.escape(str(ax['axis']))}</td>"
            f"<td><span class='badge' style='border-color:{col};color:{col}'>{html.escape(str(ax['status']))}</span></td>"
            f"<td>{html.escape(str(ax['evidence']))}</td>"
            f"<td>{html.escape(str(ax['action']))}</td>"
            "</tr>"
        )

    evidence_cards_list = build_evidence_cards(contract)
    ev_card_html = []
    for card in evidence_cards_list:
        col = badge_colors.get(card["status"], "#8b949e")
        det_li = "".join(f"<li>{html.escape(str(d))}</li>" for d in card.get("details") or [])
        off_li = "".join(f"<li><code>{html.escape(str(o))}</code></li>" for o in card.get("top_offenders") or [])
        ev_card_html.append(
            "<div class='card'>"
            f"<h3><span class='badge' style='border-color:{col};color:{col}'>{html.escape(card['status'])}</span> "
            f"{html.escape(card['axis'])}</h3>"
            f"<ul>{det_li}{off_li}</ul>"
            f"<p class='meta'>Action: {html.escape(card['action'])}</p>"
            "</div>"
        )
    evidence_section = (
        f"<h2>Evidence Cards (FAIL &amp; WARN Root Causes)</h2><div class='grid'>{''.join(ev_card_html)}</div>"
        if ev_card_html
        else "<h2>Evidence Cards</h2><p>All 10 scorecard axes passed — no active alerts.</p>"
    )

    sla_rows = []
    for span, item in sorted(sla.items()):
        if not isinstance(item, dict):
            continue
        exceeded = bool(item.get("exceeded"))
        st_lbl = "FAIL" if exceeded else "PASS"
        st_col = badge_colors.get(st_lbl, "#8b949e")
        cat = _sla_category(str(span))
        sla_rows.append(
            "<tr>"
            f"<td><code>{html.escape(str(span))}</code></td>"
            f"<td>{html.escape(cat)}</td>"
            f"<td><span class='badge' style='border-color:{st_col};color:{st_col}'>{st_lbl}</span></td>"
            f"<td>{html.escape(_fmt(item.get('n'), 0))}</td>"
            f"<td>{html.escape(_fmt(item.get('p50'), 3))}</td>"
            f"<td>{html.escape(_fmt(item.get('p95'), 3))}</td>"
            f"<td>{html.escape(_fmt(item.get('threshold_ms'), 1))}</td>"
            "</tr>"
        )

    eda = contract.get("eda") or {}
    es = eda.get("summary") or {}
    _intra_drift, _cross_drift = _drift_sections(contract)
    intra_shift, intra_mod, _intra_rows = _drift_shift_moderate(_intra_drift)
    cross_shift, cross_mod, _cross_rows = _drift_shift_moderate(_cross_drift)
    if not _intra_drift:
        _legacy_drift = es.get("drift") or {}
        intra_shift = int(_legacy_drift.get("shift") or 0)
        intra_mod = int(_legacy_drift.get("moderate") or 0)
    eda_rows = [
        ("Runtime rows", es.get("runtime_rows")),
        ("Metrics used / total", f"{es.get('metric_cols_used', 'n/a')} / {es.get('metric_cols_total', 'n/a')}"),
        ("Max dCor", es.get("dcor_max")),
        ("Max |partial corr|", es.get("partial_max_abs")),
        ("DAG edges", es.get("dag_edges")),
        ("Intra-PID temporal drift SHIFT / MODERATE", f"{intra_shift} / {intra_mod}"),
        ("Cross-PID drift SHIFT / MODERATE", f"{cross_shift} / {cross_mod}"),
        ("Anomalies", _nested(es.get("anomalies"), "count")),
        ("Spectral tau (ticks)", _nested(es.get("spectral"), "tau_ticks")),
    ]
    eda_table = "".join(f"<tr><td>{html.escape(str(k))}</td><td>{html.escape(str(v if v is not None else 'n/a'))}</td></tr>" for k, v in eda_rows)
    raw_dir = str(eda.get("plots_dir") or "v364_figs").strip().strip("/")
    if export_dir is not None:
        exp_prefix = f"{export_dir.name}/"
        if raw_dir == export_dir.name:
            raw_dir = ""
        elif raw_dir.startswith(exp_prefix):
            raw_dir = raw_dir[len(exp_prefix) :]

    def _resolve_rel_src(raw_p: str, default_sub: str) -> str:
        rel_p = str(raw_p).lstrip("./")
        base_n = Path(rel_p).name
        cand = f"{default_sub}/{base_n}" if default_sub else base_n
        if "/" in rel_p and (export_dir is None or (export_dir / rel_p).is_file()):
            cand = rel_p
        if export_dir is not None:
            if not (export_dir / cand).is_file():
                for alt in (rel_p, base_n, f"v364_figs/{base_n}", f"plots/{base_n}"):
                    if (export_dir / alt).is_file():
                        cand = alt
                        break
        return cand

    eda_plots = [str(p) for p in (eda.get("plots") or [])]
    eda_srcs: list[str] = []
    eda_cards: list[str] = []
    for p in eda_plots:
        rel_src = _resolve_rel_src(p, raw_dir)
        if rel_src not in eda_srcs:
            eda_srcs.append(rel_src)
            title = html.escape(Path(rel_src).name)
            esc_src = html.escape(rel_src)
            eda_cards.append(f'<div class="card"><h3>{title}</h3><img src="{esc_src}" alt="{title}"></div>')
    eda_figs = "".join(eda_cards)
    seen_eda = set(eda_srcs)

    fig_cards = []
    seen_names: set[str] = {Path(s).name for s in seen_eda}
    for fname in figures:
        rel_src = _resolve_rel_src(str(fname), "")
        if rel_src in seen_eda:
            continue
        seen_eda.add(rel_src)
        base = Path(rel_src).name
        seen_names.add(base)
        src = html.escape(rel_src)
        fig_cards.append(f"<div class='card'><h3>{html.escape(base)}</h3><img src='{src}' alt='{src}'></div>")

    # Completeness sweep: every PNG actually written under the export dir must be embedded,
    # even when the EDA payload did not list it (e.g. `eda/01_*.png` produced by the full run).
    if export_dir is not None:
        for png in sorted(export_dir.rglob("*.png")):
            rel_src = png.relative_to(export_dir).as_posix()
            if rel_src in seen_eda or png.name in seen_names:
                continue
            seen_eda.add(rel_src)
            seen_names.add(png.name)
            src = html.escape(rel_src)
            fig_cards.append(f"<div class='card'><h3>{html.escape(png.name)}</h3><img src='{src}' alt='{src}'></div>")

    eda_status = str(eda.get("status", "not_run"))
    eda_link = (
        f"<p>Five-layer engine <b>{html.escape(eda_status)}</b> on "
        f"{html.escape(str(eda.get('rows_loaded', es.get('runtime_rows', 'n/a'))))} bundle rows; "
        f"{len(eda_plots)} figure(s) inline below.</p>"
    )

    ctl = contract.get("control_loops") or {}
    ctl_rows = []
    for v in ctl.get("verdicts") or []:
        color = badge_colors.get(str(v.get("status", "")).upper(), "#8b949e")
        detail = v.get("detail") or v.get("evidence") or ""
        ctl_rows.append(f"<tr><td>{html.escape(str(v.get('loop_id', '')))}</td><td>{html.escape(str(v.get('name', '')))}</td><td><span class='badge' style='border-color:{color};color:{color}'>{html.escape(str(v.get('status', '')))}</span></td><td>{html.escape(str(detail))}</td></tr>")
    ctl_counts = ctl.get("counts") or {}
    ctl_table = "".join(ctl_rows) or "<tr><td colspan='4'>Control-loop audit not run.</td></tr>"
    eda_section = f"<h2>Deep EDA (L1-L5)</h2><p>Status: <b>{html.escape(str(eda.get('status', 'not_run')))}</b> · rows={html.escape(str(es.get('runtime_rows', 'n/a')))} · SHA256={html.escape(str(eda.get('snapshot_sha256') or 'n/a'))}</p>{eda_link}<table><tr><th>Measure</th><th>Value</th></tr>{eda_table}</table><div class='grid'>{eda_figs}</div>"
    ctl_section = f"<h2>Closed-Loop Control (L1-L6)</h2><p>PASS={ctl_counts.get('PASS', 0)} · WARN={ctl_counts.get('WARN', 0)} · BROKEN={ctl_counts.get('BROKEN', 0)} · INSUFFICIENT={ctl_counts.get('INSUFFICIENT_DATA', 0)}</p><table><tr><th>Loop</th><th>Law</th><th>Status</th><th>Evidence</th></tr>{ctl_table}</table>"

    topo_note = (
        f"<p>Interactive Memory Topology: <a href='{html.escape(Path(str(topo['out_html'])).name)}'>{html.escape(Path(str(topo['out_html'])).name)}</a> "
        f"(nodes={topo.get('n_nodes', 0)}, clusters={topo.get('n_clusters', 0)}, silhouette={_fmt(topo.get('silhouette'), 4)})</p>"
        if topo.get("out_html")
        else ""
    )

    overall = str(scorecard.get("overall_verdict", "WARN"))
    axes_n = len(scorecard.get("axes") or [])
    ov_col = badge_colors.get(overall, "#8b949e")

    w_start = str(win.get("window_start_utc") or "n/a")
    w_end = str(win.get("window_end_utc") or "n/a")
    dur_h = win.get("duration_hours")
    dur_str = f"{float(dur_h):.2f} h" if isinstance(dur_h, (int, float)) else "n/a"
    sw_cnt = (rd.get("swallow_ledger") or {}).get("total_swallowed")
    sw_str = str(sw_cnt) if sw_cnt is not None else "n/a"
    rpc_errs = ((rd.get("rpc_summary") or {}).get("rpc_errors") or {}).get("total_errors")
    rpc_err_str = str(rpc_errs) if rpc_errs is not None else "n/a"
    rpc_rej = ((rd.get("rpc_summary") or {}).get("functional_rejects") or {}).get("total_rejects")
    rpc_rej_str = str(rpc_rej) if rpc_rej is not None else "n/a"
    stief_err = (((rd.get("model_states") or {}).get("stiefel_projector") or {}).get("raw_p_512_64_stats") or {}).get("ortho_err")
    stief_str = f"{float(stief_err):.2e}" if isinstance(stief_err, (int, float)) else "n/a"
    rates = win.get("events_per_min_by_ring") or {}
    rate_str = ", ".join(f"{k}:{v}" for k, v in list(rates.items())[:4]) or "n/a"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>ATLAS SOTA Data Science Dashboard (V368 Evidence-First)</title>
<style>
  body {{ margin:0; padding:24px; background:#0d1117; color:#e6edf3; font-family:Inter,system-ui,sans-serif; }}
  h1, h2, h3 {{ color:#e6edf3; }}
  .meta {{ color:#8b949e; margin-bottom:14px; font-size:13px; }}
  .badge {{ display:inline-block; padding:2px 8px; border:1px solid; border-radius:999px; font-weight:600; font-size:12px; }}
  table {{ width:100%; border-collapse:collapse; margin:14px 0 24px 0; font-size:13px; background:#161b22; }}
  th, td {{ border:1px solid #30363d; padding:8px 10px; text-align:left; }}
  th {{ background:#21262d; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(520px, 1fr)); gap:16px; }}
  .card {{ background:#161b22; border:1px solid #30363d; border-radius:8px; padding:12px; }}
  .card img {{ width:100%; height:auto; border-radius:4px; display:block; }}
  a {{ color:#58a6ff; }}
</style>
</head>
<body>
  <h1>ATLAS SOTA Data Science Dashboard <span class="badge" style="border-color:{ov_col};color:{ov_col}">{html.escape(overall)}</span></h1>
  <div class="meta">Window: <b>{html.escape(w_start)} &rarr; {html.escape(w_end)}</b> | duration_h=<b>{html.escape(dur_str)}</b> | rates(/min): <code>{html.escape(rate_str)}</code> | swallow_ledger=<b>{html.escape(sw_str)}</b> | rpc_errors=<b>{html.escape(rpc_err_str)}</b> | functional_rejects=<b>{html.escape(rpc_rej_str)}</b> | stiefel_ortho=<b>{html.escape(stief_str)}</b></div>
  <div class="meta">Total Rows: <b>{meta.get("total_rows", 0)}</b> | Tables: <code>{html.escape(json.dumps(meta.get("tables", {})))}</code> | Generated: {html.escape(str(meta.get("generated_at", "n/a")))}</div>
  {topo_note}
  <h2>Executive Scorecard ({axes_n} Axes)</h2>
  <table>
    <tr><th>Axis</th><th>Verdict</th><th>Evidence</th><th>Action</th></tr>
    {"".join(axis_rows)}
  </table>
  {evidence_section}
  <h2>Latency SLA Checks</h2>
  <table>
    <tr><th>Span</th><th>Category</th><th>Status</th><th>N</th><th>p50 (ms)</th><th>p95 (ms)</th><th>Threshold (ms)</th></tr>
    {"".join(sla_rows) if sla_rows else "<tr><td colspan='7'>No SLA rows</td></tr>"}
  </table>
  {eda_section}
  {ctl_section}
  <h2>Diagnostics Figures</h2>
  <div class="grid">
    {"".join(fig_cards) if fig_cards else "<p>Plots disabled (--no-plots).</p>"}
  </div>
</body>
</html>"""


def write_artifacts(
    contract: dict[str, Any],
    bundle: Any,
    export_dir: Path,
    figures: list[str],
) -> dict[str, Path]:
    """Emits executive_scorecard.md, census_appendix.md, ds_contract.json, and ds_dashboard.html."""
    export_dir.mkdir(parents=True, exist_ok=True)

    clean_contract = _json_clean(dict(contract))
    meta = dict(clean_contract.get("meta") or {})
    if not meta.get("tables"):
        meta["tables"] = _bundle_table_counts(bundle)
    if "total_rows" not in meta or not meta["total_rows"]:
        meta["total_rows"] = sum(int(v) for v in (meta.get("tables") or {}).values())
    clean_contract["meta"] = meta

    scorecard = clean_contract.get("scorecard") or build_executive_scorecard_dict(clean_contract)
    clean_contract["scorecard"] = _json_clean(scorecard)
    def _rel_fig(raw: str) -> str:
        p = Path(str(raw))
        if p.is_absolute():
            try:
                return p.resolve().relative_to(export_dir.resolve()).as_posix()
            except ValueError:
                return p.name
        return p.as_posix().lstrip("./")

    clean_contract["figures"] = list(dict.fromkeys(_rel_fig(f) for f in figures if str(f)))

    p_score = export_dir / "executive_scorecard.md"
    p_census = export_dir / "census_appendix.md"
    p_contract = export_dir / "ds_contract.json"
    p_dash = export_dir / "ds_dashboard.html"

    p_score.write_text(_render_executive_scorecard_md(clean_contract, clean_contract["scorecard"]), encoding="utf-8")
    p_census.write_text(_render_census_appendix_md(clean_contract, bundle), encoding="utf-8")
    p_contract.write_text(json.dumps(clean_contract, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    p_dash.write_text(
        _render_dashboard_html(clean_contract, clean_contract["scorecard"], clean_contract["figures"], export_dir=export_dir),
        encoding="utf-8",
    )

    return {
        "executive_scorecard": p_score,
        "census_appendix": p_census,
        "ds_contract": p_contract,
        "ds_dashboard": p_dash,
    }


__all__ = ["build_executive_scorecard_dict", "write_artifacts"]
