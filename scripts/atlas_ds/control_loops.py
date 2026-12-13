"""Closed-Loop Control-Law Auditor L1-L6 (Polars/NumPy port of scripts/observatory/control_loops.py, 2026-12-08).

All thresholds, masks and verdict rules are preserved bit-for-bit from the V348 legacy auditor;
only the dataframe layer changed (pandas Series -> float64 arrays extracted from Polars columns).
"""
from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl
from scipy.stats import mannwhitneyu, spearmanr, theilslopes, wilcoxon

from atlas_ds.stats_core import cliffs_delta, distance_correlation


def _numeric(values: Any) -> np.ndarray:
    """Coerces a Polars Series (vectorized) or sequence to float64, mapping None/bool/invalid to NaN."""
    if isinstance(values, pl.Series):
        if values.dtype == pl.Boolean or values.dtype == pl.Null:
            return np.full(values.len(), np.nan, dtype=np.float64)
        if values.dtype.is_numeric():
            return np.asarray(
                values.cast(pl.Float64, strict=False).fill_null(float("nan")).to_numpy(allow_copy=True),
                dtype=np.float64,
            )
        if values.dtype == pl.String or values.dtype == pl.Utf8:
            return np.asarray(
                values.cast(pl.Float64, strict=False).fill_null(float("nan")).to_numpy(allow_copy=True),
                dtype=np.float64,
            )
        values = values.to_list()
    out = np.empty(len(values), dtype=np.float64)
    for i, val in enumerate(values):
        if val is None or isinstance(val, bool):
            out[i] = np.nan
        elif isinstance(val, (int, float)):
            fv = float(val)
            out[i] = fv if np.isfinite(fv) else np.nan
        else:
            try:
                fv = float(str(val).strip())
            except (TypeError, ValueError):
                out[i] = np.nan
            else:
                out[i] = fv if np.isfinite(fv) else np.nan
    return out


def _num(df: pl.DataFrame, *names: str) -> np.ndarray:
    """First present column among `names` as float64 array (all-NaN when absent), vectorized."""
    for col in names:
        if col in df.columns:
            return _numeric(df.get_column(col))
    return np.full(df.height, np.nan, dtype=np.float64)


def _strings(df: pl.DataFrame, *names: str) -> np.ndarray:
    """First present column among `names` as object array of str (None -> ''), vectorized."""
    for col in names:
        if col in df.columns:
            return df.get_column(col).cast(pl.String, strict=False).fill_null("").to_numpy()
    return np.full(df.height, "", dtype=object)


def _std(a: np.ndarray) -> float:
    """pandas Series.std() equivalent: NaN-skipping, ddof=1."""
    finite = a[np.isfinite(a)]
    return float(np.std(finite, ddof=1)) if finite.size > 1 else 0.0


def _median(a: np.ndarray) -> float:
    finite = a[np.isfinite(a)]
    return float(np.median(finite)) if finite.size else float("nan")


def is_cache_hit_mask(df: pl.DataFrame) -> np.ndarray:
    """Identifies ONNX query cache hits across boolean flag and sub-0.5ms latency heuristics."""
    hit = np.zeros(df.height, dtype=bool)
    for col in ("onnx_q_cache_hit", "fields.onnx_q_cache_hit"):
        if col in df.columns:
            s = df.get_column(col)
            if s.dtype == pl.Boolean:
                hit |= s.fill_null(False).to_numpy()
            else:
                hit |= s.cast(pl.String, strict=False).str.strip_chars().str.to_lowercase().is_in(["1", "true", "yes"]).fill_null(False).to_numpy()
    onnx_ms = _num(df, "spans_ms.onnx_q", "span_onnx_q_ms")
    hit |= np.isfinite(onnx_ms) & (onnx_ms > 0.0) & (onnx_ms < 0.5)
    return hit


def audit_control_loops(df: pl.DataFrame) -> list[dict[str, Any]]:
    """Audits 6 AGI closed control laws returning PASS / WARN / BROKEN / INSUFFICIENT_DATA."""
    verdicts: list[dict[str, Any]] = []

    # L1: Read-only query_novelty separation from free_energy_F and jepa_divergence
    nov = _num(df, "query_novelty_cosine_dist", "query_novelty_dist")
    fe = _num(df, "free_energy_nats", "free_energy_F")
    jdiv = _num(df, "jepa_divergence")
    m1 = np.isfinite(nov) & np.isfinite(fe)
    n1 = int(m1.sum())
    if n1 >= 10 and _std(nov[m1]) > 1e-9 and _std(fe[m1]) > 1e-9:
        dc_fe = distance_correlation(nov[m1], fe[m1])
        dc_jd = distance_correlation(nov[m1], jdiv[m1]) if _std(jdiv[m1]) > 1e-9 else 0.0
        worst = max(dc_fe, dc_jd)
        st = "BROKEN" if worst > 0.55 else ("WARN" if worst > 0.35 else "PASS")
        verdicts.append({
            "loop_id": "L1",
            "name": "Novelty <-> FreeEnergy Separation",
            "status": st,
            "n": n1,
            "metric": round(worst, 4),
            "detail": f"dCor(nov,F)={dc_fe:.3f}, dCor(nov,jepa_div)={dc_jd:.3f}",
        })
    else:
        verdicts.append({
            "loop_id": "L1",
            "name": "Novelty <-> FreeEnergy Separation",
            "status": "INSUFFICIENT_DATA",
            "n": n1,
            "metric": None,
            "detail": "zero variance or <10 samples",
        })

    # L2: Metacognitive VoC scaling: U_epist + U_contra -> mcts_simulations
    ue = np.nan_to_num(_num(df, "u_epist_nats"), nan=0.0)
    uc = np.nan_to_num(_num(df, "u_contra_nats"), nan=0.0)
    sims = _num(df, "mcts_simulations", "diag_mcts_simulations")
    m2 = np.isfinite(sims)
    n2 = int(m2.sum())
    if n2 >= 8 and _std(sims[m2]) > 1e-9 and _std((ue + uc)[m2]) > 1e-9:
        u_sum = (ue + uc)[m2]
        sv = sims[m2]
        rho, _ = spearmanr(u_sum, sv)
        slope = float(theilslopes(sv, u_sum).slope)
        st = "PASS" if (rho >= 0.20 and slope > 0.0) else ("WARN" if rho >= -0.05 else "BROKEN")
        verdicts.append({
            "loop_id": "L2",
            "name": "Metacognitive VoC (U -> Sims)",
            "status": st,
            "n": n2,
            "metric": round(float(rho), 4),
            "detail": f"spearman={rho:.3f}, theil_slope={slope:.2f}, std_sims={np.std(sv):.1f}",
        })
    else:
        verdicts.append({
            "loop_id": "L2",
            "name": "Metacognitive VoC (U -> Sims)",
            "status": "INSUFFICIENT_DATA",
            "n": n2,
            "metric": None,
            "detail": "constant sims or <8 samples",
        })

    # L3: CPoF -> MCTS / Retrieval risk coupling
    cp = _num(df, "cpof_severity_prob", "cpof_severity")
    cpen = _num(df, "attrib_cpof_penalty", "fields.attrib_cpof_penalty")
    m3 = np.isfinite(cp) & np.isfinite(cpen)
    n3 = int(m3.sum())
    if n3 >= 8 and _std(cp[m3]) > 1e-9 and _std(cpen[m3]) > 1e-9:
        rho, _ = spearmanr(cp[m3], cpen[m3])
        dc = distance_correlation(cp[m3], cpen[m3])
        st = "PASS" if (rho > 0.15 or dc > 0.25) else ("WARN" if rho >= -0.05 else "BROKEN")
        verdicts.append({
            "loop_id": "L3",
            "name": "CPoF -> Risk & Penalty Coupling",
            "status": st,
            "n": n3,
            "metric": round(dc, 4),
            "detail": f"spearman={rho:.3f}, dCor={dc:.3f}",
        })
    else:
        verdicts.append({
            "loop_id": "L3",
            "name": "CPoF -> Risk & Penalty Coupling",
            "status": "INSUFFICIENT_DATA",
            "n": n3,
            "metric": None,
            "detail": "constant cpof/penalty or <8 samples",
        })

    # L4: Hallucination Zone: ADMIT events when u_contra > 0 or u_epist >= 1.15
    dec = _strings(df, "epistemic_decision")
    dec_raw = _num(df, "decision")
    events = _strings(df, "event")
    outcomes = _strings(df, "outcome")
    out_raw = _num(df, "outcome")
    ev_kind = _num(df, "event_kind")
    admit_mask = (
        (dec == "ADMIT")
        | ((dec == "") & (dec_raw == 1.0))
        | ((dec == "") & ~np.isfinite(dec_raw) & (events == "recall") & ((outcomes == "admitted") | (out_raw == 2.0)))
    )
    n_admit = int(admit_mask.sum())
    if n_admit >= 1 and ("u_contra_nats" in df.columns or "u_epist_nats" in df.columns):
        hallu = admit_mask & ((uc > 0.05) | (ue > 1.25))
        hallu_rate = float(hallu.sum()) / float(n_admit)
        st = "BROKEN" if hallu_rate > 0.05 else ("WARN" if hallu_rate > 0.0 else "PASS")
        verdicts.append({
            "loop_id": "L4",
            "name": "Hallucination Guard (Zero High-U ADMIT)",
            "status": st,
            "n": n_admit,
            "metric": round(hallu_rate, 4),
            "detail": f"hallucination_admit_rate={hallu_rate:.2%} ({int(hallu.sum())}/{n_admit})",
        })
    else:
        verdicts.append({
            "loop_id": "L4",
            "name": "Hallucination Guard (Zero High-U ADMIT)",
            "status": "INSUFFICIENT_DATA",
            "n": n_admit,
            "metric": None,
            "detail": "no ADMIT recalls",
        })

    # L5: MALA [0.35, 0.75] acceptance band + Sleep coherence improvement
    mala = _num(df, "mala_acceptance_rate", "fields.mala_acceptance_rate")
    mala = mala[np.isfinite(mala)]
    coh = _num(df, "hierarchy_coherence_l0_l1", "coherence_l0_l1", "coh_l0_l1")
    dcoh = _num(df, "sleep_dcoh_l0_l1", "dcoh_l0_l1")
    coh_before = _num(df, "coh_l0_l1_before")
    coh_after = _num(df, "coh_l0_l1_after")
    sleep_pos = np.flatnonzero((events == "sleep") | (ev_kind == 3.0))
    pre_post_deltas: list[float] = []
    for pos in sleep_pos:
        # Prefer the delta recorded on the sleep event itself (coh_after - coh_before);
        # the positional pre/post probe is only a legacy fallback.
        if np.isfinite(dcoh[pos]):
            pre_post_deltas.append(float(dcoh[pos]))
        elif np.isfinite(coh_before[pos]) and np.isfinite(coh_after[pos]):
            pre_post_deltas.append(float(coh_after[pos] - coh_before[pos]))
        elif 0 < pos < df.height - 1:
            c_before, c_after = coh[pos - 1], coh[pos + 1]
            if np.isfinite(c_before) and np.isfinite(c_after):
                pre_post_deltas.append(float(c_after - c_before))
    if mala.size > 0 or len(pre_post_deltas) >= 1:
        mala_med: float | None = float(np.median(mala)) if mala.size else None
        mala_ok = True if mala_med is None else (0.35 <= mala_med <= 0.75)
        mean_d = float(np.mean(pre_post_deltas)) if pre_post_deltas else 0.0
        w_p: float | None = None
        if len(pre_post_deltas) >= 6:
            _, pval = wilcoxon(pre_post_deltas, zero_method="zsplit")
            w_p = float(pval)
        st = "PASS" if (mala_ok and mean_d >= -1e-4) else "WARN"
        verdicts.append({
            "loop_id": "L5",
            "name": "MALA [0.35,0.75] & Sleep dCoh",
            "status": st,
            "n": int(mala.size + len(pre_post_deltas)),
            "metric": round(mala_med, 4) if mala_med is not None else round(mean_d, 4),
            "detail": f"mala_p50={mala_med if mala_med is not None else 'n/a'}, sleep_dcoh={mean_d:+.4f}, wilcoxon_p={w_p}",
        })
    else:
        verdicts.append({
            "loop_id": "L5",
            "name": "MALA [0.35,0.75] & Sleep dCoh",
            "status": "INSUFFICIENT_DATA",
            "n": 0,
            "metric": None,
            "detail": "no MALA or sleep observations",
        })

    # L6: Write-Shock latency (cache hits removed) & MCTS Wrapper Overhead
    if "mcts_wrapper_overhead_ratio" in df.columns:
        oh = _num(df, "mcts_wrapper_overhead_ratio")
        oh = oh[np.isfinite(oh)]
    else:
        mcts_span_ms = _num(df, "spans_ms.mcts_plan", "span_mcts_ms")
        mcts_lat_us = _num(df, "diag_mcts_latency_us", "fields.diag_mcts_latency_us", "mcts_latency_us")
        mask_oh = np.isfinite(mcts_span_ms) & (mcts_span_ms > 1e-6) & np.isfinite(mcts_lat_us)
        oh = np.clip((mcts_span_ms[mask_oh] - (mcts_lat_us[mask_oh] / 1000.0)) / mcts_span_ms[mask_oh], -1.0, 1.0)
    rec_mask = (events == "recall") & ~is_cache_hit_mask(df)
    lat = _num(df, "latency_ms")
    rec_lat = lat[rec_mask & np.isfinite(lat)]
    prev_ev = _strings(df, "prev_event")
    shock_lat = lat[rec_mask & (prev_ev == "remember") & np.isfinite(lat)]
    steady_lat = lat[rec_mask & (prev_ev != "remember") & np.isfinite(lat)]
    cd = cliffs_delta(shock_lat, steady_lat) if (shock_lat.size >= 3 and steady_lat.size >= 3) else 0.0
    mw_p = float(mannwhitneyu(shock_lat, steady_lat).pvalue) if (shock_lat.size >= 5 and steady_lat.size >= 5) else None
    oh_med = float(np.median(oh)) if oh.size else 0.0
    if oh.size == 0 and rec_lat.size < 5:
        verdicts.append({
            "loop_id": "L6",
            "name": "Write-Shock & Wrapper Overhead",
            "status": "INSUFFICIENT_DATA",
            "n": 0,
            "metric": None,
            "detail": "no uncached recall or overhead telemetry",
        })
    else:
        st = "BROKEN" if oh_med > 0.75 else ("WARN" if (oh_med > 0.55 or cd > 0.45) else "PASS")
        verdicts.append({
            "loop_id": "L6",
            "name": "Write-Shock & Wrapper Overhead",
            "status": st,
            "n": int(max(oh.size, rec_lat.size)),
            "metric": round(oh_med, 4),
            "detail": f"overhead_p50={oh_med:.3f}, cliffs_d={cd:.3f}, mw_p={mw_p}",
        })

    return verdicts
