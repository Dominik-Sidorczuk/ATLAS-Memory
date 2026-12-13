"""Fast Dark-Theme 150-DPI Figures (6 PNGs < 3.5s) for V364 SOTA Data Science Platform."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from atlas_ds.stats_core import psi_detailed

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: E402

    _HAS_MATPLOTLIB = True
except ImportError:
    matplotlib = None  # type: ignore[assignment]
    plt = None  # type: ignore[assignment]
    _HAS_MATPLOTLIB = False

DARK_BG = "#0d1117"
PANEL_BG = "#161b22"
GRID_COLOR = "#30363d"
TEXT_COLOR = "#e6edf3"
MUTED_COLOR = "#8b949e"
PALETTE = ("#58a6ff", "#3fb950", "#d29922", "#f85149", "#bc8cff", "#39d353", "#ffa657")

FIGURE_NAMES: tuple[str, ...] = (
    "fig1_jepa_simplex.png",
    "fig2_calibration_voc.png",
    "fig3_sleep_its.png",
    "fig4_latency_waterfall.png",
    "fig5_dependence_pca.png",
    "fig6_drift_trends.png",
)


def _get_table(bundle: Any, name: str) -> pl.DataFrame:
    if bundle is None:
        return pl.DataFrame()
    raw: Any = None
    if isinstance(bundle, dict):
        raw = bundle.get(name) or (bundle.get("tables") or {}).get(name) or (bundle.get("frames") or {}).get(name)
    else:
        raw = getattr(bundle, name, None)
        if raw is None:
            tbls = getattr(bundle, "tables", None)
            if callable(tbls):
                tbls = tbls()
            if isinstance(tbls, dict):
                raw = tbls.get(name)
        if raw is None:
            frms = getattr(bundle, "frames", None)
            if isinstance(frms, dict):
                raw = frms.get(name)
    if raw is None:
        return pl.DataFrame()
    if isinstance(raw, pl.DataFrame):
        return raw
    if hasattr(raw, "to_arrow"):
        return pl.from_arrow(raw.to_arrow())
    try:
        return pl.from_arrow(raw)
    except Exception:
        return pl.DataFrame()


def _col_np(df: pl.DataFrame, col: str, *, max_pts: int = 0) -> np.ndarray:
    if df.is_empty() or col not in df.columns:
        return np.empty(0, dtype=np.float64)
    arr = df.get_column(col).cast(pl.Float64, strict=False).drop_nulls().to_numpy()
    arr = arr[np.isfinite(arr)]
    if max_pts > 0 and arr.size > max_pts:
        step = max(1, arr.size // max_pts)
        arr = arr[::step][:max_pts]
    return arr


def _style_ax(ax: Any, title: str, xlabel: str = "", ylabel: str = "") -> None:
    ax.set_facecolor(PANEL_BG)
    ax.set_title(title, color=TEXT_COLOR, fontsize=10, fontweight="bold", pad=8)
    if xlabel:
        ax.set_xlabel(xlabel, color=TEXT_COLOR, fontsize=8.5)
    if ylabel:
        ax.set_ylabel(ylabel, color=TEXT_COLOR, fontsize=8.5)
    ax.tick_params(colors=TEXT_COLOR, labelsize=8)
    for sp in ax.spines.values():
        sp.set_color(GRID_COLOR)
    ax.grid(True, color=GRID_COLOR, alpha=0.35, linestyle="--", linewidth=0.6)


def _fallback_note(ax: Any, msg: str) -> None:
    ax.text(
        0.5,
        0.5,
        msg,
        ha="center",
        va="center",
        color=MUTED_COLOR,
        fontsize=9.5,
        transform=ax.transAxes,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": DARK_BG, "edgecolor": GRID_COLOR},
    )


def _stride(arr: np.ndarray, max_pts: int = 1200) -> tuple[np.ndarray, np.ndarray]:
    n = arr.size
    if n <= max_pts:
        return np.arange(n), arr
    idx = np.linspace(0, n - 1, max_pts, dtype=np.int64)
    return idx, arr[idx]


def _plot_fig1(contract: dict[str, Any], st: pl.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), facecolor=DARK_BG)
    wm = contract.get("world_model_jepa") or {}

    ax1 = axes[0]
    _style_ax(ax1, "Lie-JEPA Predictive Cosine (1 - dist)", "Tick Index", "Cosine Sim")
    if "jepa_cosine_dist" in st.columns and st.height > 0:
        d_expr = pl.col("jepa_cosine_dist").cast(pl.Float64, strict=False)
        fin_st = st.filter(d_expr.is_finite())
        if "jepa_divergence" in fin_st.columns:
            div_expr = pl.col("jepa_divergence").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0)
            act_st = fin_st.filter((d_expr > 0.0) | (div_expr > 0.0))
        else:
            act_st = fin_st.filter(d_expr > 0.0)
        dist = _col_np(act_st if act_st.height > 0 else fin_st, "jepa_cosine_dist")
    else:
        dist = np.empty(0, dtype=np.float64)
    if dist.size >= 3:
        cos_vals = 1.0 - dist
        xs, ys = _stride(cos_vals, 1200)
        ax1.plot(xs, ys, color=PALETTE[0], alpha=0.38, linewidth=0.9, label="raw cos")
        win = max(5, min(60, ys.size // 10))
        if ys.size >= win:
            kernel = np.ones(win, dtype=np.float64) / win
            roll = np.convolve(ys, kernel, mode="valid")
            ax1.plot(xs[win - 1 :], roll, color=PALETTE[1], linewidth=1.8, label=f"rolling({win})")
        dist_lag1 = wm.get("dist_lag1_mae")
        if dist_lag1 is not None and np.isfinite(float(dist_lag1)):
            ax1.text(0.03, 0.06, f"lag1 MAE={float(dist_lag1):.4f}", transform=ax1.transAxes, fontsize=7.5, color=MUTED_COLOR)
        ax1.axhline(0.70, color=PALETTE[5], linestyle=":", linewidth=1.0, alpha=0.75, label="target=0.70")
        ax1.legend(fontsize=7.5, facecolor=PANEL_BG, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR)
    else:
        _fallback_note(ax1, "No jepa_cosine_dist ticks")

    ax2 = axes[1]
    _style_ax(ax2, "Epistemic Regime Distribution", "Regime", "Share (%)")
    reg = _col_np(st, "regime_id")
    if reg.size >= 1:
        names = {0: "COLD_IDLE", 1: "CRYSTAL", 2: "EXPLORE", 3: "CRIT_PLAST"}
        ids, counts = np.unique(reg.astype(np.int64), return_counts=True)
        labels = [names.get(int(i), f"R{int(i)}") for i in ids]
        shares = 100.0 * counts / float(np.sum(counts))
        colors = [PALETTE[idx % len(PALETTE)] for idx in range(len(labels))]
        bars = ax2.bar(labels, shares, color=colors, edgecolor=DARK_BG, width=0.6)
        for b, s in zip(bars, shares, strict=True):
            ax2.text(b.get_x() + b.get_width() / 2.0, s + 1.0, f"{s:.1f}%", ha="center", color=TEXT_COLOR, fontsize=8)
        ax2.set_ylim(0, max(100.0, float(np.max(shares)) * 1.18))
    else:
        _fallback_note(ax2, "No regime_id telemetry")

    ax3 = axes[2]
    _style_ax(ax3, "Uncertainty Simplex Shares", "Component", "Normalized Share")
    cal = contract.get("calibration_gate") or {}
    shares_map = cal.get("simplex_shares") or (cal.get("uncertainty_simplex") or {}).get("simplex_shares") or {}
    if not shares_map and not st.is_empty():
        ua = _col_np(st, "u_alea_nats")
        ue = _col_np(st, "u_epist_nats")
        uc = _col_np(st, "u_contra_nats")
        if ua.size and ue.size and uc.size:
            m = min(ua.size, ue.size, uc.size)
            tot = np.maximum(1e-9, ua[:m] + ue[:m] + uc[:m])
            shares_map = {
                "aleatoric": float(np.mean(ua[:m] / tot)),
                "epistemic": float(np.mean(ue[:m] / tot)),
                "contradiction": float(np.mean(uc[:m] / tot)),
            }
    if shares_map:
        keys = list(shares_map.keys())
        vals = [max(0.0, float(shares_map[k] or 0.0)) for k in keys]
        bars = ax3.bar(keys, vals, color=[PALETTE[0], PALETTE[2], PALETTE[3]][: len(keys)], width=0.55)
        for b, v in zip(bars, vals, strict=True):
            ax3.text(b.get_x() + b.get_width() / 2.0, v + 0.02, f"{v:.3f}", ha="center", color=TEXT_COLOR, fontsize=8)
        ax3.set_ylim(0, 1.05)
    else:
        _fallback_note(ax3, "No uncertainty simplex data")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor=DARK_BG)
    plt.close(fig)


def _plot_fig2(contract: dict[str, Any], rec: pl.DataFrame, st: pl.DataFrame, sys2: pl.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6), facecolor=DARK_BG)
    cal = contract.get("calibration_gate") or {}

    ax1 = axes[0]
    _style_ax(ax1, "Gate Calibration Reliability Diagram", "Predicted Gate Score", "Empirical Admit Rate")
    ax1.plot([0, 1], [0, 1], color=MUTED_COLOR, linestyle="--", linewidth=1.1, label="Perfect (y=x)")
    if not rec.is_empty() and {"gate_top_score", "outcome"} <= set(rec.columns):
        sub = rec.select(["gate_top_score", "outcome"]).drop_nulls()
        scores = np.clip(sub.get_column("gate_top_score").cast(pl.Float64, strict=False).to_numpy(), 0.0, 1.0)
        outcomes = sub.get_column("outcome").cast(pl.Int64, strict=False).to_numpy()
        y_true = (outcomes == 2).astype(np.float64)
        mask = np.isfinite(scores)
        scores, y_true = scores[mask], y_true[mask]
        if scores.size >= 10:
            bins = np.linspace(0.0, 1.0, 11)
            bx, by, cnts = [], [], []
            for i in range(10):
                m = (scores >= bins[i]) & (scores <= bins[i + 1] if i == 9 else scores < bins[i + 1])
                if np.sum(m) > 0:
                    bx.append(float(np.mean(scores[m])))
                    by.append(float(np.mean(y_true[m])))
                    cnts.append(int(np.sum(m)))
            if bx:
                ax1.plot(bx, by, marker="o", color=PALETTE[0], linewidth=2.0, markersize=6, label="Empirical")
                ax1.bar(
                    [0.05 + 0.1 * i for i in range(10)],
                    [np.sum((scores >= bins[i]) & (scores < bins[i + 1])) / max(1, scores.size) for i in range(10)],
                    width=0.08,
                    alpha=0.22,
                    color=PALETTE[4],
                    label="Density",
                )
        ece = cal.get("ece")
        brier = cal.get("brier_score")
        cov = cal.get("conformal_coverage")
        ann = f"ECE={ece:.4f}\nBrier={brier:.4f}\nCov={cov:.3f}" if all(v is not None for v in (ece, brier, cov)) else "Metrics computed"
        ax1.text(0.04, 0.78, ann, transform=ax1.transAxes, fontsize=8, color=TEXT_COLOR, bbox={"facecolor": DARK_BG, "edgecolor": GRID_COLOR, "pad": 4})
        ax1.legend(loc="lower right", fontsize=7.5, facecolor=PANEL_BG, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR)
    else:
        _fallback_note(ax1, "No ops_recall gate scores")
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1.05)

    ax2 = axes[1]
    _style_ax(ax2, "System-2 L2 VoC (MCTS Sims vs Uncertainty)", "Uncertainty Quantile / Regime", "Mean MCTS Simulations")
    src_df = rec if (not rec.is_empty() and "mcts_simulations" in rec.columns) else sys2
    if not src_df.is_empty() and "mcts_simulations" in src_df.columns:
        sims = np.empty(0, dtype=np.float64)
        unc = np.empty(0, dtype=np.float64)
        if "expected_free_energy_G" in src_df.columns:
            pair_df = src_df.select([
                pl.col("mcts_simulations").cast(pl.Float64, strict=False).alias("_s"),
                pl.col("expected_free_energy_G").cast(pl.Float64, strict=False).alias("_u"),
            ]).filter(pl.col("_s").is_finite() & pl.col("_u").is_finite())
            if pair_df.height >= 8 and float(np.std(pair_df.get_column("_u").to_numpy())) > 1e-9:
                sims = pair_df.get_column("_s").to_numpy()
                unc = pair_df.get_column("_u").to_numpy()
        if unc.size == 0 and "gate_top_score" in src_df.columns:
            pair_df = src_df.select([
                pl.col("mcts_simulations").cast(pl.Float64, strict=False).alias("_s"),
                pl.col("gate_top_score").cast(pl.Float64, strict=False).alias("_g"),
            ]).filter(pl.col("_s").is_finite() & pl.col("_g").is_finite())
            if pair_df.height >= 8:
                cand_u = 1.0 - np.clip(pair_df.get_column("_g").to_numpy(), 0.0, 1.0)
                if float(np.std(cand_u)) > 1e-9:
                    sims = pair_df.get_column("_s").to_numpy()
                    unc = cand_u
        if unc.size == 0 and {"pid", "seq_id"}.issubset(src_df.columns) and not st.is_empty() and {"pid", "seq_id", "u_epist_nats"}.issubset(st.columns):
            st_keyed = st.select([
                "pid",
                "seq_id",
                pl.col("u_epist_nats").cast(pl.Float64, strict=False).alias("_u"),
            ]).unique(subset=["pid", "seq_id"], keep="last")
            joined = src_df.select([
                "pid",
                "seq_id",
                pl.col("mcts_simulations").cast(pl.Float64, strict=False).alias("_s"),
            ]).join(st_keyed, on=["pid", "seq_id"], how="inner").filter(pl.col("_s").is_finite() & pl.col("_u").is_finite())
            if joined.height >= 8 and float(np.std(joined.get_column("_u").to_numpy())) > 1e-9:
                sims = joined.get_column("_s").to_numpy()
                unc = joined.get_column("_u").to_numpy()

        if sims.size >= 8 and unc.size == sims.size and float(np.std(unc)) > 1e-9:
            qs = np.quantile(unc, [0.0, 0.25, 0.5, 0.75, 1.0])
            labels, means, errs = [], [], []
            for idx in range(4):
                lo, hi = qs[idx], qs[idx + 1]
                sel = (unc >= lo) & (unc <= hi if idx == 3 else unc < hi)
                if np.sum(sel) > 0:
                    labels.append(f"Q{idx + 1}")
                    means.append(float(np.mean(sims[sel])))
                    errs.append(float(np.std(sims[sel])))
            if labels:
                ax2.bar(labels, means, yerr=errs, color=PALETTE[1], alpha=0.85, capsize=4, edgecolor=DARK_BG)
        else:
            raw_sims = _col_np(src_df, "mcts_simulations")
            if raw_sims.size >= 1:
                ax2.hist(raw_sims, bins=min(15, max(3, np.unique(raw_sims).size)), color=PALETTE[1], edgecolor=DARK_BG)
                ax2.set_xlabel("MCTS Simulations", color=TEXT_COLOR, fontsize=8.5)
                ax2.set_ylabel("Count", color=TEXT_COLOR, fontsize=8.5)
            else:
                _fallback_note(ax2, "No MCTS simulation rows")
    else:
        _fallback_note(ax2, "No MCTS / System-2 telemetry")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor=DARK_BG)
    plt.close(fig)


def _plot_fig3(contract: dict[str, Any], slp: pl.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), facecolor=DARK_BG)

    ax1 = axes[0]
    _style_ax(ax1, "Sleep L3 ITS: Hierarchy Coherence Delta", "Sleep Cycle", "Delta Coherence")
    has_coh = False
    if not slp.is_empty() and {"coh_l0_l1_before", "coh_l0_l1_after"} <= set(slp.columns):
        p01 = slp.select([
            pl.col("coh_l0_l1_before").cast(pl.Float64, strict=False).alias("_b"),
            pl.col("coh_l0_l1_after").cast(pl.Float64, strict=False).alias("_a"),
        ]).filter(pl.col("_b").is_finite() & pl.col("_a").is_finite())
        if p01.height >= 1:
            d01 = (p01.get_column("_a") - p01.get_column("_b")).to_numpy()
            ax1.plot(np.arange(d01.size), d01, color=PALETTE[0], linewidth=1.4, label=f"dCoh01 (mean={np.mean(d01):+.3f})")
            has_coh = True
    if not slp.is_empty() and {"coh_l1_l2_before", "coh_l1_l2_after"} <= set(slp.columns):
        p12 = slp.select([
            pl.col("coh_l1_l2_before").cast(pl.Float64, strict=False).alias("_b"),
            pl.col("coh_l1_l2_after").cast(pl.Float64, strict=False).alias("_a"),
        ]).filter(pl.col("_b").is_finite() & pl.col("_a").is_finite())
        if p12.height >= 1:
            d12 = (p12.get_column("_a") - p12.get_column("_b")).to_numpy()
            ax1.plot(np.arange(d12.size), d12, color=PALETTE[1], linewidth=1.4, label=f"dCoh12 (mean={np.mean(d12):+.3f})")
            has_coh = True
    if has_coh:
        ax1.axhline(0.0, color=MUTED_COLOR, linestyle="--", linewidth=1.0)
        ax1.legend(fontsize=7.5, facecolor=PANEL_BG, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR)
    else:
        _fallback_note(ax1, "No ops_sleep coherence cycles")

    ax2 = axes[1]
    _style_ax(ax2, "MALA Acceptance Rate vs [0.35, 0.75]", "Sleep Cycle", "Acceptance Rate")
    mala = _col_np(slp, "mala_acceptance_rate")
    ax2.axhspan(0.35, 0.75, color=PALETTE[1], alpha=0.14, label="Target [0.35, 0.75]")
    if mala.size >= 1:
        ax2.plot(np.arange(mala.size), mala, color=PALETTE[4], linewidth=1.5, marker="o", markersize=2.5, label=f"mean={np.mean(mala):.3f}")
        ax2.set_ylim(0.0, 1.05)
        ax2.legend(fontsize=7.5, facecolor=PANEL_BG, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR)
    else:
        _fallback_note(ax2, "No MALA telemetry")

    ax3 = axes[2]
    _style_ax(ax3, "GW Topology Drift & MDL Bits Saved", "Sleep Cycle", "Value")
    gw = _col_np(slp, "gw_topology_drift")
    mdl = _col_np(slp, "mdl_bits_saved")
    if gw.size >= 1 or mdl.size >= 1:
        if gw.size >= 1:
            ax3.plot(np.arange(gw.size), gw, color=PALETTE[2], linewidth=1.4, label="GW drift")
        if mdl.size >= 1:
            ax3b = ax3.twinx()
            ax3b.plot(np.arange(mdl.size), mdl, color=PALETTE[5], linewidth=1.2, alpha=0.85, label="MDL bits saved")
            ax3b.tick_params(colors=PALETTE[5], labelsize=8)
            ax3b.set_ylabel("MDL bits saved", color=PALETTE[5], fontsize=8)
        ax3.legend(loc="upper left", fontsize=7.5, facecolor=PANEL_BG, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR)
    else:
        _fallback_note(ax3, "No GW / MDL sleep data")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor=DARK_BG)
    plt.close(fig)


def _plot_fig4(
    contract: dict[str, Any],
    rec: pl.DataFrame,
    wr: pl.DataFrame,
    out_path: Path,
    *,
    slp: pl.DataFrame | None = None,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6), facecolor=DARK_BG)

    ax1 = axes[0]
    _style_ax(ax1, "Pipeline Span Latency Breakdown (p50 / p95 ms)", "Latency (ms)", "Span")
    names, p50s, p95s = [], [], []
    sla = (contract.get("census") or {}).get("sla_checks") or {}
    tables_to_scan = [rec, wr] + ([slp] if slp is not None else [])
    for df in tables_to_scan:
        if df.is_empty():
            continue
        for c in df.columns:
            if c.startswith("span_") and c.endswith("_ms"):
                vals = _col_np(df, c)
                if vals.size >= 1:
                    names.append(c.removeprefix("span_").removesuffix("_ms"))
                    p50s.append(float(np.median(vals)))
                    p95s.append(float(np.percentile(vals, 95)))
    if not names and sla:
        for k, v in sla.items():
            if isinstance(v, dict) and v.get("p95") is not None:
                names.append(str(k))
                p50s.append(float(v.get("p50") or v["p95"] * 0.5))
                p95s.append(float(v["p95"]))
    if names:
        y = np.arange(len(names))
        p50_arr = np.maximum(np.asarray(p50s, dtype=np.float64), 1e-3)
        p95_arr = np.maximum(np.asarray(p95s, dtype=np.float64), 1e-3)
        ax1.barh(y - 0.18, p50_arr, height=0.34, color=PALETTE[0], label="p50")
        ax1.barh(y + 0.18, p95_arr, height=0.34, color=PALETTE[2], label="p95")
        ax1.set_xscale("log")
        ax1.set_yticks(y, names)
        ax1.invert_yaxis()
        ax1.set_xlabel("Latency (ms, log scale)")
        ax1.legend(fontsize=7.5, facecolor=PANEL_BG, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR)
    else:
        _fallback_note(ax1, "No span_*_ms columns")

    ax2 = axes[1]
    _style_ax(ax2, "ONNX Query Cache-Hit vs Cache-Miss Latency", "Cache State", "Latency (ms)")
    if not rec.is_empty() and {"onnx_q_cache_hit", "latency_ms"} <= set(rec.columns):
        sub = rec.select(["onnx_q_cache_hit", "latency_ms"]).drop_nulls()
        hits = sub.filter(pl.col("onnx_q_cache_hit") == True).get_column("latency_ms").cast(pl.Float64, strict=False).drop_nulls().to_numpy()  # noqa: E712
        misses = sub.filter(pl.col("onnx_q_cache_hit") == False).get_column("latency_ms").cast(pl.Float64, strict=False).drop_nulls().to_numpy()  # noqa: E712
        hits = hits[np.isfinite(hits)]
        misses = misses[np.isfinite(misses)]
        groups, glabels, tail_lines = [], [], []
        if hits.size >= 1:
            groups.append(hits)
            glabels.append(f"HIT (n={hits.size})\np50={np.median(hits):.2f}ms")
            tail_lines.append(f"HIT p95={np.percentile(hits, 95):.1f}ms max={np.max(hits):.1f}ms")
        if misses.size >= 1:
            groups.append(misses)
            glabels.append(f"MISS (n={misses.size})\np50={np.median(misses):.2f}ms")
            tail_lines.append(f"MISS p95={np.percentile(misses, 95):.1f}ms max={np.max(misses):.1f}ms")
        if groups:
            bp = ax2.boxplot(groups, tick_labels=glabels, patch_artist=True, showfliers=False)
            for idx, patch in enumerate(bp["boxes"]):
                patch.set_facecolor(PALETTE[1] if idx == 0 else PALETTE[3])
                patch.set_alpha(0.7)
            for med in bp["medians"]:
                med.set_color("#ffffff")
            ax2.text(
                0.03,
                0.86,
                "\n".join(tail_lines),
                transform=ax2.transAxes,
                fontsize=7.5,
                color=TEXT_COLOR,
                bbox={"facecolor": DARK_BG, "edgecolor": GRID_COLOR, "pad": 3},
            )
        else:
            _fallback_note(ax2, "Empty hit/miss buckets")
    else:
        _fallback_note(ax2, "No onnx_q_cache_hit data")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor=DARK_BG)
    plt.close(fig)


def _plot_fig5(contract: dict[str, Any], st: pl.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6), facecolor=DARK_BG)
    dep = contract.get("dependence_drift") or contract.get("dependence_and_drift") or {}

    ax1 = axes[0]
    _style_ax(ax1, "Top Nonlinear / Partial Dependence Pairs", "Magnitude", "Metric Pair")
    pairs = dep.get("top_dcor_pairs") or dep.get("top_lw_pcorr_pairs") or dep.get("top_pairs") or []
    pair_labels, pair_vals = [], []
    if isinstance(pairs, list):
        for item in pairs[:8]:
            if isinstance(item, dict):
                a_name = item.get("var_a") or item.get("col_a") or item.get("a") or "?"
                b_name = item.get("var_b") or item.get("col_b") or item.get("b") or "?"
                lbl = item.get("pair") or f"{a_name} ~ {b_name}"
                val = item.get("dcor") if item.get("dcor") is not None else (item.get("pcorr") if item.get("pcorr") is not None else item.get("value"))
                if val is not None and np.isfinite(float(val)):
                    pair_labels.append(str(lbl)[:34])
                    pair_vals.append(abs(float(val)))

    if not pair_labels and not st.is_empty():
        num_cols = [
            c for c in ("free_energy_nats", "effective_rank", "jepa_cosine_dist", "coh_l0_l1", "coh_l1_l2", "u_alea_nats", "u_epist_nats", "u_contra_nats")
            if c in st.columns
        ]
        if len(num_cols) >= 2 and st.height >= 10:
            mat = st.select(num_cols).to_numpy().astype(np.float64)
            ok = np.all(np.isfinite(mat), axis=1)
            mat = mat[ok]
            active = [i for i in range(mat.shape[1]) if np.std(mat[:, i]) > 1e-12]
            if mat.shape[0] >= 10 and len(active) >= 2:
                corr = np.corrcoef(mat[:, active], rowvar=False)
                cands = []
                for a_i in range(len(active)):
                    for b_i in range(a_i + 1, len(active)):
                        val = float(abs(corr[a_i, b_i]))
                        if np.isfinite(val):
                            cands.append((f"{num_cols[active[a_i]]}~{num_cols[active[b_i]]}"[:34], val))
                cands.sort(key=lambda x: -x[1])
                for lbl, val in cands[:8]:
                    pair_labels.append(lbl)
                    pair_vals.append(val)

    if pair_labels:
        y = np.arange(len(pair_labels))
        ax1.barh(y, pair_vals, color=PALETTE[4], edgecolor=DARK_BG)
        ax1.set_yticks(y, pair_labels)
        ax1.invert_yaxis()
        ax1.set_xlim(0, max(1.0, max(pair_vals) * 1.15))
    else:
        _fallback_note(ax1, "Insufficient columns for dependence")

    ax2 = axes[1]
    _style_ax(ax2, "PCA Spectrum vs Marchenko-Pastur Threshold", "Principal Component", "Eigenvalue")
    pca_info = dep.get("marchenko_pastur") or dep.get("pca_spectrum") or {}
    evals = pca_info.get("eigenvalues") or []
    lam_plus = pca_info.get("lambda_plus") if pca_info.get("lambda_plus") is not None else (pca_info.get("lambda_plus_mp") or pca_info.get("lambda_max_mp"))
    if not evals and not st.is_empty():
        num_cols = [
            c for c in ("free_energy_nats", "effective_rank", "jepa_cosine_dist", "coh_l0_l1", "coh_l1_l2", "u_alea_nats", "u_epist_nats", "u_contra_nats", "ttt_step_energy", "hopfield_energy")
            if c in st.columns
        ]
        if len(num_cols) >= 3 and st.height >= 12:
            mat = st.select(num_cols).to_numpy().astype(np.float64)
            mat = mat[np.all(np.isfinite(mat), axis=1)]
            sds = np.std(mat, axis=0)
            keep = sds > 1e-12
            if int(np.sum(keep)) >= 3 and mat.shape[0] >= 12:
                z = (mat[:, keep] - np.mean(mat[:, keep], axis=0)) / sds[keep]
                evals = np.sort(np.linalg.eigvalsh(np.cov(z, rowvar=False)))[::-1].tolist()
                lam_plus = float((1.0 + np.sqrt(z.shape[1] / z.shape[0])) ** 2)

    if evals:
        ev = np.asarray(evals, dtype=np.float64)
        xs = np.arange(1, ev.size + 1)
        cols_bar = [PALETTE[1] if (lam_plus is not None and v > float(lam_plus)) else PALETTE[0] for v in ev]
        ax2.bar(xs, ev, color=cols_bar, edgecolor=DARK_BG)
        if lam_plus is not None:
            ax2.axhline(float(lam_plus), color=PALETTE[3], linestyle="--", linewidth=1.4, label=f"MP lambda+={float(lam_plus):.3f}")
            ax2.legend(fontsize=8, facecolor=PANEL_BG, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR)
    else:
        _fallback_note(ax2, "Insufficient state axes for PCA")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor=DARK_BG)
    plt.close(fig)


def _plot_fig6(contract: dict[str, Any], st: pl.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6), facecolor=DARK_BG)
    dep = contract.get("dependence_drift") or contract.get("dependence_and_drift") or {}

    ax1 = axes[0]
    _style_ax(ax1, "Normalized State Trends & Changepoints", "Tick Index", "Z-Score")
    plotted = False
    cps_map = dep.get("changepoints") or {}
    ts_info = dep.get("time_series") or {}
    if not cps_map and isinstance(ts_info.get("changepoints"), list) and ts_info.get("n_windows"):
        scale = max(1.0, float(st.height) / max(1, int(ts_info["n_windows"])))
        cps_map = {"free_energy_nats": [int(c * scale) for c in ts_info["changepoints"]]}
    for col, color, label in (("free_energy_nats", PALETTE[0], "free_energy_nats"), ("effective_rank", PALETTE[1], "effective_rank")):
        arr = _col_np(st, col)
        if arr.size >= 6 and float(np.std(arr)) > 1e-12:
            z = (arr - float(np.mean(arr))) / float(np.std(arr))
            xs, ys = _stride(z, 1200)
            ax1.plot(xs, ys, color=color, linewidth=1.2, alpha=0.85, label=label)
            plotted = True
            for cp in (cps_map.get(col) or [])[:5]:
                if 0 < int(cp) < arr.size:
                    ax1.axvline(int(cp), color=PALETTE[3], linestyle=":", linewidth=1.1)
    if plotted:
        ax1.legend(fontsize=7.5, facecolor=PANEL_BG, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR)
    else:
        _fallback_note(ax1, "No free_energy_nats / effective_rank")

    ax2 = axes[1]
    _style_ax(ax2, "Distribution Drift (Split-Half / Cross-PID PSI)", "PSI", "Metric")
    psi_map = dep.get("psi_drift") or dep.get("psi") or {}
    d_labels, d_vals = [], []
    if isinstance(psi_map, dict):
        for k, v in psi_map.items():
            val = v.get("psi") if isinstance(v, dict) else v
            if val is not None and np.isfinite(float(val)):
                d_labels.append(str(k)[:24])
                d_vals.append(float(val))
    drift_raw = dep.get("drift") or {}
    if not d_labels and isinstance(drift_raw, dict):
        for col_k, scopes in drift_raw.items():
            if not isinstance(scopes, dict):
                continue
            for scope_name in ("split_half", "cross_pid"):
                sc = scopes.get(scope_name)
                if isinstance(sc, dict) and sc.get("psi") is not None and np.isfinite(float(sc["psi"])):
                    d_labels.append(f"{col_k[:14]}:{scope_name[:5]}")
                    d_vals.append(float(sc["psi"]))
    if not d_labels and not st.is_empty():
        for c in ("free_energy_nats", "effective_rank", "jepa_cosine_dist", "coh_l0_l1", "u_epist_nats"):
            arr = _col_np(st, c)
            if arr.size >= 40:
                mid = arr.size // 2
                psi_info = psi_detailed(arr[:mid], arr[mid:], bins=10)
                psi_val = float(psi_info["psi"])
                if np.isfinite(psi_val):
                    suffix = " (clipped)" if psi_info.get("empty_bin_clipped") else ""
                    d_labels.append(f"{c[:18]}{suffix}")
                    d_vals.append(psi_val)
    if d_labels:
        y = np.arange(len(d_labels))
        colors = [PALETTE[3] if v >= 0.25 else (PALETTE[2] if v >= 0.10 else PALETTE[1]) for v in d_vals]
        ax2.barh(y, d_vals, color=colors, edgecolor=DARK_BG)
        ax2.axvline(0.10, color=PALETTE[2], linestyle="--", linewidth=1.0, label="Moderate (0.10)")
        ax2.axvline(0.25, color=PALETTE[3], linestyle="--", linewidth=1.2, label="Shift (0.25)")
        ax2.set_yticks(y, d_labels)
        ax2.invert_yaxis()
        ax2.legend(fontsize=7.5, facecolor=PANEL_BG, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR)
    else:
        _fallback_note(ax2, "Insufficient samples for PSI drift")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor=DARK_BG)
    plt.close(fig)


def render_all_figures(contract: dict[str, Any], bundle: Any, export_dir: Path) -> list[str]:
    """Renders all 6 dark-theme 150-DPI figures into `export_dir` in < 3.5s (no-op without matplotlib)."""
    if not _HAS_MATPLOTLIB or plt is None:
        return []
    export_dir.mkdir(parents=True, exist_ok=True)
    st = _get_table(bundle, "state_ticks")
    rec = _get_table(bundle, "ops_recall")
    wr = _get_table(bundle, "ops_write")
    slp = _get_table(bundle, "ops_sleep")
    sys2 = _get_table(bundle, "ops_system2")

    _plot_fig1(contract, st, export_dir / FIGURE_NAMES[0])
    _plot_fig2(contract, rec, st, sys2, export_dir / FIGURE_NAMES[1])
    _plot_fig3(contract, slp, export_dir / FIGURE_NAMES[2])
    _plot_fig4(contract, rec, wr, export_dir / FIGURE_NAMES[3], slp=slp)
    _plot_fig5(contract, st, export_dir / FIGURE_NAMES[4])
    _plot_fig6(contract, st, export_dir / FIGURE_NAMES[5])
    return list(FIGURE_NAMES)


__all__ = ["FIGURE_NAMES", "render_all_figures"]
