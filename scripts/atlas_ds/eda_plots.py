"""300-DPI Scientific EDA Visualization Suite for ATLAS <-> Mnemosyne Cross-Telemetry.

Safely falls back to a no-op when `matplotlib` is absent (e.g. inside `default`
runtime environment) and renders 4 crisp 300-DPI figures when run in `eda`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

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
PALETTE = ("#58a6ff", "#3fb950", "#d29922", "#f85149", "#bc8cff", "#39d353")

EDA_FIGURE_NAMES: tuple[str, ...] = (
    "01_latency_ecdf_and_spans.png",
    "02_mnemosyne_vs_atlas_attribution.png",
    "03_cognitive_homeostasis_timeseries.png",
    "04_calibration_and_sleep_yield.png",
)


def _style_ax(ax: Any, title: str, xlabel: str = "", ylabel: str = "") -> None:
    ax.set_facecolor(PANEL_BG)
    ax.set_title(title, color=TEXT_COLOR, fontsize=11, fontweight="bold", pad=10)
    if xlabel:
        ax.set_xlabel(xlabel, color=TEXT_COLOR, fontsize=9.5)
    if ylabel:
        ax.set_ylabel(ylabel, color=TEXT_COLOR, fontsize=9.5)
    ax.tick_params(colors=TEXT_COLOR, labelsize=8.5)
    for sp in ax.spines.values():
        sp.set_color(GRID_COLOR)
    ax.grid(True, color=GRID_COLOR, alpha=0.4, linestyle="--", linewidth=0.7)


def _note(ax: Any, msg: str) -> None:
    ax.text(
        0.5,
        0.5,
        msg,
        ha="center",
        va="center",
        color=MUTED_COLOR,
        fontsize=9.5,
        transform=ax.transAxes,
        bbox={"boxstyle": "round,pad=0.45", "facecolor": DARK_BG, "edgecolor": GRID_COLOR},
    )


def _col_np(df: pl.DataFrame, col: str) -> np.ndarray:
    if df.height == 0 or col not in df.columns:
        return np.empty(0, dtype=np.float64)
    arr = df.get_column(col).cast(pl.Float64, strict=False).to_numpy()
    return arr[np.isfinite(arr)]


def _plot_fig1_latency_ecdf_and_spans(report: dict[str, Any], bundle: Any, out_path: Path) -> None:
    rec = getattr(bundle, "ops_recall", pl.DataFrame()) if not isinstance(bundle, dict) else bundle.get("ops_recall", pl.DataFrame())
    wr = getattr(bundle, "ops_write", pl.DataFrame()) if not isinstance(bundle, dict) else bundle.get("ops_write", pl.DataFrame())
    raw = report.get("raw_samples") or {}
    rec_lat = np.asarray(raw.get("recall_latency_ms") or [], dtype=np.float64)
    rem_lat = np.asarray(raw.get("remember_latency_ms") or [], dtype=np.float64)
    if rec_lat.size == 0:
        rec_lat = _col_np(rec, "latency_ms")
    if rem_lat.size == 0:
        rem_lat = _col_np(wr, "latency_ms")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 5.0), facecolor=DARK_BG)
    _style_ax(ax1, "Latency ECDF: Recall vs Remember", "Latency (ms)", "Cumulative Probability")
    has_ecdf = False
    for label, arr, color in (("recall", rec_lat, PALETTE[0]), ("remember", rem_lat, PALETTE[1])):
        clean = np.sort(arr[np.isfinite(arr)])
        if clean.size > 0:
            y = np.arange(1, clean.size + 1, dtype=np.float64) / float(clean.size)
            ax1.step(clean, y, where="post", label=f"{label} (n={clean.size})", color=color, linewidth=1.8)
            has_ecdf = True
    if has_ecdf:
        ax1.legend(facecolor=PANEL_BG, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR, fontsize=8.5)
    else:
        _note(ax1, "No latency observations in current window")

    spans = ((report.get("hot_path_spans") or {}).get("spans") or {})
    bn = (report.get("hot_path_spans") or {}).get("bottleneck_span")
    title2 = f"Hot-Path Span Mean Contribution (bottleneck: {bn or 'n/a'})"
    _style_ax(ax2, title2, "Mean Duration (ms)", "Pipeline Span")
    labels = list(spans.keys())
    means = [float(spans[k].get("mean_ms", 0.0)) for k in labels]
    shares = [float(spans[k].get("share_pct", 0.0)) for k in labels]
    if labels and any(m > 0 for m in means):
        y_pos = np.arange(len(labels))
        colors = [PALETTE[3] if k == bn else PALETTE[0] for k in labels]
        bars = ax2.barh(y_pos, means, color=colors, edgecolor=DARK_BG)
        ax2.set_yticks(y_pos, labels)
        ax2.invert_yaxis()
        for bar, sh in zip(bars, shares, strict=True):
            ax2.text(bar.get_width(), bar.get_y() + bar.get_height() / 2.0, f" {sh:.1f}%", va="center", color=TEXT_COLOR, fontsize=8)
    else:
        _note(ax2, "No hot-path span timings observed")

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, facecolor=DARK_BG)
    plt.close(fig)


def _plot_fig2_attribution(report: dict[str, Any], out_path: Path) -> None:
    attr = report.get("cross_attribution") or {}
    totals = attr.get("channel_candidate_totals") or {}
    mnem = attr.get("mnemosyne_assisted") or {}
    atlas = attr.get("atlas_native") or {}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 5.0), facecolor=DARK_BG)
    _style_ax(ax1, "Retrieval Channel Candidate Share", "Channel", "Candidates (count)")
    ch_names = ["kv", "vec", "graph", "hot", "mnemosyne"]
    ch_vals = [int(totals.get(c, 0)) for c in ch_names]
    if sum(ch_vals) > 0:
        x = np.arange(len(ch_names))
        ax1.bar(x, ch_vals, color=[PALETTE[0], PALETTE[1], PALETTE[4], PALETTE[2], PALETTE[5]], edgecolor=DARK_BG)
        ax1.set_xticks(x, ch_names)
    else:
        _note(ax1, "No channel candidate counts recorded")

    _style_ax(ax2, "Mnemosyne-Assisted vs ATLAS-Native Recall", "Cohort", "Latency (ms)")
    m_cnt = int(mnem.get("count") or 0)
    a_cnt = int(atlas.get("count") or 0)
    if m_cnt > 0 or a_cnt > 0:
        x_lat = np.array([1.0, 2.0])
        w = 0.32
        m_lat = [float(mnem.get("mean_latency_ms") or 0.0), float(mnem.get("mean_span_gather_ms") or 0.0)]
        a_lat = [float(atlas.get("mean_latency_ms") or 0.0), float(atlas.get("mean_span_gather_ms") or 0.0)]
        b1 = ax2.bar(x_lat - w / 2, m_lat, width=w, color=PALETTE[5], label=f"Mnemosyne-assisted (n={m_cnt})")
        b2 = ax2.bar(x_lat + w / 2, a_lat, width=w, color=PALETTE[0], label=f"ATLAS-native (n={a_cnt})")

        ax2_r = ax2.twinx()
        ax2_r.set_facecolor("none")
        ax2_r.tick_params(colors=TEXT_COLOR, labelsize=8.5)
        ax2_r.set_ylabel("Mean Top Score [0..1]", color=TEXT_COLOR, fontsize=9)
        ax2_r.set_ylim(0.0, 1.08)
        for sp in ("top", "left", "bottom"):
            ax2_r.spines[sp].set_visible(False)
        ax2_r.spines["right"].set_color(GRID_COLOR)
        m_sc = float(mnem.get("mean_top_score") or 0.0)
        a_sc = float(atlas.get("mean_top_score") or 0.0)
        ax2_r.bar(-w / 2, m_sc, width=w, color=PALETTE[5], alpha=0.85, hatch="//", edgecolor=DARK_BG)
        ax2_r.bar(w / 2, a_sc, width=w, color=PALETTE[0], alpha=0.85, hatch="//", edgecolor=DARK_BG)
        ax2.set_xticks([0.0, 1.0, 2.0], ["top_score\n(right axis)", "latency_ms\n(left axis)", "gather_ms\n(left axis)"])
        ax2.legend([b1, b2], [f"Mnemosyne-assisted (n={m_cnt})", f"ATLAS-native (n={a_cnt})"], facecolor=PANEL_BG, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR, fontsize=8.0, loc="upper right")
    else:
        _note(ax2, "No recall attribution cohorts recorded")

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, facecolor=DARK_BG)
    plt.close(fig)


def _plot_fig3_homeostasis_timeseries(report: dict[str, Any], bundle: Any, out_path: Path) -> None:
    st = getattr(bundle, "state_ticks", pl.DataFrame()) if not isinstance(bundle, dict) else bundle.get("state_ticks", pl.DataFrame())
    rec = getattr(bundle, "ops_recall", pl.DataFrame()) if not isinstance(bundle, dict) else bundle.get("ops_recall", pl.DataFrame())

    f_arr = _col_np(st, "free_energy_nats")
    if f_arr.size == 0:
        f_arr = _col_np(st, "free_energy_F")
    j_arr = _col_np(st, "jepa_divergence")
    if j_arr.size == 0:
        j_arr = _col_np(st, "jepa_cosine_dist")
    thr_arr = _col_np(rec, "gate_threshold")
    adv_rate = ((report.get("homeostasis") or {}).get("adverse_rate"))
    adv_series = _col_np(rec, "adverse")
    if adv_series.size == 0 and rec.height > 0 and "outcome" in rec.columns:
        out_np = _col_np(rec, "outcome")
        if out_np.size > 0:
            adv_series = (out_np == 3).astype(np.float64)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 5.0), facecolor=DARK_BG)
    _style_ax(ax1, "Cognitive Free Energy & JEPA Divergence", "State Tick Index", "Nats / Distance")
    plotted1 = False
    if f_arr.size > 0:
        ax1.plot(np.arange(f_arr.size), f_arr, color=PALETTE[0], linewidth=1.6, label="free_energy_F")
        plotted1 = True
    if j_arr.size > 0:
        ax1.plot(np.arange(j_arr.size), j_arr, color=PALETTE[4], linewidth=1.5, label="jepa_divergence")
        plotted1 = True
    if plotted1:
        ax1.legend(facecolor=PANEL_BG, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR, fontsize=8.5)
    else:
        _note(ax1, "No state_ticks homeostasis observations")

    title2 = f"Gate Threshold & Adverse Events (adverse_rate={adv_rate if adv_rate is not None else 'n/a'})"
    _style_ax(ax2, title2, "Recall Seq Index", "Threshold / Adverse Flag")
    plotted2 = False
    if thr_arr.size > 0:
        ax2.plot(np.arange(thr_arr.size), thr_arr, color=PALETTE[1], linewidth=1.6, label="gate_thr")
        plotted2 = True
    if adv_series.size > 0:
        win = min(10, adv_series.size)
        rolling = np.convolve(adv_series, np.ones(win) / float(win), mode="same") if win >= 2 else adv_series
        ax2.plot(np.arange(rolling.size), rolling, color=PALETTE[3], linewidth=1.4, linestyle="--", label="adverse_rolling")
        plotted2 = True
    if plotted2:
        ax2.legend(facecolor=PANEL_BG, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR, fontsize=8.5)
    else:
        _note(ax2, "No gate_threshold / adverse series recorded")

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, facecolor=DARK_BG)
    plt.close(fig)


def _plot_fig4_calibration_and_sleep(report: dict[str, Any], out_path: Path) -> None:
    cal = report.get("calibration") or {}
    bins = cal.get("reliability_bins") or []
    sleep_y = report.get("sleep_yield") or {}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 5.0), facecolor=DARK_BG)
    brier = cal.get("brier_score")
    ece = cal.get("ece")
    _style_ax(ax1, f"Calibration Reliability (Brier={brier}, ECE={ece})", "Mean Predicted Confidence", "Empirical Accuracy")
    ax1.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", color=MUTED_COLOR, linewidth=1.2, label="Perfect Calibration")
    if bins:
        xs = [float(b["mean_pred"]) for b in bins]
        ys = [float(b["empirical_acc"]) for b in bins]
        ax1.plot(xs, ys, marker="o", color=PALETTE[0], linewidth=2.0, label="ATLAS Gate")
        ax1.set_xlim(0.0, 1.0)
        ax1.set_ylim(0.0, 1.05)
        ax1.legend(facecolor=PANEL_BG, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR, fontsize=8.5)
    else:
        _note(ax1, "No gate calibration samples recorded")

    _style_ax(ax2, f"Sleep Consolidation Yield (cycles={sleep_y.get('cycles', 0)})", "Yield Metric", "Count")
    keys = ["records_analyzed", "records_consolidated", "sops_newly_baked", "notears_edges_discovered"]
    vals = [int(sleep_y.get(k) or 0) for k in keys]
    if any(v > 0 for v in vals) or int(sleep_y.get("cycles") or 0) > 0:
        x = np.arange(len(keys))
        ax2.bar(x, vals, color=[PALETTE[0], PALETTE[1], PALETTE[2], PALETTE[4]], edgecolor=DARK_BG)
        ax2.set_xticks(x, ["analyzed", "consolidated", "sops_baked", "notears_edges"])
    else:
        _note(ax2, "No sleep consolidation cycles recorded")

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, facecolor=DARK_BG)
    plt.close(fig)


def render_eda_plots(report: dict[str, Any], bundle: Any, out_dir: Path) -> dict[str, Any]:
    """Render all 4 cross-telemetry 300-DPI PNG plots into `out_dir` (safe no-op if matplotlib missing)."""
    if not _HAS_MATPLOTLIB or plt is None:
        return {"available": False, "reason": "matplotlib_unavailable", "files": []}

    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    p1 = target / EDA_FIGURE_NAMES[0]
    p2 = target / EDA_FIGURE_NAMES[1]
    p3 = target / EDA_FIGURE_NAMES[2]
    p4 = target / EDA_FIGURE_NAMES[3]

    _plot_fig1_latency_ecdf_and_spans(report, bundle, p1)
    _plot_fig2_attribution(report, p2)
    _plot_fig3_homeostasis_timeseries(report, bundle, p3)
    _plot_fig4_calibration_and_sleep(report, p4)

    files = [str(p) for p in (p1, p2, p3, p4)]
    return {"available": True, "dpi": 300, "files": files}


__all__ = ["EDA_FIGURE_NAMES", "render_eda_plots"]
