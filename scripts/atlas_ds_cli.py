#!/usr/bin/env python3
"""Unified CLI for V364 + SOTA 2028 Cross-Telemetry ATLAS SOTA Data Science Platform (`ds` & `ds:diff`)."""
from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import polars as pl

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from atlas_ds.agi_eval import (  # noqa: E402
    evaluate_calibration_and_gate,
    evaluate_dependence_and_drift,
    evaluate_jepa_world_model,
    evaluate_system2_z3_oed,
)
from atlas_ds.causal_sleep import audit_substrate_ro, evaluate_sleep_its  # noqa: E402
from atlas_ds.census import run_vectorized_census  # noqa: E402
from atlas_ds.cross_telemetry import (  # noqa: E402
    build_cross_telemetry_report,
    diff_cross_telemetry_reports,
    render_ds_report_markdown,
)
from atlas_ds.diff_engine import diff_contracts, render_diff_markdown  # noqa: E402
from atlas_ds.eda_plots import render_eda_plots  # noqa: E402
from atlas_ds.loader import TELEMETRY_TABLES, load_telemetry_bundle  # noqa: E402
from atlas_ds.report import _json_clean, build_executive_scorecard_dict, write_artifacts  # noqa: E402
from atlas_ds.ring_diagnostics import (  # noqa: E402
    build_cid_recall_trace,
    compute_tail_attribution,
    compute_window_metadata,
    inspect_model_states_ro,
    read_swallow_ledger_ro,
    stratify_ops_recall,
    stratify_ops_sleep,
    stratify_ops_write,
    stratify_state_ticks,
    summarize_module_events,
    summarize_ops_rpc,
)
from atlas_ds.topology import build_memory_topology  # noqa: E402
from atlas_ds.visuals import render_all_figures  # noqa: E402


def _default_hermes_home() -> Path:
    env_h = os.environ.get("HERMES_HOME", "").strip()
    return Path(env_h).expanduser() if env_h else (Path.home() / ".hermes")


def _default_atlas_dir() -> Path:
    env_a = os.environ.get("ATLAS_DIR", "").strip()
    return Path(env_a).expanduser() if env_a else (_default_hermes_home() / "atlas")


def _default_report_dir() -> Path:
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return _default_atlas_dir() / "reports" / f"ds_{ts}"


def _extract_tables(bundle: Any) -> dict[str, pl.DataFrame]:
    out: dict[str, pl.DataFrame] = {}
    for name in ("state_ticks", "ops_recall", "ops_write", "ops_sleep", "ops_system2", "ops_rpc", "module_events"):
        df: Any = None
        if isinstance(bundle, dict):
            df = bundle.get(name) or (bundle.get("tables") or {}).get(name) or (bundle.get("frames") or {}).get(name)
        else:
            df = getattr(bundle, name, None)
            if df is None:
                tbls = getattr(bundle, "tables", None)
                if callable(tbls):
                    tbls = tbls()
                if isinstance(tbls, dict):
                    df = tbls.get(name)
            if df is None and isinstance(getattr(bundle, "frames", None), dict):
                df = bundle.frames.get(name)
        out[name] = df if isinstance(df, pl.DataFrame) else pl.DataFrame()
    return out


def _call_adapted(fn: Callable[..., Any], candidates: dict[str, Any], positional_fallback: tuple[Any, ...] = ()) -> Any:
    """Binds arguments cleanly by inspecting target function signature."""
    sig = inspect.signature(fn)
    params = sig.parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if has_var_kw:
        return fn(**candidates)

    bound_kw: dict[str, Any] = {}
    aliases = {
        "metrics_path": ("metrics_path", "path", "telemetry_dir"),
        "qualifying_min_events": ("qualifying_min_events", "min_pid_events", "min_events"),
        "bundle": ("bundle", "telemetry", "data"),
        "state_ticks": ("state_ticks", "st", "st_df", "ticks_df", "df_state"),
        "ops_recall": ("ops_recall", "rec", "rec_df", "recall_df"),
        "ops_write": ("ops_write", "wr", "wr_df", "write_df"),
        "ops_sleep": ("ops_sleep", "slp", "slp_df", "sleep_df"),
        "ops_system2": ("ops_system2", "sys2", "sys2_df", "system2_df"),
        "atlas_db": ("atlas_db", "db_path", "db"),
        "vec_db": ("vec_db", "vec_db_path", "metadata_sqlite"),
        "ladybug_dir": ("ladybug_dir", "kuzu_dir"),
        "qualifying_pids": ("qualifying_pids", "pids"),
    }

    reverse_map: dict[str, Any] = dict(candidates)
    for canon, alias_list in aliases.items():
        if canon in candidates:
            for al in alias_list:
                reverse_map.setdefault(al, candidates[canon])

    missing_required = False
    for pname, p in params.items():
        if p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        if pname in reverse_map:
            bound_kw[pname] = reverse_map[pname]
        elif p.default is inspect.Parameter.empty:
            missing_required = True
            break

    if not missing_required:
        return fn(**bound_kw)
    return fn(*positional_fallback)


def _cmd_run(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    raw_out = args.out_dir if args.out_dir is not None else args.export_dir
    export_dir: Path = raw_out.expanduser() if raw_out is not None else _default_report_dir()
    if ((export_dir / "ds_contract.json").exists() or (export_dir / "ds_report.json").exists()) and not args.overwrite:
        print(f"ERROR: {export_dir} already contains a report; pass --overwrite.", file=sys.stderr)
        return 2

    metrics_path = args.metrics_path.expanduser()
    db_path = args.db.expanduser()
    ladybug_dir = args.ladybug_dir.expanduser()
    vec_db = args.vec_db.expanduser()
    mnemosyne_db = args.mnemosyne_db.expanduser() if args.mnemosyne_db is not None else (_default_hermes_home() / "mnemosyne" / "data" / "mnemosyne.db")

    bundle = _call_adapted(
        load_telemetry_bundle,
        {
            "metrics_path": metrics_path,
            "pid": args.pid,
            "since_hours": args.since_hours,
            "qualifying_min_events": args.qualifying_min_events,
            # Keep the loader's atomic snapshot alive through the EDA stage.
            "snapshot_parent": export_dir / ".ds_snapshot",
        },
        (metrics_path,),
    )
    export_dir.mkdir(parents=True, exist_ok=True)
    tables = _extract_tables(bundle)
    st = tables["state_ticks"]
    rec = tables["ops_recall"]
    wr = tables["ops_write"]
    slp = tables["ops_sleep"]
    sys2 = tables["ops_system2"]

    core_table_counts = {name: int(tables[name].height) for name in TELEMETRY_TABLES}
    total_rows = sum(core_table_counts.values())

    qualifying_pids = getattr(bundle, "qualifying_pids", None)
    excluded_pids = getattr(bundle, "excluded_pids", None)

    census_res = _call_adapted(
        run_vectorized_census,
        {"bundle": bundle, "tables": tables, "qualifying_min_events": args.qualifying_min_events},
        (bundle,),
    )
    jepa_res = _call_adapted(
        evaluate_jepa_world_model,
        {"state_ticks": st, "ops_write": wr, "bundle": bundle},
        (st, wr),
    )
    cal_res = _call_adapted(
        evaluate_calibration_and_gate,
        {"ops_recall": rec, "state_ticks": st, "ops_rpc": tables.get("ops_rpc"), "bundle": bundle},
        (rec, st),
    )
    sys2_res = _call_adapted(
        evaluate_system2_z3_oed,
        {"ops_recall": rec, "ops_write": wr, "ops_system2": sys2, "state_ticks": st, "bundle": bundle},
        (sys2, rec, wr),
    )
    dep_res = _call_adapted(
        evaluate_dependence_and_drift,
        {"state_ticks": st, "ops_recall": rec, "qualifying_pids": qualifying_pids, "bundle": bundle},
        (st,),
    )
    sleep_res = _call_adapted(
        evaluate_sleep_its,
        {"ops_sleep": slp, "state_ticks": st, "atlas_db": db_path, "bundle": bundle},
        (slp,),
    )

    if args.no_substrate:
        substrate_res: dict[str, Any] = {"status": "skipped", "h3_raw_chat_share": None}
    else:
        substrate_res = _call_adapted(
            audit_substrate_ro,
            {"atlas_db": db_path, "vec_db": vec_db, "ladybug_dir": ladybug_dir},
            (db_path,),
        )

    topology_res: dict[str, Any] = {}
    if args.with_topology:
        topology_res = build_memory_topology(
            atlas_db=db_path,
            vec_db=vec_db,
            ladybug_dir=ladybug_dir,
            out_html=export_dir / "memory_topology.html",
        )

    eda_res: dict[str, Any] = {}
    if not args.no_eda:
        from atlas_ds.eda_engine import run_eda_stage

        # EDA lives inside the DS body: it consumes the SAME bundle state_ticks
        # frame as census/dependence/calibration — never a second snapshot read.
        # Its figures land in the shared DS gallery (v364_figs/), and its full
        # five-layer contract is embedded under contract["eda"]["full"] below.
        eda_res = run_eda_stage(
            bundle.snapshot_dir,
            export_dir / "v364_figs",
            snapshot_sha256=bundle.snapshot_sha256,
            src_label=metrics_path.name,
            make_png=True,  # EDA figures are rendered inline in the main dashboard
            min_pid_events=args.eda_min_pid_events,
            frame=st,
            standalone_dashboard=False,
            plots_subdir="",
            ops_rpc=tables.get("ops_rpc"),
            ops_sleep=slp,
            module_events=tables.get("module_events"),
        )
    else:
        eda_res = {"status": "disabled", "reason": "--no-eda", "pid_filter": {}, "pid_deltas": {}, "summary": {}}

    control_res: dict[str, Any] = {}
    if not args.no_control_loops:
        try:
            from atlas_ds.control_loops import audit_control_loops
            from atlas_ds.loader import build_event_frame

            # The control laws consume the canonical event frame within the DS body;
            # it pairs cross-table signals by pid as-of epoch_s, never by vertical stacking.
            ops_union = build_event_frame(bundle.tables() if hasattr(bundle, "tables") else tables)
            verdicts = audit_control_loops(ops_union)
            counts: dict[str, int] = {}
            for v in verdicts:
                st_key = str(v.get("status") or "UNKNOWN")
                counts[st_key] = counts.get(st_key, 0) + 1
            control_res = {
                "status": "ok",
                "rows_audited": int(ops_union.height),
                "verdicts": verdicts,
                "counts": counts,
                "summary": f"{counts.get('PASS', 0)}/{len(verdicts)} laws PASS, {counts.get('BROKEN', 0)} BROKEN, {counts.get('WARN', 0)} WARN",
            }
        except Exception as exc:  # noqa: BLE001 - a broken auditor must not kill the pipeline
            control_res = {"status": "error", "reason": f"{type(exc).__name__}: {exc}", "verdicts": [], "counts": {}}
            print(f"[atlas_ds] WARN control-loop audit failed: {control_res['reason']}", file=sys.stderr)
    else:
        control_res = {"status": "disabled", "reason": "--no-control-loops", "verdicts": [], "counts": {}}

    memory_map_res: dict[str, Any] = {}
    if args.with_memory_map:
        try:
            from atlas_ds.memory_map import load_atlas_kv_rows_ro, load_ladybug_edges_readonly, load_us_vectors_or_fallback

            kv_rows = load_atlas_kv_rows_ro(db_path)
            x_hash, vec_source = load_us_vectors_or_fallback(kv_rows, usearch_dir=vec_db.parent if vec_db else None)
            edges = load_ladybug_edges_readonly(ladybug_dir, {str(r.get("key")) for r in kv_rows if r.get("key")})
            memory_map_res = {
                "status": "ok",
                "kv_rows": len(kv_rows),
                "vector_source": vec_source,
                "vector_shape": [int(s) for s in x_hash.shape],
                "edges": len(edges),
                "edge_sample": [list(e) for e in edges[:20]],
            }
        except Exception as exc:  # noqa: BLE001
            memory_map_res = {"status": "error", "reason": f"{type(exc).__name__}: {exc}"}

    if args.no_substrate:
        cross_report = build_cross_telemetry_report(
            bundle,
            atlas_db=export_dir / "__no_substrate__" / "atlas.db",
            vec_db=None,
            mnemosyne_db=None,
            audit_db=None,
        )
    else:
        cross_report = build_cross_telemetry_report(
            bundle,
            atlas_db=db_path,
            vec_db=vec_db,
            mnemosyne_db=mnemosyne_db,
            audit_db=args.audit_db.expanduser() if getattr(args, "audit_db", None) is not None else None,
        )

    atlas_root_dir = db_path.parent if db_path is not None else _default_atlas_dir()
    _cid_trace, cid_coverage = build_cid_recall_trace(bundle)
    window_meta = compute_window_metadata(tables)
    if args.no_substrate:
        swallow_ledger: dict[str, Any] = {"available": False, "status": "skipped", "reason": "--no-substrate"}
        model_states: dict[str, Any] = {"available": False, "status": "skipped", "reason": "--no-substrate"}
    else:
        swallow_ledger = read_swallow_ledger_ro(atlas_root_dir / "swallow_ledger.jsonl")
        model_states = inspect_model_states_ro(atlas_root_dir)
    ring_diag = {
        "window": window_meta,
        "swallow_ledger": swallow_ledger,
        "model_states": model_states,
        "rpc_summary": summarize_ops_rpc(
            tables.get("ops_rpc", pl.DataFrame()),
            ops_write=tables.get("ops_write"),
            module_events=tables.get("module_events"),
        ),
        "cid_trace_coverage": cid_coverage,
        "state_ticks_stratified": stratify_state_ticks(st),
        "ops_recall_stratified": stratify_ops_recall(rec),
        "ops_write_stratified": stratify_ops_write(wr, module_events=tables.get("module_events", pl.DataFrame())),
        "ops_sleep_stratified": stratify_ops_sleep(slp),
        "module_events_summary": summarize_module_events(tables.get("module_events", pl.DataFrame())),
        "tail_attribution": compute_tail_attribution(rec, ops_rpc=tables.get("ops_rpc"), ops_sleep=slp),
    }
    cross_report["window"] = window_meta
    cross_report["ring_diagnostics"] = ring_diag

    contract: dict[str, Any] = {
        "meta": {
            "schema_version": "V368",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "metrics_path": str(metrics_path),
            "db_path": str(db_path),
            "mnemosyne_db_path": str(mnemosyne_db),
            "snapshot_sha256": bundle.snapshot_sha256,
            "snapshot_dir": str(bundle.snapshot_dir),
            "window": window_meta,
            "tables": core_table_counts,
            "total_rows": total_rows,
            "qualifying_pids": list(qualifying_pids) if qualifying_pids is not None else [],
            "excluded_pids": list(excluded_pids) if excluded_pids is not None else [],
        },
        "census": census_res,
        "world_model_jepa": jepa_res,
        "calibration_gate": cal_res,
        "system2_z3_oed": sys2_res,
        "dependence_drift": dep_res,
        "sleep_l3": sleep_res,
        "substrate_purity": substrate_res,
        "cross_telemetry": cross_report,
        "ring_diagnostics": ring_diag,
        "eda": eda_res,
        "control_loops": control_res,
    }
    if topology_res:
        contract["topology"] = topology_res
    if memory_map_res:
        contract["memory_map"] = memory_map_res

    figures: list[str] = []
    if not args.no_plots:
        if args.out_dir is not None or args.export_dir is None:
            eda_info = render_eda_plots(cross_report, bundle, export_dir)
            cross_report["eda_plots"] = eda_info
            v364_dir = export_dir / "v364_figs"
            v364_figs = render_all_figures(contract, bundle, v364_dir)
            for fp in eda_info.get("files") or []:
                figures.append(Path(fp).name)
            for vf in v364_figs:
                figures.append(f"v364_figs/{vf}")
        else:
            figures = render_all_figures(contract, bundle, export_dir)
            eda_info = render_eda_plots(cross_report, bundle, export_dir / "eda")
            cross_report["eda_plots"] = eda_info
    else:
        cross_report["eda_plots"] = {"available": False, "reason": "no_plots_flag", "files": []}

    # Deep EDA plots produced by the Polars engine, exposed in the main gallery.
    for plot in eda_res.get("plots") or []:
        figures.append(f"{eda_res.get('plots_dir') or 'v364_figs'}/{Path(plot).name}")

    contract["meta"]["elapsed_s"] = round(time.perf_counter() - t0, 3)
    contract["scorecard"] = build_executive_scorecard_dict(contract)
    artifacts = write_artifacts(contract, bundle, export_dir, figures)

    ds_report_json = export_dir / "ds_report.json"
    ds_report_md = export_dir / "ds_report.md"
    ds_report_json.write_text(
        json.dumps(_json_clean(cross_report), indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    ds_report_md.write_text(render_ds_report_markdown(cross_report, contract=contract), encoding="utf-8")

    verdict = contract["scorecard"].get("overall_verdict", "WARN")
    print(
        f"[atlas_ds] verdict={verdict} data_status={cross_report.get('data_status')} "
        f"total_rows={total_rows} tables={core_table_counts} "
        f"figs={len(figures)} elapsed={contract['meta']['elapsed_s']:.2f}s "
        f"out={artifacts['ds_contract']} report={ds_report_json}"
    )
    return 0


def _render_statistical_diff_section(stat_diff: dict[str, Any]) -> str:
    metrics = stat_diff.get("metrics") or {}
    lines: list[str] = [
        "",
        "## Cross-Telemetry Hypothesis Tests (Mann-Whitney U + Cliff's delta + BH FDR)",
        "",
        "| Metric | Median A | Median B | U | p-value | p-FDR | Cliff's delta | Verdict |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    rows_added = 0
    for name, val in metrics.items():
        if val.get("status") == "insufficient_samples":
            continue
        rows_added += 1
        lines.append(
            f"| `{name}` | {val.get('median_a')} | {val.get('median_b')} | {val.get('mannwhitney_u')} | "
            f"{val.get('p_value')} | {val.get('p_value_fdr')} | "
            f"{val.get('cliffs_delta')} ({val.get('effect_magnitude')}) | `{val.get('verdict')}` |"
        )
    if rows_added == 0:
        lines.append("| (none) | n/a | n/a | n/a | n/a | n/a | n/a | `INSUFFICIENT_SAMPLES` |")
    lines.append("")
    return "\n".join(lines)


def _cmd_diff(args: argparse.Namespace) -> int:
    a = json.loads(args.contract_a.read_text(encoding="utf-8"))
    b = json.loads(args.contract_b.read_text(encoding="utf-8"))
    has_contract_schema = ("calibration_gate" in a and "calibration_gate" in b) or ("census" in a and "census" in b)
    diff_res: dict[str, Any] = diff_contracts(a, b) if has_contract_schema else {
        "overall_verdict": "NEUTRAL",
        "run_a": str(args.contract_a),
        "run_b": str(args.contract_b),
        "subsystems": {},
    }
    stat_diff = diff_cross_telemetry_reports(a, b)
    diff_res["cross_telemetry_diff"] = stat_diff

    md = render_diff_markdown(diff_res) if has_contract_schema else f"# ATLAS Cross-Telemetry Diff: `{args.contract_a}` -> `{args.contract_b}`\n"
    if not (has_contract_schema and diff_res.get("hypothesis_tests")):
        md = md + _render_statistical_diff_section(stat_diff)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(_json_clean(diff_res), indent=2, ensure_ascii=False, allow_nan=False),
            encoding="utf-8",
        )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")

    overall = diff_res.get("overall_verdict") or diff_res.get("verdict") or "DONE"
    subs = diff_res.get("subsystems") or {}
    summary = ", ".join(f"{k}={v.get('verdict', '?')}" for k, v in subs.items() if isinstance(v, dict))
    print(f"[atlas_ds diff] overall={overall} tested_metrics={stat_diff.get('tested_metrics', 0)} | {summary}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    atlas_root = _default_atlas_dir()
    hermes_root = _default_hermes_home()

    parser = argparse.ArgumentParser(prog="atlas_ds_cli", description="ATLAS V364 + Cross-Telemetry Data Science CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run full vectorized Polars/DuckDB SOTA DS audit & export artifacts")
    p_run.add_argument("--metrics-path", type=Path, default=atlas_root / "telemetry")
    p_run.add_argument("--db", type=Path, default=atlas_root / "atlas.db")
    p_run.add_argument("--audit-db", type=Path, default=atlas_root / "atlas_audit.db")
    p_run.add_argument("--ladybug-dir", type=Path, default=atlas_root / "ladybug")
    p_run.add_argument("--vec-db", type=Path, default=atlas_root / "qdrant" / "metadata.sqlite")
    p_run.add_argument("--mnemosyne-db", type=Path, default=hermes_root / "mnemosyne" / "data" / "mnemosyne.db")
    p_run.add_argument("--export-dir", type=Path, default=None)
    p_run.add_argument("--out-dir", type=Path, default=None, help="Output directory (defaults to <ATLAS_DIR>/reports/ds_<timestamp>/)")
    p_run.add_argument("--pid", type=int, default=None)
    p_run.add_argument("--since-hours", type=float, default=None)
    p_run.add_argument("--qualifying-min-events", type=int, default=10)
    p_run.add_argument("--overwrite", action="store_true")
    p_run.add_argument("--no-plots", action="store_true")
    p_run.add_argument("--no-substrate", action="store_true")
    p_run.add_argument("--with-topology", action="store_true")
    p_run.add_argument("--with-eda", action="store_true", help=argparse.SUPPRESS)  # backward-compatible; EDA is default
    p_run.add_argument(
        "--no-eda",
        action="store_true",
        help="Skip the deep Polars/PyArrow EDA engine (atlas_ds.eda_engine, L1-L5) that runs on the SAME snapshot frame by default",
    )
    p_run.add_argument(
        "--no-control-loops",
        action="store_true",
        help="Skip the closed-loop control-law audit (atlas_ds.control_loops, L1-L6) that runs by default",
    )
    p_run.add_argument(
        "--with-memory-map",
        action="store_true",
        help="Add the read-only memory-map stage: atlas.db KV rows -> USearch/ONNX vectors + Ladybug edges",
    )
    p_run.add_argument("--eda-min-pid-events", type=int, default=50, help="EDA: drop PIDs below this event count (default 50)")

    p_diff = sub.add_parser("diff", help="Compare two ds_contract.json / ds_report.json epochs statistically")
    p_diff.add_argument("contract_a", type=Path)
    p_diff.add_argument("contract_b", type=Path)
    p_diff.add_argument("--out", type=Path, default=None)
    p_diff.add_argument("--json-out", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "run":
        return _cmd_run(args)
    if args.command == "diff":
        return _cmd_diff(args)
    return 1


if __name__ == "__main__":
    sys.exit(main())
