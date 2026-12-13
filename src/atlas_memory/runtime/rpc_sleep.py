"""Ring 5 (runtime): Sleep Consolidation, Causal Discovery & Skill Bake RPC Controller."""
from __future__ import annotations

import asyncio
import inspect
import os
import sqlite3
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from atlas_memory.cognition.sleep_pipeline import (
    enrich_sleep_telemetry,
    run_mnemosyne_r5_consolidation,
    run_self_introspective_sleep_gate,
)
from atlas_memory.cognition.sop_baker import ASTSafetyScanner, SleepBaker
from atlas_memory.math.causal_discovery import (
    InterventionalCausalDiscoveryEngine,
    _is_synthetic_coordinate_node,
    discover_causal_dag_subspace,
    trajectory_buffer_step_watermark,
)
from atlas_memory.math.inference import refit_calibration_engine
from atlas_memory.math.manifolds import (
    adapt_stiefel_windowed,
    get_stiefel_projector,
    project_vector_orthonormal,
)
from atlas_memory.spec.bus import (
    CausalEdge,
    ProceduralBakeReceipt,
    SleepCycleReceipt,
    WriteCommand,
    procedural_bake_receipt_to_wire,
    sleep_receipt_to_wire,
)
from atlas_memory.spec.models import (
    HERMES_DEFAULT_SESSION,
    ActionPlan,
    MemoryRecord,
    TrajectorySession,
)
from atlas_memory.spec.paths import resolve_atlas_data_root, resolve_hermes_home
from atlas_memory.spec.protocols import (
    PhaseSpanTracker,
    current_request_context,
    get_calibration_source,
    request_context_scope,
)
from atlas_memory.spec.read_quiescence import reads_quiet
from atlas_memory.substrate.arrow_causal import (
    CAUSAL_EDGE_ARROW_SCHEMA,
    causal_edges_from_arrow,
    causal_edges_to_arrow,
)
from atlas_memory.substrate.kv_wal import VerifiedKVStore
from atlas_memory.substrate.lakehouse import CognitiveLakehouse
from atlas_memory.telemetry.logging_sink import (
    get_cognitive_homeostasis_metrics,
    log_cognitive_pulse,
    log_event,
    log_procedural_bake,
    log_skill_compilation,
    log_sleep,
)
from atlas_memory.telemetry.pipeline import (
    _emit_metrics_record,
    aggregate_metrics,
    calibration_truth_scope,
    compact_telemetry_parquet,
    flush_metrics_ring,
)
from atlas_memory.telemetry.presentation import format_executive_telemetry_summary

"""Sleep Cycle, Trajectory Ingest & Session Lifecycle RPC Controller for AtlasDaemon."""





REM2_NOTEARS_BUDGET_MS = 400  # V328-A: twardy budżet czasu NOTEARS w rem2 — RED: 840–3530 ms (med 1049 ms) przy 0 krawędziach


def resolve_sleep_watermark(buffer_max: int, watermark: int) -> int:
    """V65 (BUG-012): stale-epoch guard dla watermarku cyklu snu."""
    if watermark > buffer_max:
        log_event(
            "server.controllers.sleep",
            "INFO",
            "Sleep watermark %d stale (buffer max %d) po restarcie daemona — reset do 0",
            watermark,
            buffer_max,
        )
        return 0
    return watermark


_CALIB_REFIT_LOCK = threading.Lock()


def _reconcile_graph_atomically(g_rec: Any) -> dict[str, Any]:
    """Reconcile storage and hydrate the read graph in one graph-lock critical section."""
    lock = getattr(g_rec, "_graph_lock", None)
    if lock is None:
        raise RuntimeError("graph store has no _graph_lock; refusing unsynchronized graph reconciliation")
    with lock:
        conn = getattr(g_rec, "conn", None)
        if conn is not None:
            conn.execute("RETURN 1")
        result = g_rec.gc.reconcile_graph_drift_sync()
        if conn is not None and callable(getattr(g_rec, "hydrate_from_disk_sync", None)):
            result = {"reconciliation": result, "hydration": g_rec.hydrate_from_disk_sync(reconcile=False)}
        return result if hasattr(result, "items") else {"result": result}


def _run_sleep_calibration_refit(cal_engine: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Serializes synchronous refits; truth labels are supplied by Ring 4's task-local scope."""
    with _CALIB_REFIT_LOCK:
        return refit_calibration_engine(cal_engine, **kwargs)


def _format_sleep_calibration_payload(cal_res: dict[str, Any] | None) -> dict[str, Any]:
    """Distinguish refit-attempt sample counts (`observed_pairs`) from published `artifact_samples`."""
    out = dict(cal_res or {})
    obs = int(out.get("observed_pairs", out.get("n_samples", 0)) or 0)
    action = str(out.get("action") or "")
    art = int(out.get("artifact_samples", obs if action == "published" else 0) or 0)
    out.setdefault("observed_pairs", obs)
    out.setdefault("artifact_samples", art)
    return out


def _sleep_mnemosyne_db_path(engine: Any) -> Path | None:
    """Mnemosyne DB scoped to THIS daemon: `None` on an isolated base_dir without a local DB.

    The default Mnemosyne DB under the canonical data root is only reachable when the engine still
    runs on the canonical atlas root and no MNEMOSYNE_DB_PATH override is present — an
    isolated sleep therefore cannot consolidate (or corrupt) the production store.
    """
    env_db = os.environ.get("MNEMOSYNE_DB_PATH", "").strip()
    if env_db:
        return Path(env_db).expanduser()
    base_root = Path(getattr(engine, "base_dir", None) or resolve_atlas_data_root())
    try:
        if base_root.resolve() != resolve_atlas_data_root().resolve():
            local_db = base_root.parent / "mnemosyne" / "data" / "mnemosyne.db"
            return local_db if local_db.is_file() else None
    except OSError as resolve_exc:
        log_event(
            "server.controllers.sleep", "DEBUG",
            "[SLEEP:PATH] mnemosyne db resolution fell back to HERMES_HOME: %r", resolve_exc,
        )
    return resolve_hermes_home() / "mnemosyne" / "data" / "mnemosyne.db"


def _sleep_telemetry_dir(engine: Any) -> Path:
    """Isolated telemetry target of this engine: `<base_dir>/telemetry` (never the global root)."""
    return Path(getattr(engine, "base_dir", None) or resolve_atlas_data_root()) / "telemetry"


def _sleep_hermes_home(engine: Any) -> Path:
    """Hermes home honouring HERMES_HOME; for an isolated base_dir the hub is its parent."""
    home = resolve_hermes_home()
    base_root = Path(getattr(engine, "base_dir", None) or resolve_atlas_data_root())
    try:
        if base_root.resolve() != resolve_atlas_data_root().resolve():
            return base_root.parent
    except OSError as resolve_exc:
        log_event(
            "server.controllers.sleep", "DEBUG",
            "[SLEEP:PATH] base_dir resolution fell back to HERMES_HOME: %r", resolve_exc,
        )
    return home


def _external_truth_map(engine: Any) -> dict[tuple[int, int], float]:
    """Pinned lane-B contract: echo-free labels from `CognitiveLakehouse.extract_external_truth_map`.

    R5-4 T1: the Arrow ring is flushed INTO the engine's own `<base_dir>/telemetry` first and the
    lakehouse is pinned to that same directory, so an isolated daemon's own recall rows are visible
    to the truth join instead of producing a silent `n_samples=0` calibration.
    """
    base_root = Path(getattr(engine, "base_dir", None) or resolve_atlas_data_root())
    tel_dir = _sleep_telemetry_dir(engine)
    try:
        flush_metrics_ring(telemetry_dir=tel_dir)
    except (OSError, RuntimeError, ValueError) as flush_exc:
        log_event(
            "server.controllers.sleep", "WARNING",
            "[SLEEP:CALIB] telemetry WAL flush into %s failed: %r", tel_dir, flush_exc,
        )
    try:
        lakehouse = CognitiveLakehouse(base_dir=base_root, telemetry_dir=tel_dir)
        extract = getattr(lakehouse, "extract_external_truth_map", None)
        if not callable(extract):
            log_event(
                "server.controllers.sleep", "WARNING",
                "[SLEEP:CALIB] CognitiveLakehouse.extract_external_truth_map absent — no external labels (echo-free skip)",
            )
            return {}
        raw_truth: dict[Any, Any] = extract(tolerance_s=300.0, window_s=None, max_rows=50_000) or {}
        return {(int(key[0]), int(key[1])): float(value) for key, value in raw_truth.items()}
    except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as truth_exc:
        log_event(
            "server.controllers.sleep", "WARNING",
            "[SLEEP:CALIB] external truth extraction failed: %r — no external labels (echo-free skip)", truth_exc,
        )
        return {}


class _ExternalTruthCalibrationSource:
    """Adapter: feeds a pinned external truth map into a Ring 4 `CalibrationSource` explicitly.

    Kept as the explicit-injection contract for the sleep refit: the lakehouse labels travel
    with the adapter (or the task-local Ring 4 truth scope) instead of swapping the shared
    dependency-injection slot, so no other producer ever observes a mutated source.
    """

    __slots__ = ("_inner", "_truth_map")

    def __init__(self, inner: Any, truth_map: dict[tuple[int, int], float]) -> None:
        self._inner = inner
        self._truth_map = dict(truth_map)

    def read_calibration_pairs(self, metrics_path=None, *, window_s=0.0, tail_bytes=0, max_records=50_000):
        """Forwards collection with the pinned truth map without rebinding the shared DI slot."""
        if self._inner is None:
            return [], {"records": 0, "used": 0, "dropped": 0, "bad_lines": 0, "missing": 0, "echo_rejected": 0}
        if "truth_map" not in inspect.signature(self._inner.read_calibration_pairs).parameters:
            log_event(
                "server.controllers.sleep", "WARNING",
                "[SLEEP:CALIB] source cannot accept an explicit truth_map — returning no samples (no global DI mutation)",
            )
            return [], {"records": 0, "used": 0, "dropped": 0, "bad_lines": 0, "missing": 0, "echo_rejected": 0}
        return self._inner.read_calibration_pairs(
            metrics_path, window_s=window_s, tail_bytes=tail_bytes, max_records=max_records, truth_map=self._truth_map,
        )


def _fit_jepa_lie_from_lakehouse(buffer: Any, latent_buffer: Any, base_dir: Path | str | None = None) -> dict[str, Any]:
    """Fits action-conditioned so(32) Lie JEPA generator on real trajectories.parquet transitions.

    Reads ``<base_dir>/trajectories.parquet`` via PyArrow zero-copy storage unpacking (handling
    ``pa.fixed_shape_tensor`` ExtensionType without Polars FST casts) and computes transition pairs
    using vectorized NumPy slices.
    """
    pq_path = getattr(buffer, "_parquet_path", None) if buffer is not None else None
    if pq_path:
        p = Path(pq_path)
    else:
        root = Path(base_dir) if base_dir is not None else resolve_atlas_data_root()
        p = root / "trajectories.parquet"
    if not p.is_file():
        return {"status": "no_parquet", "n_pairs": 0}
    try:
        pq_schema = pq.read_schema(str(p))
        col_names = set(pq_schema.names)
        if "latent_vector" not in col_names or "action_name" not in col_names:
            return {"status": "insufficient_schema", "n_pairs": 0}
        read_cols = [c for c in ("session_id", "timestamp", "step_id", "action_name", "latent_vector") if c in col_names]
        tbl = pq.read_table(str(p), columns=read_cols)
        if tbl.num_rows < 2:
            return {"status": "insufficient_schema", "n_pairs": 0}
        sort_cols = [c for c in ("session_id", "timestamp", "step_id") if c in tbl.column_names]
        if sort_cols:
            tbl = tbl.sort_by([(c, "ascending") for c in sort_cols])
        if tbl.num_rows > 1024:
            tbl = tbl.slice(tbl.num_rows - 1024, 1024)

        raw_col = tbl.column("latent_vector").combine_chunks()
        storage = raw_col.storage if isinstance(raw_col, pa.ExtensionArray) else raw_col
        n_rows = int(tbl.num_rows)
        if pa.types.is_fixed_size_list(storage.type):
            dim = int(storage.type.list_size)
            if dim <= 0:
                return {"status": "insufficient_schema", "n_pairs": 0}
            valid_mask = ~pc.is_null(storage).to_numpy(zero_copy_only=False)
            flat_vals = storage.values.slice(int(storage.offset) * dim, n_rows * dim)
            vecs = flat_vals.to_numpy(zero_copy_only=False).astype(np.float64, copy=False).reshape(n_rows, dim)
        elif pa.types.is_list(storage.type) or pa.types.is_large_list(storage.type):
            offsets = storage.offsets.to_numpy(zero_copy_only=False)
            lengths = np.diff(offsets)
            non_null = ~pc.is_null(storage).to_numpy(zero_copy_only=False)
            valid_lens = lengths[non_null]
            dim = int(valid_lens.max()) if valid_lens.size > 0 else 0
            if dim <= 0:
                return {"status": "insufficient_schema", "n_pairs": 0}
            valid_mask = non_null & (lengths == dim)
            if not bool(np.all(valid_mask)):
                keep_idx = np.flatnonzero(valid_mask)
                if keep_idx.size < 2:
                    return {"status": "insufficient_pairs", "n_pairs": int(keep_idx.size)}
                idx_arr = pa.array(keep_idx, type=pa.int64())
                tbl = tbl.take(idx_arr)
                storage = storage.take(idx_arr)
                offsets = storage.offsets.to_numpy(zero_copy_only=False)
                n_rows = int(tbl.num_rows)
                valid_mask = np.ones(n_rows, dtype=bool)
            start_off = int(offsets[0])
            span_len = int(offsets[-1]) - start_off
            if span_len != n_rows * dim:
                return {"status": "insufficient_schema", "n_pairs": 0}
            flat_vals = storage.values.slice(start_off, span_len)
            vecs = flat_vals.to_numpy(zero_copy_only=False).astype(np.float64, copy=False).reshape(n_rows, dim)
        else:
            return {"status": "insufficient_schema", "n_pairs": 0}

        if "session_id" in tbl.column_names:
            sid_arr = pc.fill_null(pc.cast(tbl.column("session_id").combine_chunks(), pa.string()), "default")
            sids = sid_arr.to_numpy(zero_copy_only=False)
        else:
            sids = np.full(n_rows, "default", dtype=object)
        act_arr = pc.fill_null(pc.cast(tbl.column("action_name").combine_chunks(), pa.string()), "inspect")
        actions = act_arr.to_numpy(zero_copy_only=False)

        norms = np.linalg.norm(vecs, axis=1)
        pair_mask = valid_mask[:-1] & valid_mask[1:] & (sids[:-1] == sids[1:]) & (norms[:-1] > 1e-6) & (norms[1:] > 1e-6)
        kept = int(np.count_nonzero(pair_mask))
        if kept < 2:
            return {"status": "insufficient_pairs", "n_pairs": kept}
        z0 = vecs[:-1][pair_mask]
        z1 = vecs[1:][pair_mask]
        unique_actions, action_idx = np.unique(actions[:-1][pair_mask].astype(str), return_inverse=True)
        encoded = np.vstack([
            np.asarray(latent_buffer.encode_action(ActionPlan(name=str(name))).ravel(), dtype=np.float64)
            for name in unique_actions
        ])
        fit_res = latent_buffer.fit_lie_generator_from_transitions(
            np.asarray(z0, dtype=np.float64),
            np.asarray(encoded[action_idx], dtype=np.float64),
            np.asarray(z1, dtype=np.float64),
            epochs=4,
            lr=0.10,
        )
        log_event(
            "server.controllers.sleep",
            "INFO",
            "[SLEEP:REM-2] Lie JEPA so(32) fitted on %d pairs: mean_cos=%.4f delta_cos=%+.4f p=%.2e",
            int(fit_res["n_pairs"]),
            float(fit_res["mean_cos_action"]),
            float(fit_res["delta_cos"]),
            float(fit_res["wilcoxon_p"]),
        )
        return {"status": "fitted", **fit_res}
    except (OSError, ValueError, TypeError, RuntimeError, AttributeError, pa.ArrowInvalid) as exc:
        log_event("server.controllers.sleep", "WARNING", "Lie JEPA lakehouse fit skipped: %s", exc)
        return {"status": "error", "error": repr(exc), "n_pairs": 0}


# --- V328-E: wyzwalacz autonomicznego snu (pętla tła) -------------------------
AUTONOMOUS_SLEEP_WRITE_QUOTA: int = 25
AUTONOMOUS_SLEEP_IDLE_SECONDS: float = 180.0
AUTONOMOUS_SLEEP_POLL_INTERVAL_S: float = 30.0
# V362-T2: quiescence-gate — sen tła nie wyrwie gathera trwającego recallu.
READ_QUIESCENCE_GRACE_S: float = float(os.getenv("ATLAS_SLEEP_READ_QUIESCENCE_GRACE_S") or 0.5)
READ_QUIESCENCE_MAX_WAIT_S: float = float(os.getenv("ATLAS_SLEEP_READ_QUIESCENCE_MAX_WAIT_S") or 3.0)
READ_QUIESCENCE_POLL_S: float = 0.05


def should_run_autonomous_sleep(
    seconds_since_sleep: float,
    dirty_writes: int,
    mutational_state: bool,
) -> bool:
    """V328-E: czysty kontrakt wyzwalacza autonomicznego snu.

    True gdy kwota zapisów (dirty_writes >= AUTONOMOUS_SLEEP_WRITE_QUOTA)
    LUB bezczynność >= AUTONOMOUS_SLEEP_IDLE_SECONDS przy dirty_writes > 0;
    zawsze wymaga mutational_state=True. Pusty stan (brak zapisów i mutacji)
    => False — sen nie odpala na czystym podłożu (idempotentność V319).
    """
    if not bool(mutational_state):
        return False
    if int(dirty_writes) >= AUTONOMOUS_SLEEP_WRITE_QUOTA:
        return True
    if float(seconds_since_sleep) >= AUTONOMOUS_SLEEP_IDLE_SECONDS and int(dirty_writes) > 0:
        return True
    return False


def autonomous_sleep_trigger_source(
    seconds_since_sleep: float,
    dirty_writes: int,
    mutational_state: bool,
) -> str:
    """V328-E: źródło wyzwalacza dla logu/telemetrii.

    'autonomous_write_quota' | 'autonomous_idle' gdy pętla tła spełnia próg;
    w przeciwnym razie 'rpc_session_end' (ścieżka wywołania synchronicznego).
    """
    if bool(mutational_state) and int(dirty_writes) >= AUTONOMOUS_SLEEP_WRITE_QUOTA:
        return "autonomous_write_quota"
    if (
        bool(mutational_state)
        and float(seconds_since_sleep) >= AUTONOMOUS_SLEEP_IDLE_SECONDS
        and int(dirty_writes) > 0
    ):
        return "autonomous_idle"
    return "rpc_session_end"


def resolve_anneal_targets(
    controller: Any,
    causal: Any,
    graph: Any,
    explicit_target: Any,
) -> list[str]:
    """Resolves highest-priority graph nodes for counterfactual MALA annealing."""
    if explicit_target and explicit_target != "Root":
        return [str(explicit_target)]
    if not hasattr(controller, "_annealed_history"):
        controller._annealed_history = deque(maxlen=32)
    targets: list[str] = []
    last_cpof = getattr(causal, "_last_cpof_entity", None)
    if last_cpof and str(last_cpof) not in controller._annealed_history:
        targets.append(str(last_cpof))
    for att in (getattr(controller, "_recent_attentions", None) or []):
        if att and str(att) not in targets and str(att) not in controller._annealed_history and len(targets) < 3:
            targets.append(str(att))
    if not targets:
        nx_g = getattr(graph, "nx_graph", None)
        nodes = list(nx_g.nodes()) if (nx_g is not None and hasattr(nx_g, "nodes")) else []
        try:
            sorted_nodes = sorted(nodes, key=lambda n: int(nx_g.degree(n)), reverse=True)
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            log_event("server.controllers.sleep", "DEBUG", "anneal target degree sort fallback: %s", exc)
            sorted_nodes = nodes
        for s_n in (str(n) for n in sorted_nodes):
            if s_n not in targets and s_n not in controller._annealed_history:
                targets.append(s_n)
                if len(targets) >= 3:
                    break
        if not targets and sorted_nodes:
            targets.append(str(sorted_nodes[0]))
    return targets or ["Root"]


def log_sleep_artifacts(
    controller: Any,
    stats: Any,
    baked_results: ProceduralBakeReceipt | list[ProceduralBakeReceipt] | tuple[ProceduralBakeReceipt, ...],
    anneal_info: Any,
    tracker: Any | None = None,
    causal_res: dict[str, Any] | None = None,
) -> None:
    """Emits structured audit and telemetry events for sleep consolidation cycle."""
    if isinstance(baked_results, ProceduralBakeReceipt):
        items = tuple(baked_results.procedures)
        default_new = int(baked_results.baked_count)
    else:
        items = tuple(baked_results)
        default_new = sum(1 for r in items if r.status != "noop_already_baked")
    for res in items:
        if res.status == "noop_already_baked":
            continue
        det = res.details or {}
        sop_id = res.procedure_id or str(det.get("sop_id") or "")
        steps_cnt = int(det.get("steps_count") or len(det.get("steps") or ()))
        trigger = str(det.get("signature") or det.get("name") or "")
        skill_path = res.skill_path or str(det.get("skill_path") or "")
        log_procedural_bake(sop_id, steps_cnt, trigger, skill_path=skill_path)
        if det.get("skill_registered"):
            log_skill_compilation(str(det.get("name") or sop_id), ast_status="passed", target_path=skill_path)
    spans_bar = tracker.format_bar() if tracker is not None and hasattr(tracker, "format_bar") else None
    spans_ms = tracker.spans_ms if tracker is not None and hasattr(tracker, "spans_ms") else None
    tot_ms = max(0.1, float(tracker.total_elapsed_ms)) if tracker is not None else max(0.1, float(getattr(stats, "duration_ms", 0.0) or 0.0))
    stiefel_proj = get_stiefel_projector()
    c_res = causal_res or {}
    sops_summary = getattr(controller, "_last_sops_summary", None) or {}
    sops_newly_baked = int(sops_summary.get("sops_newly_baked", default_new))
    sops_total_active = int(sops_summary.get("sops_total_active", len(items)))
    anchor_res = getattr(controller, "_last_anchor_res", None) or {}
    jepa_lie_fit = getattr(controller, "_last_jepa_lie_fit", None) or {}
    auditor_obj = getattr(getattr(controller, "engine", None), "auditor", None)
    dream_res = getattr(auditor_obj, "_last_dream_res", None) or {}
    intro_res = getattr(controller, "_last_introspection_res", None) or {}
    lie_pairs = int(jepa_lie_fit.get("n_pairs", jepa_lie_fit.get("pairs", 0)) or 0)
    lie_mean_cos = float(jepa_lie_fit.get("mean_cos_action", jepa_lie_fit.get("mean_cos", 0.0)) or 0.0)
    lie_delta_cos = float(jepa_lie_fit.get("delta_cos", 0.0) or 0.0)
    bary_01_before = float(anchor_res.get("coh_l0_l1_before", 0.0) or 0.0)
    bary_01_after = float(anchor_res.get("coh_l0_l1_after", 0.0) or 0.0)
    bary_12_before = float(anchor_res.get("coh_l1_l2_before", 0.0) or 0.0)
    bary_12_after = float(anchor_res.get("coh_l1_l2_after", 0.0) or 0.0)
    sleep_extra = enrich_sleep_telemetry({
        "trigger_source": str(getattr(controller, "_current_trigger_source", "sleep_cycle") or "sleep_cycle"),
        "stiefel_evr_gain": round(float(getattr(stiefel_proj, "last_evr_gain", 0.0) or 0.0), 6),
        "stiefel_ortho_err": float(stiefel_proj.compute_orthogonality_error() if hasattr(stiefel_proj, "compute_orthogonality_error") else (getattr(stiefel_proj, "last_orthogonality_error", 0.0) or 0.0)),
        "stiefel_adaptation_count": int(getattr(stiefel_proj, "adaptation_count", 0) or 0),
        "notears_edges_discovered": int(c_res.get("notears_edges_discovered", 0) or 0),
        "notears_samples": int(c_res.get("notears_samples", 0) or 0),
        "notears_status": str(c_res.get("notears_status", "unknown")),
        "notears_frobenius_norm": round(float(c_res.get("notears_weight_frobenius_norm", 0.0) or 0.0), 6),
        "notears_acyclicity_h": round(float(c_res.get("notears_acyclicity_h", 0.0) or 0.0), 10),
        "notears_eff_tau_w": round(float((c_res.get("notears_diag") or {}).get("eff_tau_w", 0.0) or 0.0), 6),
        "anneal_iterations": int((anneal_info or {}).get("iterations", 0) or 0),
        "anneal_converged": bool((anneal_info or {}).get("converged", False)),
        "mala_acceptance_rate": float((anneal_info or {}).get("mala_acceptance_rate", 0.0) or 0.0),
        "replay_episodes_n": int(dream_res.get("replay_episodes_n", 0) or 0),
        "replay_mean_G": float(dream_res.get("replay_mean_G", 0.0) or 0.0),
        "replay_mean_mcts_us": float(dream_res.get("replay_mean_mcts_us", 0.0) or 0.0),
        "gw_topology_drift": float(intro_res.get("gw_topology_drift", 0.0) or 0.0),
        "mala_temp_scale": float(intro_res.get("mala_temp_scale", 1.0) or 1.0),
        "mcd_outlier_frac": float(intro_res.get("mcd_outlier_frac", 0.0) or 0.0),
        "replay_top_k": int(intro_res.get("replay_top_k", 5) or 5),
        "sops_newly_baked": sops_newly_baked,
        "sops_total_active": sops_total_active,
        "lie_jepa_pairs": lie_pairs,
        "lie_jepa_mean_cos": lie_mean_cos,
        "lie_jepa_delta_cos": lie_delta_cos,
        "bary_coh_l0_l1_before": bary_01_before,
        "bary_coh_l0_l1_after": bary_01_after,
        "bary_coh_l1_l2_before": bary_12_before,
        "bary_coh_l1_l2_after": bary_12_after,
    }, stats, intro_res, c_res)
    for coh_k in ("coh_l0_l1_before", "coh_l0_l1_after", "coh_l1_l2_before", "coh_l1_l2_after"):
        if coh_k in anchor_res:
            sleep_extra[coh_k] = float(anchor_res[coh_k])
    if "anchor_iterations_used" in anchor_res:
        sleep_extra["anchor_iterations_used"] = int(anchor_res["anchor_iterations_used"])
    log_sleep(
        session_id=current_request_context().session_id or "cycle",
        records_count=getattr(stats, "consolidated_records", 0),
        pruned_count=getattr(stats, "pruned_stale_facts", 0) + int(getattr(stats, "declarative_gc_pruned", 0)),
        sops_count=sops_total_active if sops_total_active > 0 else len(items),
        duration_ms=tot_ms,
        spans=spans_bar,
        spans_ms=spans_ms,
        extra_fields=sleep_extra,
    )
    log_event(
        "server.controllers.sleep",
        "INFO",
        "[SLEEP:AUTONOMOUS] Shadow Drain -> Declarative Consolidator -> MALA Anneal -> Orphan GC -> SOP Bake -> WAL Checkpoint",
    )
    controller._last_sleep_timestamp = time.time()
    controller._writes_since_sleep = 0  # V328-E: sen skończony — podłoże czyste, licznik od zera
    log_event(
        "server.controllers.sleep",
        "INFO",
        "[COG:SLEEP] anneal_iterations=%d anneal_converged=%s status=%s",
        int((anneal_info or {}).get("iterations", 0) or 0),
        bool((anneal_info or {}).get("converged", False)),
        str((anneal_info or {}).get("status", "skipped")),
    )


def adapt_sleep_stiefel_manifold(engine: Any, dry_run: bool, max_vectors: int = 256) -> int:
    """Adapts Stiefel manifold projection subspace from up to `max_vectors` active memory vectors and rotates L1 latent basis."""
    if dry_run or engine is None:
        return 0
    try:
        return adapt_stiefel_windowed(
            getattr(engine, "vector_store", None),
            target_dir=getattr(engine, "base_dir", None),
            lr=0.025,
            max_vectors=max_vectors,
            latent_buffer=getattr(engine, "latent", None),
        )
    except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
        log_event("server.controllers.sleep", "DEBUG", "stiefel adaptation note: %s", exc)
        return 0


def _persist_notears_summary(
    host: Any,
    edges: Any,
    res: dict[str, Any],
    g_obj: Any,
) -> None:
    """Flushes NOTEARS graph checkpoint and persists durable summary record via EpistemicWritePath."""
    if g_obj is not None and callable(getattr(g_obj, "checkpoint", None)):
        g_obj.checkpoint()
    wp = (
        getattr(host, "write_path", None)
        or getattr(getattr(host, "engine", None), "write_path", None)
    )
    edge_objs = causal_edges_from_arrow(edges) if isinstance(edges, pa.Table) else tuple(edges or ())
    compact_edges = [
        {
            "source": e.source,
            "predicate": e.predicate,
            "target": e.target,
            "confidence": round(float(e.weight), 4),
        }
        for e in edge_objs[:24]
    ]
    payload = {
        "edge_count": int(res.get("notears_injected", 0) or 0),
        "edges_discovered": int(res.get("notears_edges_discovered", 0) or 0),
        "w_frob": round(float(res.get("notears_weight_frobenius_norm", 0.0) or 0.0), 6),
        "acyclicity_h": round(float(res.get("notears_acyclicity_h", 0.0) or 0.0), 10),
        "path": str(res.get("notears_path", "unknown")),
        "edges": compact_edges,
        "updated_at": time.time(),
    }
    meta = {"system": True, "subsystem": "causal.notears"}
    if wp is not None and callable(getattr(wp, "persist_internal_metadata", None)):
        wp.persist_internal_metadata("atlas:notears:summary", payload, metadata=meta, reason="notears_discovery")
        return
    kv_store = (
        getattr(host, "kv_store", None)
        or getattr(host, "kv", None)
        or getattr(getattr(host, "engine", None), "kv", None)
        or getattr(wp, "kv_store", None)
    )
    if kv_store is not None and callable(getattr(kv_store, "set_internal_metadata_sync", None)):
        kv_store.set_internal_metadata_sync(
            "atlas:notears:summary",
            payload,
            metadata=meta,
            reason="notears_discovery",
        )


def run_sleep_causal_discovery(host: Any, buffer: Any, dry_run: bool) -> dict[str, Any]:
    """Discovers interventional causal DAG from trajectory buffer during REM-2."""
    buf_samples = int(len(getattr(buffer, "_steps", []))) if buffer is not None else 0
    res: dict[str, Any] = {
        "notears_edges_discovered": 0,
        "notears_samples": buf_samples,
        "notears_status": "skipped_dry_run" if dry_run else "no_causal_engine",
        "notears_weight_frobenius_norm": 0.0,
        "notears_acyclicity_h": 0.0,
    }
    if dry_run or host is None or buffer is None:
        return res
    c_eng = (
        getattr(host, "causal_engine", None)
        or getattr(getattr(host, "engine", None), "causal_engine", None)
        or getattr(getattr(host, "daemon", None), "causal_engine", None)
        or getattr(getattr(host, "_daemon", None), "causal_engine", None)
    )
    if c_eng is None:
        return res
    cur_wm = trajectory_buffer_step_watermark(buffer)
    prev_wm = getattr(host, "last_notears_step_watermark", -1)
    if isinstance(prev_wm, int) and prev_wm >= 0 and cur_wm <= prev_wm:
        res["notears_status"] = "noop_unchanged_window"
        res["notears_diag"] = {
            "status": "noop_unchanged_window",
            "reason": "noop_unchanged_window",
            "samples": buf_samples,
            "watermark": cur_wm,
        }
        return res
    try:
        wp = getattr(host, "write_path", None) or getattr(getattr(host, "engine", None), "write_path", None)
        g_obj = getattr(host, "graph", None) or getattr(getattr(host, "engine", None), "graph", None)
        c_disc = InterventionalCausalDiscoveryEngine(causal_engine=c_eng, graph_store=g_obj, write_path=wp)
        t_deadline = time.perf_counter() + REM2_NOTEARS_BUDGET_MS / 1000.0
        res["notears_budget_ms"] = REM2_NOTEARS_BUDGET_MS
        discover_target: Any = buffer
        pq_path = getattr(buffer, "_parquet_path", None)
        if buf_samples < 8 and pq_path and Path(pq_path).is_file():
            lh_mat, _lh_names = CognitiveLakehouse(base_dir=Path(pq_path).parent).build_notears_trajectory_matrix()
            if lh_mat.shape[0] >= 8:
                discover_target = lh_mat
        pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rem2-notears")
        future = None
        inner_budget = max(120.0, float(REM2_NOTEARS_BUDGET_MS) - 120.0)
        try:
            future = pool.submit(
                c_disc.discover_and_inject_from_buffer,
                discover_target,
                graph_obj=g_obj,
                budget_ms=inner_budget,
            )
            remaining_s = max(t_deadline - time.perf_counter(), 0.05)
            c_edges, h_val, w_frob = future.result(timeout=remaining_s)
        except FutureTimeoutError:
            # Hard wall: rem2 stops waiting. NOTE: the worker thread cannot be preempted
            # in-process — it may still finish and inject late (logged, tracked in diag).
            if future is not None:
                future.cancel()
            c_edges, h_val, w_frob = CAUSAL_EDGE_ARROW_SCHEMA.empty_table(), 0.0, 0.0
            res["notears_status"] = "budget_timeout_full_space"
            log_event(
                "server.controllers.sleep", "WARNING",
                "[SLEEP:REM-2] NOTEARS exceeded hard budget %d ms — wall broken, worker may finish late",
                REM2_NOTEARS_BUDGET_MS,
            )
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
        host.last_notears_step_watermark = cur_wm
        diag = getattr(c_disc, "last_diag", None)
        diag_d = diag if hasattr(diag, "items") else None
        n_disc = int(c_edges.num_rows) if isinstance(c_edges, pa.Table) else len(c_edges)
        res["notears_edges_discovered"] = n_disc
        res["notears_injected"] = int(getattr(c_disc, "last_injected_count", 0) or 0)
        res["notears_weight_frobenius_norm"] = float(w_frob)
        res["notears_acyclicity_h"] = float(h_val)
        res["notears_diag"] = diag
        res["notears_path"] = "full_space"
        if diag_d is not None:
            res["notears_samples"] = int(diag_d.get("samples", buf_samples) or 0)
            res["notears_status"] = str(diag_d.get("reason") or ("discovered" if n_disc else "no_edges"))
        else:
            res["notears_samples"] = buf_samples
            res["notears_status"] = "discovered" if n_disc else "no_edges"
        if n_disc:
            log_event("server.controllers.sleep", "INFO", "[SLEEP:REM-2] Causal discovery injected %d edges (||W||_F=%.4f, h=%.6f)", n_disc, w_frob, h_val)
            if int(res.get("notears_injected", 0) or 0) > 0:
                _persist_notears_summary(host, c_edges, res, g_obj)
        remaining_ms = (t_deadline - time.perf_counter()) * 1000.0
        dims_full = int((diag_d or {}).get("dims", 0) or 0)
        w_rms_full = float(w_frob) / dims_full if dims_full > 0 else 0.0
        eff_tau_full = float((diag_d or {}).get("eff_tau_w", 0.0) or 0.0)
        full_reason = str((diag_d or {}).get("reason", "") or "")
        under_floor = (
            (n_disc == 0)
            and full_reason in ("no_edges_above_threshold", "no_edges", "")
            and (eff_tau_full <= 0.0 or w_rms_full < eff_tau_full)
        )
        if under_floor:
            log_event("server.controllers.sleep", "INFO",
                      "[SLEEP:REM2] notears_floor_fallback -> subspace (reason=%r tau=%.4f rms=%.4f)",
                      full_reason, eff_tau_full, w_rms_full)
        # V328-CHECKER & V333-OMEGA: subspace fallback runs in ~10ms with bounded budget.
        if under_floor:
            sub_mat, sub_names = c_disc.extract_trajectory_matrix(buffer)
            sub = dict(
                discover_causal_dag_subspace(
                    sub_mat,
                    lag=int((diag_d or {}).get("best_lag", 1) or 1),
                    entity_names=sub_names,
                    budget_ms=max(25.0, min(max(remaining_ms, 0.0), 80.0)),
                )
            )
            res["notears_subspace"] = {
                k: sub.get(k)
                for k in ("edges", "status", "subspace", "eff_tau_w", "w_rms", "stat_floor", "selected_lag", "elapsed_ms", "numbers")
            }
            sub_causal = tuple(
                CausalEdge(
                    source=str(e["source"]),
                    target=str(e["target"]),
                    weight=max(0.0, min(1.0, float(e.get("confidence", 0.7) or 0.7))),
                    predicate=str(e.get("predicate") or "causes"),
                    lag=int(e.get("lag", 0) or 0),
                )
                for e in sub["edges"]
                if e.get("source") and e.get("target")
            )
            sub_tbl = causal_edges_to_arrow(sub_causal)
            c_disc.last_latent_dag_edges = sub_tbl
            res["notears_path"] = "subspace"
            semantic_edges = [
                e for e in sub_causal
                if not _is_synthetic_coordinate_node(e.source) and not _is_synthetic_coordinate_node(e.target)
            ]
            res["notears_edges_discovered"] = len(sub_causal)
            res["notears_injected"] = 0
            res["notears_weight_frobenius_norm"] = float(sub.get("w_frob", 0.0) or 0.0)
            res["notears_acyclicity_h"] = float(sub.get("acyclicity_h", 0.0) or 0.0)
            res["notears_status"] = f"subspace_{sub.get('status', 'unknown')}"
            if semantic_edges:
                injected = c_disc.inject_edges_to_graph(semantic_edges, g_obj)
                res["notears_injected"] = int(injected)
                if int(injected) > 0:
                    _persist_notears_summary(host, semantic_edges, res, g_obj)
                log_event(
                    "server.controllers.sleep", "INFO",
                    "[SLEEP:REM-2] Subspace path injected %d/%d edges (eff_tau=%.4f, RMS=%.4f, floor=%.4f)",
                    injected, len(semantic_edges), float(sub.get("eff_tau_w", 0.0) or 0.0),
                    float(sub.get("w_rms", 0.0) or 0.0), float(sub.get("stat_floor", 0.0) or 0.0),
                )
    except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
        log_event("server.controllers.sleep", "DEBUG", "causal discovery note: %s", exc)
        res["notears_status"] = f"error:{type(exc).__name__}"
    return res


def emit_trajectory_ingest_metrics(
    session_id: str,
    count: int,
    buffer: Any,
    adapted_steps: int,
    ttt_step_count: int,
    jepa_eff_rank: float,
    pre_hier: dict[str, Any],
    post_hier: dict[str, Any],
    t_start: float,
) -> None:
    """V275: Emits structured trajectory_ingest telemetry record."""
    _emit_metrics_record(
        event="trajectory_ingest",
        outcome="ok",
        subsystem="l1_working.trajectory",
        latency_ms=round((time.perf_counter() - t_start) * 1000.0, 3),
        fields={
            "session_id": session_id,
            "ingested_steps": int(count),
            "buffer_size": int(len(getattr(buffer, "_steps", []))),
            "online_adapted_steps": int(adapted_steps),
            "ttt_step_count": int(ttt_step_count),
            "jepa_effective_rank": round(float(jepa_eff_rank), 6),
            "tau0_delta": round(float(post_hier.get("tau0_norm", 0.0)) - float(pre_hier.get("tau0_norm", 0.0)), 6),
            "tau1_delta": round(float(post_hier.get("tau1_norm", 0.0)) - float(pre_hier.get("tau1_norm", 0.0)), 6),
            "tau2_delta": round(float(post_hier.get("tau2_norm", 0.0)) - float(pre_hier.get("tau2_norm", 0.0)), 6),
            "tau0_norm": round(float(post_hier.get("tau0_norm", 0.0)), 6),
            "tau1_norm": round(float(post_hier.get("tau1_norm", 0.0)), 6),
            "tau2_norm": round(float(post_hier.get("tau2_norm", 0.0)), 6),
        },
    )

_resolve_sleep_watermark = resolve_sleep_watermark

class SleepController:
    """Standalone domain controller providing sleep consolidation, trajectory ingestion, and session lifecycle RPC handlers."""

    _daemon: Any | None = None

    def __init__(
        self,
        engine: Any | None = None,
        write_path: Any | None = None,
        latent_buffer: Any | None = None,
        shadow_worker: Any | None = None,
        causal_engine: Any | None = None,
        daemon: Any | None = None,
        ttt_layer: Any | None = None,
    ) -> None:
        self.engine = engine
        self.write_path = write_path
        self.latent_buffer = latent_buffer
        self.shadow_worker = shadow_worker
        self.causal_engine = causal_engine or (getattr(daemon, "causal_engine", None) if daemon is not None else None) or (getattr(engine, "causal_engine", None) if engine is not None else None)
        self._daemon = daemon
        self._annealed_history: list[str] = []
        self.ttt_layer: Any | None = ttt_layer
        self.graph: Any | None = None
        self._is_sleeping: bool = False
        self._calib_refit_res: dict[str, Any] = {}
        # V328-E: stan wyzwalacza autonomicznego snu (pętla tła).
        self._last_sleep_timestamp: float = time.time()
        self._writes_since_sleep: int = 0
        self._last_sleep_window_stamp: tuple[int, int, int] | None = None
        self._autonomous_wake_event: asyncio.Event | None = None
        self.last_notears_step_watermark: int = -1
        self._last_sleep_causal_res: dict[str, Any] = {}
        self._last_introspection_res: dict[str, Any] = {}
        self._last_introspection_sig: tuple[int, int] = (-1, -1)
        self._prev_topology_matrix: np.ndarray | None = None
        self._last_anchor_res: dict[str, float] = {}
        self._last_jepa_lie_fit: dict[str, Any] = {}
        self._last_sops_summary: dict[str, int] = {"sops_newly_baked": 0, "sops_total_active": 0}
        self._handle_get_stats: Any | None = None
        self.get_stats: Any | None = None
        self.socket_path: str = ""
        self._serving: bool = False
        self.graph_client: Any | None = None
        self.orchestrator: Any | None = None
        self.active_sensing: Any | None = None

    def record_dirty_write(self, count: int = 1) -> None:
        """V328-CHECKER (live defekt PID 134796): podpięcie KV zapisów (remember/set)
        do licznika wyzwalacza snu. Dotychczas `_writes_since_sleep` rosło wyłącznie
        z `trajectory/ingest` (sleep.py:618), więc realne zapisy KV nigdy nie budziły
        watchdoga (0× `trigger_source=autonomous_write_quota` po 50 zapisach)."""
        try:
            self._writes_since_sleep = int(self._writes_since_sleep) + max(0, int(count))
        except (TypeError, ValueError, AttributeError) as exc:
            self._writes_since_sleep = max(0, int(count))
            log_event("server.controllers.sleep", "DEBUG",
                      "[SLEEP:AUTONOMOUS] record_dirty_write reset licznika: %s", exc)
        if self._writes_since_sleep >= AUTONOMOUS_SLEEP_WRITE_QUOTA and self._autonomous_wake_event is not None:
            self._autonomous_wake_event.set()

    def get_handlers(self) -> dict[str, Any]:
        """Returns standard RPC handlers mapping for sleep operations."""
        return {
            "telemetry_report": self._handle_telemetry_report,
            "telemetry_flush": self._handle_telemetry_flush,
            "trigger_sleep_consolidation": self._handle_trigger_sleep_consolidation,
            "session/end": self._handle_session_end,
            "session_end": self._handle_session_end,
            "trajectory/ingest": self._handle_trajectory_ingest,
            "procedural/status": self._handle_procedural_status,
            "get_procedural_status": self._handle_procedural_status,
        }


    def _resolve_anneal_targets(self, causal: Any, graph: Any, explicit_target: Any) -> list[str]:
        return resolve_anneal_targets(self, causal, graph, explicit_target)

    async def _run_causal_anneal_phase(
        self,
        stats: Any,
        params: dict[str, Any],
        write_proxy: Any = None,
    ) -> dict[str, Any]:
        """V68 / V192: faza wyżarzania grafu przyczynowego MALA w cyklu snu."""
        info: dict[str, Any] = {
            "status": "skipped", "target": str(params.get("anneal_target") or ""),
            "iterations": 0, "updated_edges": 0,
            "converged": False, "duration_ms": 0.0,
        }
        try:
            causal = self.causal_engine
            graph = getattr(causal, "graph", None) if causal is not None else None
            if causal is None or not hasattr(causal, "recalibrate_graph_with_annealer"):
                info["status"] = "no_causal_engine"
            elif graph is None:
                info["status"] = "no_graph"
            else:
                max_iter = int(params.get("anneal_max_iter", 100))
                wp = write_proxy if write_proxy is not None else self.write_path
                targets = self._resolve_anneal_targets(causal, graph, params.get("anneal_target"))
                total_iter = 0
                total_updated = 0
                all_converged = True
                any_ok = False
                t0_ann = time.perf_counter()
                eng = self.engine
                pt = getattr(eng, "precision_tensor", None) if eng is not None else None
                act_s = (
                    (getattr(eng, "active_sensing", None) if eng is not None else None)
                    or self.active_sensing
                )
                mala_scale = max(1.0, float(params.get("mala_temp_scale", 1.0) or 1.0))
                for tgt in targets[:2]:
                    res = await causal.recalibrate_graph_with_annealer(
                        target_entity=tgt,
                        max_depth=1,
                        anneal_max_iter=max(10, min(max_iter, 40)),
                        write_path=wp,
                        precision_tensor=pt,
                        active_sensing=act_s,
                        temp_scale=mala_scale,
                    )
                    if res:
                        if res.get("status") in ("ok", "converged", "annealed"):
                            any_ok = True
                        total_iter += int(res.get("iterations", 0) or 0)
                        total_updated += int(res.get("updated_edges", 0) or 0)
                        if "mala_acceptance_rate" in res:
                            info["mala_acceptance_rate"] = float(res["mala_acceptance_rate"])
                        if "mala_step_size" in res:
                            info["mala_step_size"] = float(res["mala_step_size"])
                        if "mala_energy_delta" in res:
                            info["mala_energy_delta"] = float(res["mala_energy_delta"])
                        if not res.get("converged", False):
                            all_converged = False
                for t in targets:
                    self._annealed_history.append(t)
                if hasattr(causal, "_last_cpof_entity"):
                    causal._last_cpof_entity = None
                info["status"] = "ok" if any_ok else "skipped"
                info["target"] = targets[0] if len(targets) == 1 else f"targeted({','.join(targets[:5])})"
                info["targets"] = targets[:5]
                info["iterations"] = total_iter
                info["updated_edges"] = total_updated
                info["converged"] = all_converged
                info["duration_ms"] = (time.perf_counter() - t0_ann) * 1000.0
        except (TypeError, ValueError, KeyError, RuntimeError, OSError, AttributeError) as exc:
            log_event("server.controllers.sleep", "WARNING", "sleep anneal phase failed (non-critical): %s", exc)
            info["status"] = "error"
        return info

    def _adapt_trajectory_batch(self, buffer: Any, count: int, engine: Any) -> tuple[int, int, float]:
        adapted_steps, ttt_step_count, jepa_eff_rank = 0, 0, 0.0
        ttt_layer = getattr(engine, "ttt", None) or getattr(engine, "ttt_layer", None) or self.ttt_layer
        latent_buffer = getattr(engine, "latent_buffer", None) or getattr(engine, "latent", None) or self.latent_buffer
        if count <= 0 or (ttt_layer is None and latent_buffer is None):
            return adapted_steps, ttt_step_count, jepa_eff_rank
        try:
            total_steps = len(getattr(buffer, "_steps", []))
            start_idx = max(0, total_steps - count)
            recent_latents = buffer._latent_array[start_idx:total_steps]
            if ttt_layer is not None and hasattr(ttt_layer, "compress_stream") and len(recent_latents) > 0:
                inp_dim = int(getattr(ttt_layer, "input_dim", 64))
                vecs_proj = [project_vector_orthonormal(v, target_dim=inp_dim) for v in recent_latents]
                res = ttt_layer.compress_stream(vecs_proj)
                adapted_steps = int(res.get("steps_adapted", 0) if hasattr(res, "get") else getattr(res, "steps_adapted", 0))
                ttt_step_count = int(getattr(ttt_layer, "lifetime_step_count", 0))

            if latent_buffer is not None:
                rank_fn = getattr(latent_buffer, "trajectory_effective_rank", None) or getattr(latent_buffer, "effective_rank", None)
                if callable(rank_fn):
                    jepa_eff_rank = float(rank_fn())
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as e_adapt:
            log_event("server.controllers.sleep", "WARNING", "trajectory online adaptation failed: %s", e_adapt)
        return adapted_steps, ttt_step_count, jepa_eff_rank

    async def _handle_trajectory_ingest(self, params: dict[str, Any]) -> dict[str, Any]:
        """V64: przyjmuje REALNE trajektorie narzędzi z transcriptu agenta (objective success)."""
        session_id = str(params.get("session_id") or HERMES_DEFAULT_SESSION)
        steps = params.get("steps")
        if not isinstance(steps, list) or not steps:
            return {"status": "error", "error": "steps_required", "ingested": 0}
        engine = self.engine
        if engine is None or getattr(engine, "trajectory_buffer", None) is None:
            return {"status": "error", "error": "no_engine_buffer", "ingested": 0}
        buffer = engine.trajectory_buffer
        if not hasattr(buffer, "record_real_trajectory"):
            return {"status": "error", "error": "buffer_no_real_sink", "ingested": 0}
        clean: list[dict[str, Any]] = [
            s for s in steps
            if s and (s.get("tool_name") or s.get("action") or s.get("tool"))
        ]
        if not clean:
            return {"status": "error", "error": "no_valid_steps", "ingested": 0}
        t_traj0 = time.perf_counter()
        latent_buf = getattr(engine, "latent_buffer", None) or getattr(engine, "latent", None) or self.latent_buffer
        pre_hier = latent_buf.get_hierarchy_metrics() if (latent_buf is not None and hasattr(latent_buf, "get_hierarchy_metrics")) else {}
        try:
            count = buffer.record_real_trajectory(clean, session_id=session_id)
            if hasattr(buffer, "sync_to_default_parquet"):
                buffer.sync_to_default_parquet(getattr(engine, "base_dir", None))
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            log_event("server.controllers.sleep","WARNING","trajectory/ingest record failed: %s", exc)
            return {"status": "error", "error": str(exc), "ingested": 0}

        adapted_steps, ttt_step_count, jepa_eff_rank = self._adapt_trajectory_batch(buffer, count, engine)
        if hasattr(engine, "compute_free_energy"):
            engine.compute_free_energy()
        post_hier = latent_buf.get_hierarchy_metrics() if (latent_buf is not None and hasattr(latent_buf, "get_hierarchy_metrics")) else {}
        emit_trajectory_ingest_metrics(session_id, count, buffer, adapted_steps, ttt_step_count, jepa_eff_rank, pre_hier, post_hier, t_traj0)
        self._writes_since_sleep = int(self._writes_since_sleep) + int(count)  # V328-E: licznik brudnych zapisów
        log_event("server.controllers.sleep","DEBUG","[IPC:TRAJECTORY] ingest session=%s steps=%d adapted=%d", session_id, count, adapted_steps)
        return {
            "status": "ok", "session_id": session_id, "ingested": count, "source": "real",
            "online_adapted_steps": adapted_steps, "ttt_step_count": ttt_step_count, "jepa_effective_rank": jepa_eff_rank,
        }

    async def _phase_nrem_shadow_and_declarative(self, params: dict[str, Any], dry_run: bool) -> Any:
        eng = self.engine
        sw = self.shadow_worker or (
            getattr(eng, "shadow_worker", None) if eng else None
        )
        if sw is not None and hasattr(sw, "flush"):
            try:
                try:
                    if inspect.iscoroutinefunction(sw.flush):
                        await sw.flush(wait_s=0.75)
                    else:
                        sw.flush(wait_s=0.75)
                except TypeError:
                    if inspect.iscoroutinefunction(sw.flush):
                        await sw.flush()
                    else:
                        sw.flush()
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as _sw_exc:
                log_event("server.controllers.sleep", "DEBUG", "Shadow worker flush note: %s", _sw_exc)
        if dry_run:
            return SleepCycleReceipt()
        dream_top_k = max(5, int(params.get("dream_top_k", 5) or 5))
        return await self.engine.auditor.run_sleep_cycle_consolidation(dream_top_k=dream_top_k)

    async def _phase_rem1_epistemic_regrounding(self, stats: Any, params: dict[str, Any], dry_run: bool) -> Any:
        if dry_run:
            class _DryWriteProxy:
                def __init__(self) -> None:
                    self.committed: list = []
                def commit_relation(self, *a, **kw):
                    self.committed.append((a, kw))
                    return True
                def commit_relations_batch_sync(self, *a, **kw):
                    self.committed.append((a, kw))
                    return True
                def commit_relations_batch(self, batch, **kw):
                    self.committed.append(batch)
                    return list(range(batch.num_rows)) if isinstance(batch, pa.Table) else list(batch or [])
            return await self._run_causal_anneal_phase(stats, params, _DryWriteProxy())
        return await self._run_causal_anneal_phase(stats, params)

    async def _phase_rem2_procedural_and_weight_bake(
        self,
        params: dict[str, Any],
        dry_run: bool,
        skills_dir: Any,
        ttt_layer: Any,
        latent_buffer: Any,
        tracker: Any | None = None,
    ) -> tuple[ProceduralBakeReceipt, list[TrajectorySession], int, str]:
        def _span(name: str):
            return tracker.span(name) if tracker is not None and hasattr(tracker, "span") else nullcontext()

        with _span("rem2_procedural"):
            min_freq = params.get("min_frequency")
            # V272 T1 (F-103): REM2 używa singletonu procedural_store z engine — te same
            # SOPy, które konsumuje planner MCTS; brak per-sleep tworu tracącego wiedzę.
            eng = self.engine
            baker = getattr(eng, "procedural_store", None) if eng is not None else None
            if baker is None:
                baker = SleepBaker()
                if eng is not None:
                    eng.procedural_store = baker
            if min_freq is not None:
                baker.min_frequency = int(min_freq)
            buffer = getattr(eng, "trajectory_buffer", None)
            all_trajs = getattr(buffer, "trajectories", []) if buffer is not None else []
            kv = getattr(eng, "kv", None)
            watermark = 0
            if kv is not None:
                try:
                    state = await kv.get_state("atlas:sleep_watermark")
                    if state and isinstance(state.get("value"), (int, float)):
                        watermark = int(state["value"])
                except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                    log_event("server.controllers.sleep", "DEBUG", "sleep watermark read failed: %s", exc)
            buffer_max = max((int(t.max_step_id) for t in all_trajs), default=0)
            watermark = _resolve_sleep_watermark(buffer_max, watermark)
            new_trajs = [t for t in all_trajs if t.max_step_id > watermark]
            batch_cap = int(params.get("batch_cap", 200))
            if len(new_trajs) > batch_cap:
                new_trajs = new_trajs[-batch_cap:]
            bake_receipt = ProceduralBakeReceipt(status="ok")
            new_watermark = watermark
            watermark_advance_status = "unchanged"
            await asyncio.to_thread(adapt_sleep_stiefel_manifold, self.engine, dry_run)
            self._last_anchor_res = {}
            self._last_jepa_lie_fit = {}
            pre_hm = (
                latent_buffer.get_hierarchy_metrics()
                if (latent_buffer is not None and callable(getattr(latent_buffer, "get_hierarchy_metrics", None)))
                else {}
            )

            if dry_run:
                watermark_advance_status = "skipped_dry_run"
            elif new_trajs:
                eng = self.engine
                vector_store = getattr(eng, "vector_store", None)
                bake_receipt = await baker.auto_consolidate_and_bake(
                    trajectories=new_trajs,
                    kv_store=kv,
                    skills_dir=skills_dir,
                    vector_store=vector_store,
                    ttt_layer=ttt_layer,
                    jepa_buffer=latent_buffer,
                    write_path=self.write_path,
                    engine=self.engine,
                )
                new_watermark = int(max((int(t.max_step_id) for t in new_trajs), default=int(watermark)))
                if kv is not None and new_watermark > watermark:
                    wp = self.write_path
                    if not (wp is not None and (hasattr(wp, "write_command_async") or hasattr(wp, "write_async"))):
                        watermark_advance_status = "rejected:write_path_absent"
                    else:
                        try:
                            if hasattr(wp, "write_command_async"):
                                await wp.write_command_async(
                                    WriteCommand(
                                        key="atlas:sleep_watermark",
                                        value=new_watermark,
                                        confidence=1.0,
                                        metadata={"type": "sleep_watermark"},
                                        reason="sleep_cycle_idempotency",
                                    )
                                )
                            else:
                                await wp.write_async(
                                    key="atlas:sleep_watermark",
                                    value=new_watermark,
                                    confidence=1.0,
                                    metadata={"type": "sleep_watermark"},
                                    reason="sleep_cycle_idempotency",
                                )
                            watermark_advance_status = "ok"
                        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                            log_event("server.controllers.sleep", "WARNING", "sleep watermark advance rejected: %s", exc)
                            watermark_advance_status = f"rejected:write_path_error({exc})"
            sops_newly_baked = int(bake_receipt.baked_count)
            kv_sops_cnt = (
                int(kv.count_prefix_keys_sync("sop:procedure:"))
                if (kv is not None and callable(getattr(kv, "count_prefix_keys_sync", None)))
                else 0
            )
            sops_total_active = max(
                len(bake_receipt.procedures),
                len(getattr(baker, "baked_sops", {}) or {}),
                kv_sops_cnt,
            )
            self._last_sops_summary = {
                "sops_newly_baked": sops_newly_baked,
                "sops_total_active": sops_total_active,
            }
        with _span("rem2_anchor"):
            if not dry_run and latent_buffer is not None and hasattr(latent_buffer, "anchor_l2_to_l1"):
                anchor_res = latent_buffer.anchor_l2_to_l1(gamma_sleep=0.25, ttt_layer=ttt_layer)
                self._last_anchor_res = {
                    "coh_l0_l1_before": float(anchor_res.get("coh_l0_l1_before", pre_hm.get("hierarchy_coherence_l0_l1", 0.0))),
                    "coh_l0_l1_after": float(anchor_res.get("coh_l0_l1_after", 0.0)),
                    "coh_l1_l2_before": float(anchor_res.get("coh_l1_l2_before", pre_hm.get("hierarchy_coherence_l1_l2", 0.0))),
                    "coh_l1_l2_after": float(anchor_res.get("coh_l1_l2_after", 0.0)),
                    "anchor_iterations_used": float(anchor_res.get("anchor_iterations_used", 1)),
                }
                log_event(
                    "server.controllers.sleep",
                    "INFO",
                    "[SLEEP:REM-2] L0<->L1<->L2 barycentric anchored: coh_l0_l1_before=%.4f coh_l0_l1_after=%.4f coh_l1_l2_before=%.4f coh_l1_l2_after=%.4f iter=%.0f",
                    self._last_anchor_res["coh_l0_l1_before"],
                    self._last_anchor_res["coh_l0_l1_after"],
                    self._last_anchor_res["coh_l1_l2_before"],
                    self._last_anchor_res["coh_l1_l2_after"],
                    self._last_anchor_res["anchor_iterations_used"],
                )
            if (
                not dry_run
                and latent_buffer is not None
                and hasattr(latent_buffer, "fit_lie_generator_from_transitions")
            ):
                # R5-4 T2: parquet scan + fit run off the event loop; the fit reads THIS
                # daemon's `base_dir / trajectories.parquet`, never the global root.
                eng = self.engine
                eng_base = getattr(eng, "base_dir", None)
                self._last_jepa_lie_fit = await asyncio.to_thread(
                    _fit_jepa_lie_from_lakehouse,
                    buffer,
                    latent_buffer,
                    eng_base,
                )
                base_dir = eng_base
                if base_dir is not None and hasattr(latent_buffer, "persist_state"):
                    latent_buffer.persist_state(base_dir)
        with _span("rem2"):
            self._last_sleep_causal_res = await asyncio.to_thread(run_sleep_causal_discovery, self, buffer, dry_run)
        return bake_receipt, new_trajs, new_watermark, watermark_advance_status

    async def _phase_orphan_and_salience_gc(
        self,
        ttt_layer: Any,
        latent_buffer: Any,
        stats: Any,
        new_trajs: list[TrajectorySession],
        new_watermark: int,
        baked_results: ProceduralBakeReceipt,
    ) -> tuple[int, int]:
        eng = self.engine
        kv = getattr(eng, "kv", None)
        facts_superseded = int(getattr(stats, "facts_superseded", 0))
        curr_step = int(ttt_layer.lifetime_step_count or 0) if ttt_layer is not None else 0
        curr_hash = str(getattr(ttt_layer, "ttt_step_hash", "") or "")
        stale_derivations_flagged = 0
        if kv is not None and hasattr(kv, "batch_flag_stale_derivations_sync"):
            try:
                flagged_keys = kv.batch_flag_stale_derivations_sync(
                    current_ttt_step=curr_step,
                    step_delta_threshold=25,
                )
                stale_derivations_flagged = len(flagged_keys)
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as _audit_exc:
                log_event("server.controllers.sleep", "DEBUG", "stale derivation batch audit note: %s", _audit_exc)
        regrounded_cnt = 0
        if kv is not None and isinstance(kv, VerifiedKVStore) and (ttt_layer is not None or latent_buffer is not None):
            regrounded_cnt = self._reground_top_candidates(kv, ttt_layer, latent_buffer, curr_step, curr_hash)
        baked_items = baked_results.procedures
        has_work = bool(
            new_trajs
            or baked_items
            or facts_superseded > 0
            or int(getattr(stats, "pruned_stale_facts", 0) or 0) > 0
            or int(getattr(stats, "consolidated_records", 0) or 0) > 0
            or stale_derivations_flagged > 0
            or regrounded_cnt > 0
        )
        if has_work and kv is not None and hasattr(kv, "record_sleep_checkpoint"):
            try:
                sessions_consolidated = len({str(t.session_id or "") for t in new_trajs} - {""})
                await kv.record_sleep_checkpoint(
                    checkpoint_id=f"sleep-{int(time.time() * 1000)}",
                    last_processed_step_id=new_watermark,
                    sessions_consolidated=sessions_consolidated,
                    sops_baked=len(baked_items),
                    facts_superseded=facts_superseded,
                    duration_ms=float(getattr(stats, "duration_ms", 0.0)),
                )
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                log_event("server.controllers.sleep", "DEBUG", "sleep checkpoint record failed: %s", exc)
        return stale_derivations_flagged, facts_superseded

    def _reground_top_candidates(self, kv: Any, ttt_layer: Any, latent_buffer: Any, curr_step: int, curr_hash: str) -> int:
        regrounded_count = 0
        try:
            eng = self.engine
            causal_eng = getattr(eng, "causal_engine", None) or self.causal_engine
            top_candidates = kv.get_records_needing_revalidation_sync(limit=5)
            for cand in top_candidates:
                cand_rec = MemoryRecord.from_kv_row(cand) if cand else None
                if cand_rec is None:
                    continue
                c_key = cand_rec.key
                c_env = dict(cand_rec.derivation_envelope or {})
                c_meta = dict(cand_rec.metadata or {})
                vec = None
                vs = getattr(eng, "vector_store", None)
                if vs is not None and hasattr(vs, "get_vector_sync"):
                    vec = vs.get_vector_sync(c_key)

                repro_p_hat = 0.0
                jepa_energy = 0.0
                if vec is not None:
                    vec_arr = np.asarray(vec, dtype=np.float64)
                    if ttt_layer is not None and hasattr(ttt_layer, "forward"):
                        dim = int(getattr(ttt_layer, "input_dim", 64) if ttt_layer else 64)
                        vec_64 = project_vector_orthonormal(vec_arr, target_dim=dim)
                        try:
                            z_pred = np.asarray(ttt_layer.forward(vec_64), dtype=np.float64).reshape(-1)
                            k_dim = min(dim, int(z_pred.shape[0]))
                            norm_in = float(np.linalg.norm(vec_64[:k_dim])) + 1e-12
                            norm_out = float(np.linalg.norm(z_pred[:k_dim])) + 1e-12
                            cos_rec = float(np.dot(vec_64[:k_dim], z_pred[:k_dim]) / (norm_in * norm_out))
                            repro_p_hat = float(max(0.0, min(1.0, 0.5 * (cos_rec + 1.0))))
                        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as _adapt_exc:
                            log_event("server.controllers.sleep", "WARNING", "re-ground forward note: %s", _adapt_exc)

                    if latent_buffer is not None:
                        try:
                            dim_jepa = int(getattr(latent_buffer, "state_dim", 32))
                            vec_jepa = project_vector_orthonormal(vec_arr, target_dim=dim_jepa)
                            if hasattr(latent_buffer, "compute_energy"):
                                jepa_energy = float(latent_buffer.compute_energy(vec_jepa))
                            elif hasattr(latent_buffer, "current_state"):
                                cs = getattr(latent_buffer, "current_state", None)
                                if cs and hasattr(cs, "energy_score"):
                                    jepa_energy = float(cs.energy_score)
                        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as _energy_exc:
                            log_event("server.controllers.sleep", "WARNING", "re-ground compute_energy note: %s", _energy_exc)
                live_cpof_count = 0
                live_cpof_sev = 0.0
                rec_subject = str(c_meta.get("subject") or c_key)
                if causal_eng is not None and hasattr(causal_eng, "detect_cpof_sync"):
                    try:
                        cpof_list = causal_eng.detect_cpof_sync(rec_subject)
                        live_cpof_count = len(cpof_list)
                        live_cpof_sev = float(max((n.severity for n in cpof_list), default=0.0))
                    except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as _cpof_exc:
                        log_event("server.controllers.sleep", "DEBUG", "re-ground detect_cpof_sync note: %s", _cpof_exc)
                snap = (
                    self.engine.get_epistemic_telemetry_snapshot(force_refresh=True)
                    if hasattr(self.engine, "get_epistemic_telemetry_snapshot")
                    else None
                )
                c_env.update({
                    "repro_p_hat": repro_p_hat, "ttt_step": snap.ttt_step if snap else curr_step,
                    "ttt_step_hash": snap.ttt_step_hash if snap else curr_hash,
                    "jepa_energy": snap.jepa_energy if snap else jepa_energy,
                    "jepa_divergence": snap.jepa_divergence if snap else 0.0,
                    "effective_rank": snap.effective_rank if snap else 1.0, "cpof_count": live_cpof_count,
                    "cpof_severity": live_cpof_sev, "telemetry_provenance": "measured",
                })
                c_meta["needs_revalidation"] = False
                c_meta["derivation_envelope"] = c_env
                if self.write_path is not None and hasattr(self.write_path, "update_control_plane_derivation_sync"):
                    self.write_path.update_control_plane_derivation_sync(c_key, c_env, c_meta)
                elif hasattr(kv, "update_control_plane_derivation_sync"):
                    kv.update_control_plane_derivation_sync(c_key, c_env, c_meta)
                regrounded_count += 1
                last_reground_summary = {
                    "regrounded_count": float(regrounded_count),
                    "ttt_step": float(c_env["ttt_step"]),
                    "ttt_step_energy": float(snap.ttt_step_energy if snap else 0.0),
                    "ttt_lifetime_energy": float(snap.ttt_lifetime_energy if snap else 0.0),
                    "jepa_energy": float(c_env["jepa_energy"]),
                    "jepa_divergence": float(c_env["jepa_divergence"]),
                    "effective_rank": float(c_env["effective_rank"]),
                    "cpof_count": float(c_env["cpof_count"]),
                    "cpof_severity": float(c_env["cpof_severity"]),
                }
            if regrounded_count > 0:
                log_cognitive_pulse("server.sleep.reground", last_reground_summary)
        except (sqlite3.Error, OSError, KeyError, ValueError, RuntimeError) as _reground_exc:
            log_event("server.controllers.sleep", "WARNING", "active epistemic regrounding note: %s", _reground_exc)
        return regrounded_count

    async def _checkpoint_storage_and_parquet(self) -> None:
        """Durability phase: every blocking storage step runs off the event loop (R5-4 T2)."""
        eng = self.engine
        kv = getattr(eng, "kv", None)
        if hasattr(eng, "_persist_l0_step_counter"):
            await asyncio.to_thread(eng._persist_l0_step_counter)
        if kv is not None and hasattr(kv, "checkpoint_wal"):
            cp_res = await asyncio.to_thread(kv.checkpoint_wal, truncate=True)
            if asyncio.iscoroutine(cp_res):
                await cp_res
        graph = getattr(eng, "graph", None) if eng else None
        if graph is not None and hasattr(graph, "checkpoint"):
            await asyncio.to_thread(graph.checkpoint)
        tb = getattr(eng, "trajectory_buffer", None)
        if tb is not None and hasattr(tb, "sync_to_default_parquet"):
            try:
                await asyncio.to_thread(
                    tb.sync_to_default_parquet, getattr(eng, "base_dir", None)
                )
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as _tb_err:
                log_event("server.controllers.sleep", "DEBUG", "sleep parquet sync note: %s", _tb_err)
        # V250 (OPEN-1): USUNIĘTY hack `prev=0.05` + `soft_session_reset(gamma=0)` —
        # reżim po śnie musi być PRAWDĄ POMIAROWĄ. Sen jest realnym zdarzeniem
        # zapisu/re-groundingu, więc godnie kasuje zegar idle (delta_last = świeży
        # błąd predykcji); dalsze chłodzenie F zachodzi prawem exp(-dt/60).
        eng = self.engine
        if eng is not None and hasattr(eng, "note_predictive_activity"):
            eng.note_predictive_activity()
        try:
            await asyncio.to_thread(compact_telemetry_parquet)
        except (OSError, RuntimeError, ValueError) as _pq_exc:
            log_event("server.controllers.sleep", "DEBUG", "telemetry parquet compact skipped: %s", _pq_exc)

    def _log_sleep_artifacts(
        self,
        stats: Any,
        baked_results: ProceduralBakeReceipt,
        anneal_info: Any,
        tracker: Any | None = None,
        causal_res: dict[str, Any] | None = None,
    ) -> None:
        log_sleep_artifacts(self, stats, baked_results, anneal_info, tracker, causal_res=causal_res)

    async def _phase_finalize_sleep_checkpoint(
        self,
        stats: Any,
        baked_results: ProceduralBakeReceipt,
        anneal_info: Any,
        new_watermark: int,
        watermark_advance_status: str,
        new_trajs: list[TrajectorySession],
        dry_run: bool,
        stale_derivations_flagged: int,
        facts_superseded: int,
        tracker: Any | None = None,
        causal_res: dict[str, Any] | None = None,
        min_calib_samples: int | None = None,
    ) -> dict[str, Any]:
        if tracker is not None:
            with tracker.span("wal"):
                await self._checkpoint_storage_and_parquet()
        else:
            await self._checkpoint_storage_and_parquet()
        eng = self.engine
        daemon_ref = self._daemon
        if not dry_run:
            g_rec = (
                self.graph
                or getattr(daemon_ref, "graph", None)
                or getattr(eng, "graph", None)
                or getattr(getattr(daemon_ref, "engine", None), "graph", None)
            )
            if g_rec is not None and hasattr(g_rec, "gc") and hasattr(g_rec.gc, "reconcile_graph_drift_sync"):
                # R5-4 T2: reconcile + re-hydration are ONE critical section under the graph
                # RLock, so a concurrent recall sees either the pre- or post-reconcile topology
                # — never the cleared intermediate graph. The heavy sync work runs off-loop.
                await asyncio.to_thread(_reconcile_graph_atomically, g_rec)
        self._log_sleep_artifacts(stats, baked_results, anneal_info, tracker=tracker, causal_res=causal_res)
        # Ordering contract: the ring must be durable in the engine's OWN telemetry dir BEFORE the
        # truth map / calibration refit reads it (isolated base_dir, not the global root).
        flush_metrics_ring(telemetry_dir=_sleep_telemetry_dir(eng))
        # V330-C F-09: hook inkrementalnego refitu kalibracji bramek prefetch PO konsolidacji.
        # Warunki NOOP (min. liczba próbek, budżet czasu, jedna klasa) i odmowa bramki
        # bounds rozstrzyga producent (`refit_calibration_engine`); każda ścieżka loguje
        # JAWNIE stan — zero cichego swallow (doktryna, filar III).
        if not dry_run:
            base_root = Path(getattr(eng, "base_dir", None) or resolve_atlas_data_root())
            if eng is not None and hasattr(eng, "sleep_recommended"):
                eng.sleep_recommended = False
            gs_post = getattr(eng, "graph", None) or self.graph
            if gs_post is not None and hasattr(gs_post, "compute_topology_distance_matrix"):
                post_topo = gs_post.compute_topology_distance_matrix(32)
                if getattr(post_topo, "size", 0) > 0:
                    self._prev_topology_matrix = post_topo
            _cal_eng = (
                getattr(daemon_ref, "calibration_engine", None)
                or getattr(getattr(eng, "prefetch_engine", None), "calibration_engine", None)
                or getattr(eng, "calibration_engine", None)
            )
            log_event(
                "server.controllers.sleep",
                "INFO",
                "[SLEEP:CALIB] przed refitem (pre): calibration_engine=%s — producent rozstrzyga "
                "min_samples/budget/bounds, artifact może zostać nietknięty.",
                "present" if _cal_eng is not None else "absent",
            )
            _truth_map = _external_truth_map(self.engine)
            if not _truth_map:
                self._calib_refit_res = {"status": "noop_no_external_ground_truth", "action": "noop", "n_samples": 0}
                log_event(
                    "server.controllers.sleep", "INFO",
                    "[SLEEP:CALIB] noop_no_external_ground_truth — echo-free; calibration artifact untouched.",
                )
            elif get_calibration_source() is None:
                self._calib_refit_res = {
                    "status": "failed", "action": "noop", "n_samples": 0, "error": "no_calibration_source_bound",
                }
                log_event(
                    "server.controllers.sleep", "WARNING",
                    "[SLEEP:CALIB] no CalibrationSource bound — refit skipped, calibration artifact untouched.",
                )
            else:
                cal_kwargs: dict[str, Any] = {
                    "artifact_path": base_root / "calibration_artifact.json",
                    "metrics_path": str(base_root / "telemetry"),
                }
                if min_calib_samples is not None and int(min_calib_samples) > 0:
                    cal_kwargs["min_samples"] = int(min_calib_samples)
                    cal_kwargs["min_typed_samples"] = min(20, int(min_calib_samples))
                try:
                    # R5-4 T1: explicit truth map through the scoped Ring 4 context + a dedicated
                    # refit lock, offloaded to a worker — the global CalibrationSource slot is
                    # never swapped, so a concurrent recall/refit always sees one coherent source.
                    with calibration_truth_scope(_truth_map):
                        self._calib_refit_res = await asyncio.to_thread(
                            _run_sleep_calibration_refit, _cal_eng, cal_kwargs
                        )
                except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError, inspect.SignatureError) as cal_exc:
                    self._calib_refit_res = {"status": "failed", "action": "noop", "error": repr(cal_exc)}
                    log_event(
                        "server.controllers.sleep",
                        "WARNING",
                        "[SLEEP:CALIB] refit hook failed: %r — state: artifact untouched, calibration_engine=%s, prefetch gate na defaultach.",
                        cal_exc,
                        "present" if _cal_eng is not None else "absent",
                    )
                if self._calib_refit_res.get("status") != "failed":
                    _cal_res = self._calib_refit_res
                    log_event(
                        "server.controllers.sleep",
                        "WARNING" if str(_cal_res.get("status") or "").startswith(("rejected", "failed")) else "INFO",
                        "[SLEEP:CALIB] refit %s (post: action=%s, n_samples=%s, published_types=%s, %.1fms)",
                        _cal_res.get("status"),
                        _cal_res.get("action"),
                        _cal_res.get("n_samples"),
                        _cal_res.get("published_types"),
                        float(_cal_res.get("elapsed_ms") or 0.0),
                    )
                    if str(_cal_res.get("status") or "") == "committed" and _cal_eng is not None:
                        if eng is not None:
                            if getattr(eng, "calibration_engine", None) is None:
                                eng.calibration_engine = _cal_eng
                            pe_eng = getattr(eng, "prefetch_engine", None)
                            if pe_eng is not None and getattr(pe_eng, "calibration_engine", None) is None:
                                pe_eng.calibration_engine = _cal_eng
                        if daemon_ref is not None and getattr(daemon_ref, "calibration_engine", None) is None:
                            daemon_ref.calibration_engine = _cal_eng
        if not dry_run:
            # V365: sen jest ostatnim punktem zapisu cyklu — swiezy cognitive_control_state.zst
            # (regime/cykle/PID/frontier) musi isc razem z reszta checkpointu.
            daemon_ref = self._daemon
            eng_cog = self.engine or getattr(daemon_ref, "engine", None)
            # V366 (R5-4 T1): idempotent no-op NREM still completes an RPC sleep cycle whose
            # `ops_sleep` telemetry row was emitted; non-noop runs were already incremented in sleep_pipeline.
            if eng_cog is not None and getattr(stats, "status", "") == "idempotent_noop" and hasattr(eng_cog, "sleep_cycles_completed"):
                eng_cog.sleep_cycles_completed = int(getattr(eng_cog, "sleep_cycles_completed", 0) or 0) + 1
                eng_cog.last_sleep_ts = time.time()
            if eng_cog is not None and hasattr(eng_cog, "persist_cognitive_control_state"):
                try:
                    await asyncio.to_thread(eng_cog.persist_cognitive_control_state)
                except (RuntimeError, OSError, ValueError, KeyError, AttributeError) as cog_exc:
                    log_event("server.controllers.sleep", "WARNING", "[SLEEP:CKPT] cognitive control state persist failed: %s", cog_exc)
        stiefel_proj = get_stiefel_projector()
        c_res = causal_res or {}
        anchor_res = self._last_anchor_res
        sops_summary = self._last_sops_summary
        baked_items = list(baked_results.procedures)
        baked_wire = [procedural_bake_receipt_to_wire(r) for r in baked_items]
        sops_newly_baked = int(sops_summary.get("sops_newly_baked", int(baked_results.baked_count)))
        sops_total_active = int(sops_summary.get("sops_total_active", len(baked_items)))
        mnem_r5 = {"status": "dry_run", "consolidated": 0, "elapsed_ms": 0.0}
        if not dry_run:
            mnem_db = _sleep_mnemosyne_db_path(self.engine)
            if mnem_db is None:
                # Isolated hub without its own mnemosyne.db: never fall back to the prod store.
                mnem_r5 = {"status": "absent_isolated_hub", "consolidated": 0, "elapsed_ms": 0.0}
            else:
                mnem_r5 = await asyncio.to_thread(run_mnemosyne_r5_consolidation, mnem_db)
        intro_map: dict[str, Any] = dict(self._last_introspection_res or {})
        gmm_map = intro_map.get("gmm_regime_thresholds") or {}
        details: dict[str, Any] = {
            "dry_run": bool(dry_run), "baked_sops_count": len(baked_items), "baked_sops": baked_wire,
            "sops_newly_baked": sops_newly_baked, "sops_total_active": sops_total_active,
            "notears_edges_discovered": int(c_res.get("notears_edges_discovered", 0)), "notears_samples": int(c_res.get("notears_samples", 0)),
            "notears_status": str(c_res.get("notears_status", "unknown")),
            "notears_weight_frobenius_norm": float(c_res.get("notears_weight_frobenius_norm", 0.0)),
            "notears_acyclicity_h": float(c_res.get("notears_acyclicity_h", 0.0)),
            "notears_eff_tau_w": float((c_res.get("notears_diag") or {}).get("eff_tau_w", 0.0) or 0.0),
            "latent_confounders_cnt": int((c_res.get("notears_diag") or {}).get("confounders_detected", 0) or 0),
            "gmm_k_selected": int(gmm_map.get("best_k", 0) or 0), "gmm_thresh_low": float(gmm_map.get("low_threshold", 0.0) or 0.0),
            "gmm_thresh_high": float(gmm_map.get("high_threshold", 0.0) or 0.0),
            "mnemosyne_r5_consolidated": int(mnem_r5.get("consolidated", 0) or 0), "mnemosyne_r5_ms": float(mnem_r5.get("elapsed_ms", 0.0) or 0.0),
            "watermark": int(new_watermark), "watermark_advance_status": watermark_advance_status,
            "trajectories_considered": len(new_trajs), "anneal": anneal_info,
            "anneal_iterations": int((anneal_info or {}).get("iterations", 0) or 0), "anneal_converged": bool((anneal_info or {}).get("converged", False)),
            "mala_acceptance_rate": float((anneal_info or {}).get("mala_acceptance_rate", 0.0) or 0.0),
            "mala_step_size": float((anneal_info or {}).get("mala_step_size", 0.0) or 0.0),
            "stiefel_evr_gain": float(stiefel_proj.last_evr_gain), "stiefel_orthogonality_error": float(stiefel_proj.last_orthogonality_error),
            "stiefel_adaptation_count": int(stiefel_proj.adaptation_count), "introspection": intro_map,
            "calibration": _format_sleep_calibration_payload(self._calib_refit_res),
            "spans_ms": dict(tracker.spans_ms) if (tracker is not None and hasattr(tracker, "spans_ms")) else {},
            "stale_derivations_flagged": stale_derivations_flagged,
            **{k: float(anchor_res[k]) for k in ("coh_l0_l1_before", "coh_l0_l1_after", "coh_l1_l2_before", "coh_l1_l2_after") if k in anchor_res},
            **({"anchor_iterations_used": int(anchor_res["anchor_iterations_used"])} if "anchor_iterations_used" in anchor_res else {}),
        }
        receipt = SleepCycleReceipt(
            status="ok",
            coherence_before=float(anchor_res.get("coh_l0_l1_before", 0.0) or 0.0),
            coherence_after=float(anchor_res.get("coh_l0_l1_after", 0.0) or 0.0),
            mala_energy_delta=float((anneal_info or {}).get("mala_energy_delta", 0.0) or 0.0),
            notears_edges=int(c_res.get("notears_edges_discovered", 0)),
            mdl_bits_saved=float(getattr(stats, "mdl_bits_saved", 0.0) or 0.0),
            mdl_schemas_baked=int(stats.mdl_schemas_baked or 0),
            mdl_episodes_compressed=int(getattr(stats, "mdl_episodes_compressed", 0) or 0),
            sops_baked=len(baked_items),
            consolidated_records=max(int(getattr(stats, "consolidated_records", 0) or 0), int(facts_superseded or 0)),
            records_analyzed=int(getattr(stats, "records_analyzed", 0) or 0),
            pruned_stale_facts=int(getattr(stats, "pruned_stale_facts", 0) or 0),
            compacted_episodes=int(getattr(stats, "compacted_episodes", 0) or 0),
            orphaned_nodes_gc=int(getattr(stats, "orphaned_nodes_gc", 0) or 0),
            facts_superseded=int(facts_superseded or 0),
            baked_procedures=len(baked_items),
            duration_ms=float(getattr(stats, "duration_ms", 0.0) or 0.0),
            details=details,
        )
        flush_metrics_ring(telemetry_dir=_sleep_telemetry_dir(self.engine))
        return sleep_receipt_to_wire(receipt)

    @staticmethod
    def _compute_sleep_window_stamp(eng: Any) -> tuple[int, int, int]:
        """O(1) deterministic stamp of (traj_watermark, audit_rows, active_kv_count)."""
        cur_traj_wm = int(trajectory_buffer_step_watermark(getattr(eng, "trajectory_buffer", None)))
        kv = getattr(eng, "kv", None)
        audit_rows = int(kv.count_audit_log_rows_sync()) if (kv is not None and callable(getattr(kv, "count_audit_log_rows_sync", None))) else 0
        kv_cnt = int(kv.count_sync()) if (kv is not None and callable(getattr(kv, "count_sync", None))) else 0
        return (cur_traj_wm, audit_rows, kv_cnt)

    def _build_noop_early_exit_payload(self, eng: Any, trigger_source: str, t_start: float) -> dict[str, Any]:
        """Lightweight early-exit sleep completion when KV & trajectories are unchanged since last sleep."""
        elapsed_ms = max(0.05, (time.perf_counter() - t_start) * 1000.0)
        cur_traj_wm = int(trajectory_buffer_step_watermark(getattr(eng, "trajectory_buffer", None)))
        if eng is not None and hasattr(eng, "sleep_cycles_completed"):
            eng.sleep_cycles_completed = int(getattr(eng, "sleep_cycles_completed", 0) or 0) + 1
            eng.last_sleep_ts = time.time()
        self._last_sleep_timestamp = time.time()
        stats = SleepCycleReceipt(status="idempotent_noop", duration_ms=elapsed_ms)
        self._log_sleep_artifacts(
            stats, ProceduralBakeReceipt(status="noop"), {"status": "skipped", "iterations": 0, "converged": True}, tracker=None,
            causal_res={"notears_status": "noop_unchanged_window", "notears_edges_discovered": 0, "notears_samples": 0},
        )
        log_event("server.controllers.sleep", "INFO", "[SLEEP:NOOP] unchanged_window early-exit (trigger=%s, %.2fms)", trigger_source, elapsed_ms)
        return sleep_receipt_to_wire(SleepCycleReceipt(
            status="ok", duration_ms=elapsed_ms,
            details={
                "sleep_mode": "noop_early_exit", "dry_run": False, "stale_derivations_flagged": 0,
                "baked_sops_count": 0, "baked_sops": [], "sops_newly_baked": 0, "sops_total_active": 0,
                "notears_edges_discovered": 0, "notears_samples": 0, "notears_status": "noop_unchanged_window",
                "notears_weight_frobenius_norm": 0.0, "notears_acyclicity_h": 0.0, "notears_eff_tau_w": 0.0,
                "latent_confounders_cnt": 0, "watermark": cur_traj_wm, "watermark_advance_status": "unchanged",
                "trajectories_considered": 0, "anneal": {"status": "skipped"}, "anneal_iterations": 0,
                "anneal_converged": True, "spans_ms": {"noop_early_exit": round(elapsed_ms, 3)},
            },
        ))

    async def _handle_trigger_sleep_consolidation(self, params: dict[str, Any]) -> dict[str, Any]:
        """Manually or autonomically triggers L3 sleep cycle consolidation and SOP skill compilation."""
        t_sleep_entry = time.perf_counter()
        if self._is_sleeping:
            return {"status": "busy", "reason": "busy_sleep_in_progress", "consolidated_records": None, "baked_sops_count": 0}
        self._is_sleeping = True
        trigger_source = str(params.get("trigger_source") or "rpc_session_end")
        self._current_trigger_source = trigger_source
        raw_sid = str((params or {}).get("session_id") or "").strip()
        cur_ctx = current_request_context()
        eff_sid = raw_sid or (cur_ctx.session_id if (cur_ctx.session_id and cur_ctx.session_id != "boot") else "hermes_default")
        ctx_scope = (
            request_context_scope(session_id=eff_sid)
            if cur_ctx.cid in ("", "00000000")
            else (request_context_scope(session_id=eff_sid, cid=cur_ctx.cid) if eff_sid != cur_ctx.session_id else nullcontext())
        )
        with ctx_scope:
            try:
                log_event("server.controllers.sleep", "INFO", "[SLEEP:AUTONOMOUS] trigger_source=%s reentrancy_lock=acquired writes_since_sleep=%d", trigger_source, int(self._writes_since_sleep))
                eng = self.engine
                if eng is None or getattr(eng, "auditor", None) is None:
                    return {"status": "error", "reason": "no_engine_auditor", "consolidated_records": None, "baked_sops_count": 0}
                dry_run = bool(params.get("dry_run", False))
                force_full = bool(params.get("force", False) or params.get("force_full", False))
                if not dry_run and not force_full and self._last_sleep_window_stamp is not None and int(self._writes_since_sleep) == 0:
                    kv_chk = getattr(eng, "kv", None)
                    pend_intents = int(kv_chk.count_pending_intents_sync()) if (kv_chk is not None and callable(getattr(kv_chk, "count_pending_intents_sync", None))) else 0
                    sw_chk = self.shadow_worker or getattr(eng, "shadow_worker", None)
                    sw_pending = int(getattr(sw_chk, "pending_count", 0) or 0) if sw_chk is not None else 0
                    if pend_intents == 0 and sw_pending == 0 and self._compute_sleep_window_stamp(eng) == self._last_sleep_window_stamp:
                        return self._build_noop_early_exit_payload(eng, trigger_source, t_sleep_entry)
                skills_dir = params.get("skills_dir") or (_sleep_hermes_home(eng) / "skills" / "baked-skills")
                ttt_layer = (
                    getattr(eng, "ttt", None)
                    or getattr(eng, "ttt_layer", None)
                    or getattr(eng, "l0_ttt", None)
                    or self.ttt_layer
                )
                latent_buffer = (
                    getattr(eng, "latent", None)
                    or getattr(eng, "latent_buffer", None)
                    or self.latent_buffer
                )
                tracker = PhaseSpanTracker()
                if not dry_run:
                    with tracker.span("introspection"):
                        base_root = Path(getattr(eng, "base_dir", None) or resolve_atlas_data_root())
                        lh = CognitiveLakehouse(base_dir=base_root)
                        act_s = getattr(eng, "active_sensing", None) or self.active_sensing
                        gs = getattr(eng, "graph", None) or self.graph
                        curr_topo = (
                            gs.compute_topology_distance_matrix(32)
                            if gs is not None and hasattr(gs, "compute_topology_distance_matrix")
                            else None
                        )
                        self._last_introspection_res = await asyncio.to_thread(
                            run_self_introspective_sleep_gate,
                            lh,
                            eng,
                            act_s,
                            pid=os.getpid(),
                            prev_topology_matrix=self._prev_topology_matrix,
                            curr_topology_matrix=curr_topo,
                        )
                        if curr_topo is not None and getattr(curr_topo, "size", 0) > 0:
                            self._prev_topology_matrix = curr_topo
                        cur_traj_wm = trajectory_buffer_step_watermark(getattr(eng, "trajectory_buffer", None))
                        intro_sig = (int(cur_traj_wm), int(self._writes_since_sleep))
                        if self._last_introspection_sig != intro_sig and "replay_top_k" in self._last_introspection_res:
                            params = dict(params)
                            params.setdefault("dream_top_k", self._last_introspection_res["replay_top_k"])
                            params.setdefault("mala_temp_scale", self._last_introspection_res["mala_temp_scale"])
                        self._last_introspection_sig = intro_sig
                # Phase 1: NREM Shadow Drain & Declarative Consolidation
                with tracker.span("nrem"):
                    stats = await self._phase_nrem_shadow_and_declarative(params, dry_run)
                await asyncio.sleep(0)
                # Phase 2: REM-1 Thermodynamic MALA Anneal
                with tracker.span("rem1"):
                    anneal_info = await self._phase_rem1_epistemic_regrounding(stats, params, dry_run)
                await asyncio.sleep(0)
                # Phase 3 & 4: REM-2 Procedural SOP Distillation & Isolated NOTEARS Span (`rem2`)
                baked_results, new_trajs, new_watermark, watermark_advance_status = await self._phase_rem2_procedural_and_weight_bake(
                    params, dry_run, skills_dir, ttt_layer, latent_buffer, tracker=tracker
                )
                await asyncio.sleep(0)
                with tracker.span("orphan_gc"):
                    stale_derivations_flagged, facts_superseded = await self._phase_orphan_and_salience_gc(
                        ttt_layer, latent_buffer, stats, new_trajs, new_watermark, baked_results
                    )
                await asyncio.sleep(0)
                # Phase 5: Finalize Checkpoints, Parquet Sync & Response — the wal span lives
                # ONLY inside the finalize (one span per cycle, never nested).
                payload_out = await self._phase_finalize_sleep_checkpoint(
                    stats, baked_results, anneal_info, new_watermark, watermark_advance_status,
                    new_trajs, dry_run, stale_derivations_flagged, facts_superseded, tracker=tracker,
                    causal_res=self._last_sleep_causal_res,
                    min_calib_samples=(int(params["min_calib_samples"]) if params.get("min_calib_samples") is not None else None),
                )
                if not dry_run and payload_out.get("status") == "ok":
                    self._writes_since_sleep = 0
                    self._last_sleep_window_stamp = self._compute_sleep_window_stamp(eng)
                return payload_out
            finally:
                self._is_sleeping = False

    async def _handle_session_end(self, params: dict[str, Any]) -> dict[str, Any]:
        """Handles session end notification from Hermes agent provider."""
        raw_sid = str((params or {}).get("session_id") or "").strip()
        cur_ctx = current_request_context()
        if raw_sid:
            session_id = raw_sid
        elif cur_ctx.session_id and cur_ctx.session_id != "boot":
            session_id = cur_ctx.session_id
        else:
            session_id = "hermes_default"
        if cur_ctx.cid in ("", "00000000"):
            ctx_scope = request_context_scope(session_id=session_id)
        elif session_id != cur_ctx.session_id:
            ctx_scope = request_context_scope(session_id=session_id, cid=cur_ctx.cid)
        else:
            ctx_scope = nullcontext()
        with ctx_scope:
            turn_count = int(params.get("turn_count") or 0)
            trigger_sleep = bool(params.get("trigger_sleep", True))
            if not trigger_sleep:
                return {"status": "noop", "reason": "sleep_not_triggered", "session_id": session_id, "turn_count": turn_count, "consolidated_records": 0, "facts_superseded": 0, "pruned_stale_facts": 0}

            res = await self._handle_trigger_sleep_consolidation({**(params or {}), "trigger_source": "rpc_session_end"})
            if not res:
                return {"status": "error", "reason": "invalid_sleep_result", "session_id": session_id, "turn_count": turn_count, "consolidated_records": None, "facts_superseded": 0, "pruned_stale_facts": 0}

            res_status = str(res.get("status") or "")
            res_reason = str(res.get("reason") or res_status or "unknown")
            raw_consolidated = res.get("consolidated_records")
            raw_pruned = res.get("pruned_stale_facts")
            raw_superseded = res.get("facts_superseded")
            pruned = int(raw_pruned) if raw_pruned is not None else 0
            facts_sup = int(raw_superseded) if raw_superseded is not None else 0

            if res_status in ("busy", "busy_sleep_in_progress") or res_reason == "busy_sleep_in_progress":
                return {"status": "busy", "reason": res_reason if res_reason != "unknown" else "busy_sleep_in_progress", "session_id": session_id, "turn_count": turn_count, "consolidated_records": None, "facts_superseded": facts_sup, "pruned_stale_facts": pruned}

            if (res_status in ("error", "no_engine_auditor") or res_reason == "no_engine_auditor" or res.get("error") is not None or raw_consolidated is None):
                err_out: dict[str, Any] = {"status": "error", "reason": str(res.get("reason") or res.get("error") or res_status or "sleep_error"), "session_id": session_id, "turn_count": turn_count, "consolidated_records": None, "facts_superseded": facts_sup, "pruned_stale_facts": pruned}
                if res.get("error") is not None:
                    err_out["error"] = res["error"]
                if res.get("error_code") is not None:
                    err_out["error_code"] = res["error_code"]
                if res.get("transport_reason") is not None:
                    err_out["transport_reason"] = res["transport_reason"]
                return err_out

            consolidated = int(raw_consolidated)
            return {
                "status": "ok",
                "reason": res_reason,
                "session_id": session_id,
                "turn_count": turn_count,
                "consolidated_records": consolidated,
                "facts_superseded": facts_sup,
                "pruned_stale_facts": pruned,
            }

    async def _await_read_quiescence(self) -> None:
        """V362-T2: bounded czekiwanie na okno bez aktywnych odczytów przed autonomicznym snem.

        Bramka NIE gwiezdzi legalnego snu: czekamy co najwyżej READ_QUIESCENCE_MAX_WAIT_S
        i wtedy odpalamy konsolidację mimo ruchu odczytowego (sen tła ma gwarancję wykonań).
        """
        deadline = time.monotonic() + READ_QUIESCENCE_MAX_WAIT_S
        # Minimalne wyciszenie po wake: recall po kwocie zapisów (25 remember) wjeżdża
        # tuż po evencie — dajemy mu czas się zakończyć zanim sen zabierze event loop.
        await asyncio.sleep(READ_QUIESCENCE_GRACE_S)
        while not reads_quiet(READ_QUIESCENCE_GRACE_S):
            if time.monotonic() >= deadline:
                log_event(
                    "server.controllers.sleep", "DEBUG",
                    "[SLEEP:AUTONOMOUS] read-quiescence cap %.1fs reached; proceeding with sleep",
                    READ_QUIESCENCE_MAX_WAIT_S,
                )
                return
            await asyncio.sleep(READ_QUIESCENCE_POLL_S)

    async def _maybe_run_autonomous_sleep(self) -> dict[str, Any]:
        """V328-E: pojedyncza ewaluacja wyzwalacza autonomicznego snu.

        Re-entrancy: blokada przez self._is_sleeping (ustawiane w
        _handle_trigger_sleep_consolidation przed pierwszym await). Pusty stan
        (dirty_writes=0, brak mutacji) nigdy nie wyzwala snu (kontrakt V319).
        """
        if self._is_sleeping:
            return {"status": "busy_sleep_in_progress", "trigger_source": "none"}
        now = time.time()
        seconds_since_sleep = float(now - float(self._last_sleep_timestamp))
        dirty_writes = int(self._writes_since_sleep)
        mutational_state = dirty_writes > 0
        if not should_run_autonomous_sleep(seconds_since_sleep, dirty_writes, mutational_state):
            return {"status": "not_triggered", "trigger_source": "none"}
        trigger_source = autonomous_sleep_trigger_source(
            seconds_since_sleep, dirty_writes, mutational_state
        )
        log_event(
            "server.controllers.sleep",
            "INFO",
            "[SLEEP:AUTONOMOUS] trigger_source=%s dirty_writes=%d idle_s=%.1f",
            trigger_source,
            dirty_writes,
            seconds_since_sleep,
        )
        return await self._handle_trigger_sleep_consolidation({"trigger_source": trigger_source})

    async def _autonomous_sleep_watcher(self) -> None:
        """V328-E: autonomiczna pętla tła — co AUTONOMOUS_SLEEP_POLL_INTERVAL_S ewaluuje wyzwalacz snu."""
        poll_s = float(
            os.getenv("ATLAS_AUTONOMOUS_SLEEP_POLL_S") or AUTONOMOUS_SLEEP_POLL_INTERVAL_S
        )
        wake_ev = asyncio.Event()
        self._autonomous_wake_event = wake_ev
        with request_context_scope(session_id="sleep_watcher"):
            log_event("server.controllers.sleep", "INFO", "[SLEEP:AUTONOMOUS] watcher started poll_s=%.1f", poll_s)
        while True:
            try:
                if not should_run_autonomous_sleep(
                    time.time() - float(self._last_sleep_timestamp),
                    int(self._writes_since_sleep),
                    int(self._writes_since_sleep) > 0,
                ):
                    try:
                        await asyncio.wait_for(wake_ev.wait(), timeout=max(5.0, poll_s))
                    except asyncio.TimeoutError:
                        with request_context_scope(session_id="sleep_watcher"):
                            log_event("server.controllers.sleep", "DEBUG", "[SLEEP:AUTONOMOUS] poll interval wakeup")
                wake_ev.clear()
                # V362-T2: quiescence-gate — bounded oczekiwanie na okno ciche od odczytów,
                # zanim sen tła zabierze event loop pod synchroniczną konsolidację.
                with request_context_scope(session_id="sleep_watcher"):
                    await self._await_read_quiescence()
                    await self._maybe_run_autonomous_sleep()
            except asyncio.CancelledError:
                raise
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError) as exc:
                with request_context_scope(session_id="sleep_watcher"):
                    log_event(
                        "server.controllers.sleep",
                        "ERROR",
                        "autonomous sleep watcher failure: %s",
                        exc,
                    )

    async def _handle_telemetry_flush(self, params: dict[str, Any]) -> dict[str, Any]:
        """Flushes in-memory UnifiedArrowRing batches into Arrow IPC WAL."""
        del params
        flushed = flush_metrics_ring()
        return {"status": "ok", "flushed": int(flushed or 0)}

    async def _handle_telemetry_report(self, params: dict[str, Any]) -> dict[str, Any]:
        """V243 (F-100 / A4): Return full live Cognitive Cockpit & DuckDB per-event telemetry report.

        R5-4 T1: identity (socket / serving / graph client / engine) is resolved FROM THE DAEMON.
        The standalone controller's uninitialized defaults used to publish `serving=False`, an
        empty `socket` and a zeroed `cognitive_state` over UDS.
        """
        daemon = self._daemon
        engine = self.engine or getattr(daemon, "engine", None)
        base_root = Path(
            getattr(engine, "base_dir", None)
            or getattr(daemon, "base_dir", None)
            or resolve_atlas_data_root()
        )
        flush_metrics_ring(telemetry_dir=base_root / "telemetry")
        metrics = aggregate_metrics()
        stats: dict[str, Any] = {}
        get_fn = self._handle_get_stats or self.get_stats or getattr(daemon, "_handle_get_stats", None)
        if not callable(get_fn):
            get_fn = (getattr(daemon, "_handlers", None) or {}).get("get_stats")
        if callable(get_fn):
            try:
                try:
                    res = get_fn({})
                except TypeError as arity_exc:
                    log_event("server.controllers.sleep", "DEBUG", "get_stats zero-arity fallback: %s", arity_exc)
                    res = get_fn()
                res_dict = (await res) if inspect.isawaitable(res) else res
                if hasattr(res_dict, "items"):
                    stats = res_dict
            except (TypeError, ValueError, KeyError, RuntimeError, OSError, AttributeError) as exc:
                log_event("server.controllers.sleep", "DEBUG", "get_stats telemetry snapshot fallback: %s", exc)
                stats = {}

        exec_summary = format_executive_telemetry_summary(stats, metrics)
        l0_stats = stats.get("layer_0_dynamic_ttt", {})
        l1_stats = stats.get("layer_1_working_jepa_hot", {})
        causal = getattr(engine, "causal_engine", None) or self.causal_engine
        cpof_sev = float(getattr(causal, "_last_cpof_max_severity", 0.0) or 0.0) if causal else 0.0

        cog_state = {
            "free_energy_F": float(stats.get("free_energy_F", 0.0) or 0.0),
            "epistemic_regime": str(stats.get("epistemic_regime", "CRYSTALLIZED")),
            "ttt_step_energy_ewma": float(l0_stats.get("ttt_step_energy", 0.0) or 0.0),
            "jepa_effective_rank": float(l1_stats.get("jepa_effective_rank", 0.0) or 0.0),
            "jepa_vicreg_loss": float(l1_stats.get("jepa_vicreg_loss", 0.0) or getattr(getattr(engine, "latent", None), "last_vicreg_loss", 0.0) or 0.0),
            "cpof_severity": cpof_sev,
        }

        graph_client = self.graph_client if self.graph_client is not None else getattr(daemon, "graph_client", None)
        orchestrator = self.orchestrator if self.orchestrator is not None else getattr(daemon, "orchestrator", None)
        active_sensing = self.active_sensing if self.active_sensing is not None else getattr(daemon, "active_sensing", None)
        serving_flag = getattr(daemon, "_serving", None)
        serving = bool(serving_flag) if serving_flag is not None else bool(self._serving)
        socket_path = getattr(daemon, "socket_path", None) or self.socket_path
        flags = {
            "has_graph_client": graph_client is not None,
            "has_latent_buffer": self.latent_buffer is not None,
            "has_orchestrator": orchestrator is not None,
            "has_causal_engine": self.causal_engine is not None,
            "has_active_sensing": active_sensing is not None,
        }
        return {"status": "ok", "pid": os.getpid(), "socket": str(socket_path), "serving": serving, "executive_summary": exec_summary, "per_event_quantiles": metrics.get("per_event_quantiles", {}), "waterfall_spans": metrics.get("waterfall_spans", {}), "cognitive_state": cog_state, "homeostasis": get_cognitive_homeostasis_metrics(), "windows": metrics.get("windows", {}), **flags}

    async def _handle_procedural_status(self, params: dict[str, Any]) -> dict[str, Any]:
        """Returns deep real-time status of L3 Procedural Engine and Reversible Monad."""
        engine = self.engine
        sops_cnt, sops_list = 0, []
        if engine and hasattr(engine, "kv") and engine.kv is not None:
            try:
                sops_cnt = engine.kv.count_prefix_keys_sync("sop:")
                sops_list = engine.kv.list_prefix_keys_sync("sop:", 50)
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                # V159 [REPORTED SWALLOW][hot-path] SOP count probe in sleep status; default 0.
                log_event("server.sleep", "DEBUG", "[SWALLOW:status-sops-count-failed] %r", exc, fields={"subsystem": "server.sleep", "error_type": type(exc).__name__, "error_repr": repr(exc)[:200], "swallow_decision": "hot_path_zero_sops"})
        traj_buf = getattr(engine, "trajectory_buffer", None)
        traj_count = len(getattr(traj_buf, "trajectories", [])) if traj_buf else 0
        auditor = getattr(engine, "auditor", None)
        decay = getattr(auditor, "decay_engine", None) if auditor else None
        ast_guard_active = hasattr(ASTSafetyScanner, "FORBIDDEN_CALLS")
        return {"status": "ok", "layer": "L3", "sops_count": sops_cnt, "sops": sops_list, "trajectories_buffered": traj_count, "saga_monad": "active" if auditor else "none", "decay_engine": "active" if decay else "none", "ast_safety_guard": "strict" if ast_guard_active else "none"}

