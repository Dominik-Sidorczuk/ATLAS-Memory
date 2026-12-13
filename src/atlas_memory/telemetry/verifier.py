"""Ring 4 (telemetry): Daemon Stats Payload & Read-Only 18-Module Boot Verification."""
from __future__ import annotations

import asyncio
import inspect
import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa

from atlas_memory.spec.constants import CONTROL_PLANE_PREFIXES, GRAPH_STATS_CACHE_TTL_SECONDS
from atlas_memory.spec.paths import is_strict_write_trap_enabled as write_trap_enforced
from atlas_memory.spec.paths import resolve_atlas_data_root
from atlas_memory.spec.protocols import get_arrow_ring, get_encoder_provider, get_telemetry_probes
from atlas_memory.spec.text import analyze_epistemic_text, is_contaminated_version_fact
from atlas_memory.spec.text import bilingual_stem as _bilingual_stem
from atlas_memory.telemetry.logging_sink import log_event
from atlas_memory.telemetry.pipeline import get_cognitive_homeostasis_metrics
from atlas_memory.telemetry.presentation import format_executive_telemetry_summary
from atlas_memory.telemetry.schemas import JSON_ENCODER, STATS_DICT_DECODER

GRAPH_ENGINE_BACKEND = "ladybug"
STATS_PAYLOAD_TTL_SECONDS: float = 2.0


def contains_tool_or_ouroboros_noise(text: str) -> bool:
    fn = get_telemetry_probes().get("contains_tool_or_ouroboros_noise")
    if callable(fn):
        return bool(fn(text))
    s = str(text or "")
    return "[TOOL_CALL]" in s or "[/TOOL_CALL]" in s


def normalize_upsert_key(k: str | None) -> str:
    if not k:
        return ""
    s = str(k).strip()
    return s[3:].strip() if s.startswith("kv:") else s


def resolve_encoder_backend(vector_store: Any = None) -> tuple[str, Any]:
    fn = get_telemetry_probes().get("resolve_encoder_backend") or get_encoder_provider().get("resolve_encoder_backend")
    if callable(fn):
        return fn(vector_store)
    return ("unknown", getattr(vector_store, "encoder", None))


def load_vector_backend(*args: Any, **kwargs: Any) -> Any:
    fn = get_telemetry_probes().get("load_vector_backend") or get_encoder_provider().get("load_vector_backend")
    if callable(fn):
        return fn(*args, **kwargs)
    return None


def get_hipporag_telemetry(graph_store: Any = None) -> dict[str, Any]:
    fn = get_telemetry_probes().get("get_hipporag_telemetry")
    if callable(fn):
        return fn(graph_store=graph_store)
    return {
        "hybrid_channels_log": "unbound",
        "seed_hit_ratio": 0.0,
        "ppr_backend": "unbound",
        "hipporag_error": None,
        "dual_node_coverage": 0.0,
    }


def get_stiefel_projector() -> Any:
    fn = get_telemetry_probes().get("get_stiefel_projector")
    if callable(fn):
        return fn()
    return None


@dataclass(slots=True)
class _VerifierState:
    cached_build_stamp: dict[str, str] | None = None
    graph_stats_cache: dict[int, tuple[dict[str, Any], float]] | None = None
    graph_stats_ts: float = 0.0
    stats_payload_bytes: bytes | None = None
    stats_payload_ts: float = 0.0
    stats_payload_key: tuple[int, float, int, int, int, bool] | None = None


_VERIFIER_STATE = _VerifierState()


def _vector_store_stats(daemon: Any, include_coverage: bool = False) -> dict[str, Any]:
    vector_store = getattr(daemon.engine, "vector_store", None) if getattr(daemon, "engine", None) is not None else None
    enc_backend, _ = resolve_encoder_backend(vector_store)
    pts_cnt: int | None = None
    err_note: str | None = None
    if vector_store is not None:
        if hasattr(vector_store, "index"):
            try:
                pts_cnt = len(vector_store.index)
            except (OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                log_event("server.telemetry", "DEBUG", "vector index len probe failed: %s", exc)
                err_note = f"{type(exc).__name__}: {exc}"[:120]
        elif hasattr(vector_store, "_records") and vector_store._records is not None:
            try:
                pts_cnt = len(vector_store._records)
            except (OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                log_event("server.telemetry", "DEBUG", "vector _records len probe failed: %s", exc)
                err_note = f"{type(exc).__name__}: {exc}"[:120]

    info: dict[str, Any] = {
        "collection": getattr(vector_store, "collection_name", None),
        "dimension": getattr(vector_store, "dimension", None),
        "encoder_backend": enc_backend,
        "points_count": pts_cnt,
    }
    if err_note:
        info["points_count_error"] = err_note
    if include_coverage and vector_store is not None:
        counter = getattr(vector_store, "count_indexed_kv_points_sync", None) or getattr(
            vector_store, "count_with_upsert_key_prefix_sync", None
        )
        if callable(counter):
            try:
                info["kv_indexed_points"] = int(counter())
            except (OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                log_event("server.telemetry", "DEBUG", "kv_indexed_points probe failed: %s", exc)
                info["kv_indexed_points_error"] = f"{type(exc).__name__}: {exc}"[:120]
    return info


def _graph_stats_sync(daemon: Any) -> dict[str, Any]:
    now = time.monotonic()
    # V353: the TTL cache is keyed by daemon identity. One global slot let a second daemon
    # in the same process inherit the first daemon's graph counters (verification cross-talk).
    cache = _VERIFIER_STATE.graph_stats_cache
    if cache and (now - _VERIFIER_STATE.graph_stats_ts < GRAPH_STATS_CACHE_TTL_SECONDS):
        hit = cache.get(id(daemon))
        if hit is not None:
            return dict(hit[0])

    graph = getattr(daemon, "graph_client", None)
    if graph is None:
        return {
            "ram_nodes": None,
            "ram_edges": None,
            "ladybug_nodes": None,
            "ladybug_edges": None,
            "ladybug_available": False,
            "graph_engine_backend": GRAPH_ENGINE_BACKEND,
            "in_memory_topology_engine": "rustworkx",
        }
    if hasattr(graph, "get_stats_sync"):
        res = graph.get_stats_sync()
        _VERIFIER_STATE.graph_stats_cache = {**(cache or {}), id(daemon): (dict(res), now)}
        _VERIFIER_STATE.graph_stats_ts = now
        return res

    stats: dict[str, Any] = {
        "ram_nodes": None,
        "ram_edges": None,
        "ladybug_nodes": None,
        "ladybug_edges": None,
        "ladybug_available": False,
        "graph_engine_backend": GRAPH_ENGINE_BACKEND,
        "in_memory_topology_engine": "rustworkx",
    }
    nx_graph = getattr(graph, "nx_graph", None)
    if nx_graph is not None:
        try:
            stats["ram_nodes"] = int(nx_graph.number_of_nodes())
            stats["ram_edges"] = int(nx_graph.number_of_edges())
        except (OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            log_event("server.telemetry", "DEBUG", "graph stats (RAM) unavailable: %s", exc)
    return stats


async def _graph_stats(daemon: Any) -> dict[str, Any]:
    graph = getattr(daemon, "graph_client", None)
    if graph is None:
        return _graph_stats_sync(daemon)
    if hasattr(graph, "get_stats") and inspect.iscoroutinefunction(graph.get_stats):
        return await graph.get_stats()
    if hasattr(graph, "get_stats_sync"):
        return await asyncio.to_thread(graph.get_stats_sync)
    return await asyncio.to_thread(_graph_stats_sync, daemon)


def _git_ref_sha(repo_dir: Path) -> dict[str, str]:
    git = repo_dir / ".git"
    try:
        if git.is_file():
            raw = git.read_text(encoding="utf-8").split(":", 1)[1].strip()
            git = (repo_dir / raw).resolve()
            if not git.exists():
                git = Path(raw)
        head = (git / "HEAD").read_text(encoding="utf-8").strip()
        if head.startswith("ref:"):
            ref = head.split("ref:", 1)[1].strip()
            ref_file = git / ref
            if ref_file.exists():
                sha = ref_file.read_text(encoding="utf-8").strip()
            else:
                sha = ""
                for line in (git / "packed-refs").read_text(encoding="utf-8").splitlines():
                    if line.strip().endswith(" " + ref):
                        sha = line.split()[0]
                        break
            branch = ref.split("/")[-1]
        else:
            sha, branch = head, "HEAD(detached)"
        return {"commit": sha[:8], "branch": branch} if sha else {"branch": branch}
    except (OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as git_err:
        log_event("server.telemetry", "DEBUG", "Failed reading git stamp: %s", git_err)
        return {}


def _daemon_build_stamp() -> dict[str, str]:
    if _VERIFIER_STATE.cached_build_stamp is not None:
        return dict(_VERIFIER_STATE.cached_build_stamp)
    stamp: dict[str, str] = {"version": "unknown", "commit": "unknown", "branch": "unknown"}
    try:
        pyproj = Path(__file__).resolve().parents[3] / "pyproject.toml"
        for line in pyproj.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s.startswith("version"):
                stamp["version"] = s.split("=", 1)[1].strip().strip('"').strip("'")
                break
    except (OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as err:
        log_event("server.telemetry", "DEBUG", "Failed reading pyproject version: %s", err)
    git_res = _git_ref_sha(Path(__file__).resolve().parents[3])
    if git_res:
        stamp.update(git_res)
    _VERIFIER_STATE.cached_build_stamp = stamp
    return dict(stamp)


def clamp_rpc_limit(limit_val: Any, default: int = 15, min_val: int = 1, max_val: int = 100) -> int:
    try:
        val = int(limit_val)
    except (ValueError, TypeError):
        val = default
    return max(min_val, min(val, max_val))


def _kv_vector_divergence_probe(daemon: Any, kv_active_keys: list[str], vector_count: int | None) -> dict[str, Any]:
    kv_full_set = {str(k) for k in kv_active_keys}
    kv_filtered = [str(k) for k in kv_active_keys if not str(k).startswith(CONTROL_PLANE_PREFIXES)]
    control_plane_excluded = len(kv_active_keys) - len(kv_filtered)
    probe: dict[str, Any] = {
        "kv_active": len(kv_filtered),
        "control_plane_kv_excluded_cnt": control_plane_excluded,
        "vector_count": vector_count if vector_count is not None else 0,
        "kv_vector_divergence": 0,
        "kv_without_vector_cnt": 0,
        "raw_kv_without_vector_cnt": control_plane_excluded,
        "vector_without_kv_cnt": 0,
        "kv_without_vector_sample": [],
        "vector_without_kv_sample": [],
    }
    eng = getattr(daemon, "engine", None)
    vector_store = getattr(eng, "vector_store", None) if eng is not None else None
    list_keys = getattr(vector_store, "list_upsert_keys_sync", None)
    if list_keys is None:
        if vector_count is None:
            probe["vector_count"] = None
            probe["divergence_probe_note"] = "vector_store_unavailable"
            return probe
        probe["kv_vector_divergence"] = abs(len(kv_filtered) - int(vector_count))
        return probe
    try:
        vector_keys = {str(k) for k in list_keys() or []}
    except (OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
        log_event("server.telemetry", "WARNING", "[F13] vector key probe failed: %s", exc)
        probe["divergence_probe_note"] = f"vector_key_probe_failed: {type(exc).__name__}"
        probe["kv_vector_divergence"] = abs(len(kv_filtered) - int(vector_count or 0))
        return probe

    vnorm = {normalize_upsert_key(k) for k in vector_keys if k}
    kv_set = set(kv_filtered)
    missing = sorted(kv_set - vnorm)
    orphans = sorted(vnorm - kv_full_set)
    probe["kv_without_vector_cnt"] = len(missing)
    probe["raw_kv_without_vector_cnt"] = len(kv_full_set - vnorm)
    probe["vector_without_kv_cnt"] = len(orphans)
    probe["kv_without_vector_sample"] = missing[:25]
    probe["vector_without_kv_sample"] = orphans[:25]
    probe["kv_vector_divergence"] = abs(len(kv_filtered) - int(vector_count or 0)) + len(missing) + len(orphans)
    if probe["kv_vector_divergence"] != 0:
        probe["divergence_alert"] = (
            f"KV<->vector divergence={probe['kv_vector_divergence']} "
            f"(kv_active={len(kv_filtered)}, vector_count={vector_count}, "
            f"kv_without_vector={len(missing)}, vector_without_kv={len(orphans)})"
        )
    return probe


def _read_kv_counts_and_keys(daemon: Any) -> tuple[int, int, list[str], int]:
    """Reads KV counts via Ring 2 `VerifiedKVStore` protocol without any SQLite import in Ring 4."""
    eng = getattr(daemon, "engine", None)
    kv = getattr(eng, "kv", None) if eng is not None else None
    if kv is None:
        return 0, 0, [], 0
    kv_count = 0
    try:
        if hasattr(kv, "count_sync"):
            kv_count = int(kv.count_sync() or 0)
        elif hasattr(kv, "get_all_sync"):
            kv_count = len(kv.get_all_sync(paged=True, limit=10000))
    except (OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
        log_event("server.telemetry", "DEBUG", "kv_count telemetry probe failed: %s", exc)
    active_keys: list[str] = []
    has_active_list = False
    if hasattr(kv, "list_active_keys_sync"):
        try:
            active_keys = list(kv.list_active_keys_sync() or [])
            has_active_list = True
        except (OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            log_event("server.telemetry", "DEBUG", "list_active_keys_sync failed: %s", exc)
    kv_active = (
        len([k for k in active_keys if not str(k).startswith(CONTROL_PLANE_PREFIXES)])
        if has_active_list
        else kv_count
    )
    sops_count = 0
    if hasattr(kv, "count_prefix_keys_sync"):
        try:
            sops_count = int(kv.count_prefix_keys_sync("sop:") or 0)
        except (OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            log_event("server.telemetry", "DEBUG", "[SWALLOW:sops-count-failed] %r", exc)
    return kv_count, kv_active, active_keys, sops_count


async def _build_daemon_stats_payload_fresh(daemon: Any, params: dict[str, Any]) -> dict[str, Any]:
    """Builds clean `get_stats` JSON payload in O(1) without scanning DuckDB or metrics files."""
    eng = getattr(daemon, "engine", None)
    loop = asyncio.get_running_loop()
    read_exec = getattr(daemon, "_read_rpc_executor", None)

    kv_count, kv_active, kv_active_keys, sops_count = await asyncio.wait_for(
        loop.run_in_executor(read_exec, _read_kv_counts_and_keys, daemon),
        timeout=4.0,
    )

    tb = getattr(eng, "trajectory_buffer", None) if eng is not None else None
    trajectories_count = len(tb) if tb is not None else 0
    active_trajectories = len(tb.trajectories) if (tb is not None and hasattr(tb, "trajectories")) else 0

    ttt = getattr(eng, "ttt", None) if eng is not None else None
    # TTTLayer.__init__ (math/ttt.py:328-332) always initializes lifetime_step_count and
    # lifetime_energy; `step_count`/`total_energy` are read-only @property aliases of the
    # same counters, so the old nested fallback never fired - read the field directly.
    ttt_steps = ttt.lifetime_step_count if ttt is not None else 0
    # Boundary probe: partial test doubles may omit lifetime_energy (TTTLayer always has it).
    ttt_lifetime_energy = getattr(ttt, "lifetime_energy", 0.0) if ttt is not None else 0.0
    ttt_step_energy = getattr(ttt, "step_energy_ewma", 0.0) if ttt is not None else 0.0

    graph_stats = await _graph_stats(daemon)
    hippo_telemetry = get_hipporag_telemetry(graph_store=getattr(daemon, "graph_client", None))
    auditor = getattr(eng, "auditor", None) if eng is not None else None
    snap = eng.get_epistemic_telemetry_snapshot() if (eng and hasattr(eng, "get_epistemic_telemetry_snapshot")) else None
    free_energy_f = float(snap.free_energy_F) if snap else 0.0
    epistemic_regime = str(snap.epistemic_regime) if snap else "CRYSTALLIZED"

    loop_backend = "asyncio"
    try:
        cur_loop = asyncio.get_running_loop()
        if "uvloop" in cur_loop.__class__.__module__:
            loop_backend = "uvloop"
    except (RuntimeError, ValueError, AttributeError, OSError) as exc:
        log_event("server.telemetry", "DEBUG", "loop backend check fallback: %s", exc)

    def _vec_and_div_probe() -> tuple[dict[str, Any], dict[str, Any]]:
        v_stats = _vector_store_stats(daemon, include_coverage=bool(params.get("include_vector_coverage")))
        d_probe = _kv_vector_divergence_probe(daemon, kv_active_keys, v_stats.get("points_count"))
        return v_stats, d_probe

    vec_stats, divergence_probe = await asyncio.wait_for(
        loop.run_in_executor(read_exec, _vec_and_div_probe),
        timeout=4.0,
    )
    homeo = get_cognitive_homeostasis_metrics()
    stiefel_p = get_stiefel_projector()
    vec_backend_obj = load_vector_backend()
    sw = getattr(daemon, "shadow_worker", None)
    sw_ok = int(getattr(sw, "shadow_extractions_ok", 0) or 0) if sw is not None else 0
    sw_failed = int(getattr(sw, "shadow_extractions_failed", 0) or 0) if sw is not None else 0
    relex_adapter = getattr(sw, "_onnx_relex", None) if sw is not None else None
    onnx_relex_status = (
        relex_adapter.get_status()
        if relex_adapter is not None and hasattr(relex_adapter, "get_status")
        else {"ready": False, "backend": "unbound"}
    )
    hb = getattr(eng, "hot_buffer", None) if eng is not None else None
    lat = getattr(eng, "latent", None) if eng is not None else None

    l0_payload = {
        "ttt_steps": ttt_steps,
        "ttt_step_energy": ttt_step_energy,
        "ttt_lifetime_energy": ttt_lifetime_energy,
        "free_energy_F": free_energy_f,
        "epistemic_regime": epistemic_regime,
        "plasticity_norm": float(getattr(ttt, "effective_weights_norm", 0.0) if ttt is not None else 0.0),
    }
    _lat_hist = list(getattr(lat, "history", ()) or ()) if lat is not None else []
    _lpm = getattr(lat, "last_pulse_metrics", None) if lat is not None else None
    _history_len = len(_lat_hist) if _lat_hist else int((_lpm or {}).get("history_len", 0) or 0)
    l1_payload = {
        "trajectories_count": trajectories_count,
        "active_trajectories": active_trajectories,
        "hot_buffer_size": len(hb) if hb is not None else 0,
        "jepa_divergence": float(getattr(lat, "last_divergence", 0.0) or 0.0) if lat is not None else 0.0,
        # V353: JEPA progress was invisible - expose the working window and the Lie-JEPA
        # pair count published by the most recent sleep cycle (Ring 4 ops_sleep is truth).
        "history_len": _history_len,
        "jepa_steps": max(0, _history_len - 1),
        "lie_jepa_pairs": _last_ops_sleep_int(eng, "lie_jepa_pairs"),
        "stiefel_evr_gain": float(getattr(stiefel_p, "last_evr_gain", 0.0)),
        "stiefel_orthogonality_error": float(getattr(stiefel_p, "last_orthogonality_error", 0.0)),
    }
    l2_payload = {
        "kv_records": kv_count,
        "kv_active": kv_active,
        **divergence_probe,
        "vector_store": vec_stats,
        "graph": graph_stats,
        "materialization_ratio": graph_stats.get("materialization_ratio", 1.0),
        "graph_drift": graph_stats.get("graph_drift", 0),
        "dual_node_coverage": hippo_telemetry.get("dual_node_coverage"),
    }
    l3_sops = sops_count
    wp = getattr(eng, "write_path", None) if eng is not None else None
    facts_superseded_cnt = int(getattr(wp, "facts_superseded", 0) or 0) if wp is not None else 0
    l3_payload = {
        "sops_count": l3_sops,
        "auditor_active": auditor is not None,
        "facts_superseded": facts_superseded_cnt,
        "last_sleep_ts": getattr(eng, "last_sleep_ts", None) if eng is not None else None,
    }
    sys_payload = {
        "pid": os.getpid(),
        "socket": str(daemon.socket_path),
        "event_loop_backend": loop_backend,
        "serving": daemon._serving,
        "homeostasis": homeo,
        "shadow_extractions_ok": sw_ok,
        "shadow_extractions_failed": sw_failed,
        "onnx_relex": onnx_relex_status,
    }

    payload: dict[str, Any] = {
        "status": "ok",
        "pid": os.getpid(),
        "socket": str(daemon.socket_path),
        "event_loop_backend": loop_backend,
        "serving": daemon._serving,
        "kv_records": kv_count,
        "kv_active": kv_active,
        **divergence_probe,
        "trajectories_count": trajectories_count,
        "active_trajectories": active_trajectories,
        "ttt_steps": ttt_steps,
        "ttt_step_energy": ttt_step_energy,
        "ttt_lifetime_energy": ttt_lifetime_energy,
        "free_energy_F": free_energy_f,
        "epistemic_regime": epistemic_regime,
        "gate_threshold": float(getattr(daemon, "_gate_threshold", 0.40) or 0.40),
        "has_graph": getattr(daemon, "graph_client", None) is not None,
        "graph_engine_backend": graph_stats.get("graph_engine_backend", GRAPH_ENGINE_BACKEND),
        "in_memory_topology_engine": graph_stats.get("in_memory_topology_engine", "rustworkx"),
        "graph": graph_stats,
        "ram_nodes": graph_stats.get("ram_nodes"),
        "ram_edges": graph_stats.get("ram_edges"),
        "ladybug_total_nodes": graph_stats.get("ladybug_total_nodes", graph_stats.get("ladybug_nodes")),
        "ladybug_total_edges": graph_stats.get("ladybug_total_edges", graph_stats.get("ladybug_edges")),
        "graph_drift": graph_stats.get("graph_drift", 0),
        "materialization_ratio": graph_stats.get("materialization_ratio", 1.0),
        "has_orchestrator": getattr(daemon, "orchestrator", None) is not None,
        "vector_backend": vec_backend_obj.describe() if vec_backend_obj is not None else "unbound",
        "encoder_backend": vec_stats.get("encoder_backend"),
        "vector_store": vec_stats,
        "hybrid_channels_log": hippo_telemetry["hybrid_channels_log"],
        "seed_hit_ratio": hippo_telemetry["seed_hit_ratio"],
        "ppr_backend": hippo_telemetry["ppr_backend"],
        "hipporag_error": hippo_telemetry["hipporag_error"],
        "dual_node_coverage": hippo_telemetry["dual_node_coverage"],
        "stiefel_evr_gain": l1_payload["stiefel_evr_gain"],
        "stiefel_orthogonality_error": l1_payload["stiefel_orthogonality_error"],
        "l3_sops_count": sops_count,
        "facts_superseded": facts_superseded_cnt,
        "l3_auditor_active": auditor is not None,
        "shadow_extractions_ok": sw_ok,
        "shadow_extractions_failed": sw_failed,
        "homeostasis": homeo,
        "layer_0_dynamic_ttt": l0_payload,
        "layer_1_working_jepa_hot": l1_payload,
        # V353: AGI progress must be observable from the single read-only stats surface:
        # sleep cycles (Ring 4 truth), the TTT weight-update ledger and calibration state.
        "sleep_cycles_completed": max(_ops_sleep_count(eng), int(getattr(eng, "sleep_cycles_completed", 0) or 0)),
        "l0_ttt_weight_updates": int(ttt_steps or 0),
        "calibration": _calibration_block(),
        "layer_2_semantic_stores": l2_payload,
        "layer_3_procedural_sleep": l3_payload,
        "system_runtime": sys_payload,
        "runtime_thread_budget": {
            "pyarrow_cpu_count": int(pa.cpu_count()),
            "pyarrow_io_thread_count": int(pa.io_thread_count()),
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS", ""),
            "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS", ""),
            "mkl_num_threads": os.environ.get("MKL_NUM_THREADS", ""),
        },
        "boot_validation": getattr(daemon, "boot_validation", None),
        "sleep_recommended": bool(getattr(eng, "sleep_recommended", False)) if eng is not None else False,
        "write_trap_enforced": bool(write_trap_enforced()),
        "onnx_relex": onnx_relex_status,
    }
    if bool((params or {}).get("include_summary")):
        payload["executive_summary"] = format_executive_telemetry_summary(payload)
    return payload


def _ops_sleep_count(eng: Any) -> int:
    """Completed sleep cycles: persistent engine counter vs. durable Ring 4 `ops_sleep` rows.

    Reconciled so the reported number can never regress below the persisted engine counter
    (restart) nor below the rows the daemon's own telemetry surface actually holds.
    """
    eng_cnt = int(getattr(eng, "sleep_cycles_completed", 0) or 0) if eng is not None else 0
    ring = (getattr(eng, "arrow_ring", None) if eng is not None else None) or get_arrow_ring()
    ring_cnt = 0
    if ring is not None and hasattr(ring, "table_counts"):
        try:
            ring_cnt = int(ring.table_counts().get("ops_sleep", 0) or 0)
        except (OSError, ValueError, TypeError, RuntimeError, KeyError, AttributeError) as cnt_exc:
            log_event("server.telemetry", "DEBUG", "ops_sleep count fallback: %s", cnt_exc)
            ring_cnt = 0
    return max(ring_cnt, eng_cnt)


def _last_ops_sleep_int(eng: Any, column: str) -> int:
    ring = (getattr(eng, "arrow_ring", None) if eng is not None else None) or get_arrow_ring()
    if ring is None or not hasattr(ring, "to_arrow_table"):
        return 0
    try:
        tbl = ring.to_arrow_table("ops_sleep")
    except (OSError, ValueError, TypeError, RuntimeError, KeyError, AttributeError) as tbl_exc:
        log_event("server.telemetry", "DEBUG", "ops_sleep table read fallback: %s", tbl_exc)
        return 0
    if tbl is None or tbl.num_rows == 0 or column not in tbl.schema.names:
        return 0
    col = tbl.column(column)
    for idx in range(tbl.num_rows - 1, -1, -1):
        val = col[idx].as_py()
        if val is not None:
            return int(val)
    return 0


def _calibration_block() -> dict[str, Any]:
    """Calibration state from the published artifact - never inferred from echo labels."""
    path = resolve_atlas_data_root() / "calibration_artifact.json"
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"state": "UNPUBLISHED_BOOTSTRAP", "n_samples": 0, "artifact_samples": 0, "ece": None, "version_id": None}
    except (OSError, ValueError) as cal_exc:
        return {"state": "UNPUBLISHED_BOOTSTRAP", "n_samples": 0, "artifact_samples": 0, "ece": None, "error": str(cal_exc)[:120]}
    metrics = raw.get("metrics") or {}
    n_samples = int(metrics.get("n_train", raw.get("n_samples", 0)) or 0)
    ece = metrics.get("ece_calibrated", raw.get("ece"))
    return {
        "state": "CALIBRATED" if n_samples > 0 else "UNPUBLISHED_BOOTSTRAP",
        "n_samples": n_samples,
        "artifact_samples": n_samples,
        "ece": ece,
        "version_id": raw.get("version_id"),
    }


def _stats_cache_key(daemon: Any, include_summary: bool) -> tuple[int, float, int, int, int, int, int, int, bool]:
    # V353: sleep cycles, fact supersessions and the SOP count were missing from the key,
    # so a cached payload could keep reporting yesterday's AGI progress as current.
    eng = getattr(daemon, "engine", None)
    fe = float(getattr(eng, "current_free_energy", 0.0) or 0.0) if eng is not None else 0.0
    ttt = getattr(eng, "ttt", None) if eng is not None else None
    t_steps = int(getattr(ttt, "lifetime_step_count", 0) or 0) if ttt is not None else 0
    tb = getattr(eng, "trajectory_buffer", None) if eng is not None else None
    traj_n = len(tb) if tb is not None else 0
    kv_n = 0
    kv = getattr(eng, "kv", None) if eng is not None else None
    if kv is not None and hasattr(kv, "count_sync"):
        try:
            kv_n = int(kv.count_sync() or 0)
        except (OSError, ValueError, TypeError, RuntimeError, AttributeError) as kv_exc:
            kv_n = -1
            log_event("server.telemetry", "WARNING", "stats cache key kv count failed: %s", kv_exc)
    sleep_cycles = _ops_sleep_count(eng)
    wp = getattr(eng, "write_path", None) if eng is not None else None
    superseded = int(getattr(wp, "facts_superseded", 0) or 0) if wp is not None else 0
    sops_n = -1
    if kv is not None and hasattr(kv, "count_prefix_keys_sync"):
        try:
            sops_n = int(kv.count_prefix_keys_sync("sop:") or 0)
        except (OSError, ValueError, TypeError, RuntimeError, KeyError, AttributeError) as sop_exc:
            log_event("server.telemetry", "DEBUG", "stats cache key sop count failed: %s", sop_exc)
    return (id(daemon), fe, t_steps, traj_n, kv_n, sleep_cycles, superseded, sops_n, include_summary)


def _reset_stats_payload_cache() -> None:
    _VERIFIER_STATE.stats_payload_bytes = None
    _VERIFIER_STATE.stats_payload_ts = 0.0
    _VERIFIER_STATE.stats_payload_key = None


async def build_daemon_stats_payload(daemon: Any, params: dict[str, Any]) -> dict[str, Any]:
    """O(1) TTL-cached `get_stats` payload returning isolated copy per call without blocking loop."""
    try:
        ttl = float(os.environ.get("ATLAS_STATS_CACHE_TTL_S", str(STATS_PAYLOAD_TTL_SECONDS)))
    except ValueError:
        ttl = STATS_PAYLOAD_TTL_SECONDS
    inc_sum = bool((params or {}).get("include_summary"))
    now = time.monotonic()
    loop = asyncio.get_running_loop()
    read_exec = getattr(daemon, "_read_rpc_executor", None)
    try:
        cur_key = await asyncio.wait_for(loop.run_in_executor(read_exec, _stats_cache_key, daemon, inc_sum), timeout=3.0)
    except asyncio.TimeoutError:
        if _VERIFIER_STATE.stats_payload_bytes is not None:
            cached = STATS_DICT_DECODER.decode(_VERIFIER_STATE.stats_payload_bytes)
            cached["stats_cache_fallback"] = True
            return cached
        raise
    if (
        ttl > 0.0
        and _VERIFIER_STATE.stats_payload_bytes is not None
        and _VERIFIER_STATE.stats_payload_key == cur_key
        and (now - _VERIFIER_STATE.stats_payload_ts) < ttl
    ):
        return STATS_DICT_DECODER.decode(_VERIFIER_STATE.stats_payload_bytes)
    try:
        payload = await asyncio.wait_for(_build_daemon_stats_payload_fresh(daemon, params or {}), timeout=6.0)
    except asyncio.TimeoutError:
        if _VERIFIER_STATE.stats_payload_bytes is not None:
            cached = STATS_DICT_DECODER.decode(_VERIFIER_STATE.stats_payload_bytes)
            cached["stats_cache_fallback"] = True
            return cached
        raise
    try:
        _VERIFIER_STATE.stats_payload_bytes = JSON_ENCODER.encode(payload)
    except (TypeError, ValueError):
        _VERIFIER_STATE.stats_payload_bytes = None
    _VERIFIER_STATE.stats_payload_ts = now
    _VERIFIER_STATE.stats_payload_key = cur_key
    return payload


@dataclass(frozen=True, slots=True)
class BootContext:
    daemon: Any
    engine: Any
    kv: Any
    vector_store: Any
    graph_store: Any
    ttt: Any
    latent: Any
    write_path: Any
    hot_buffer: Any
    base_dir: Path
    kv_active: int
    mnemo_info: dict[str, Any]


@dataclass(frozen=True, slots=True)
class BootCheck:
    name: str
    fn: Callable[[BootContext], tuple[bool, str]]


def _check_01_kv(ctx: BootContext) -> tuple[bool, str]:
    kv = ctx.kv
    if kv is None:
        return False, "kv missing"
    j_mode = kv.get_journal_mode_sync() if hasattr(kv, "get_journal_mode_sync") else "unknown"
    valid_aud, broken_seq = kv.verify_audit_log_sync(deep=True) if hasattr(kv, "verify_audit_log_sync") else (True, 0)
    ok = bool((j_mode == "wal" or str(getattr(kv, "db_path", "")) == ":memory:") and valid_aud and int(broken_seq or 0) == 0)
    return ok, f"wal={j_mode}, audit_valid={valid_aud}, broken_seq={broken_seq}, kv_active={ctx.kv_active}"


def _check_02_arbiter(ctx: BootContext) -> tuple[bool, str]:
    wired = bool(ctx.write_path is not None and callable(getattr(ctx.write_path, "_wire_belief_revision_supersede", None)))
    superseded = int(getattr(ctx.write_path, "facts_superseded", 0) or 0) if ctx.write_path is not None else -1
    # V353: hasattr proves the wiring, not that a revision ever fired - report them apart.
    return wired, f"structural=wired; runtime_facts_superseded={superseded}" if wired else "missing write_path arbiter"


def _check_03_textnorm(ctx: BootContext) -> tuple[bool, str]:
    # V353: probe with RFC 5737 documentation addresses (TEST-NET-1) and a synthetic
    # version token - the old probe leaked a real LAN host and a local OS version string.
    ok = bool(
        is_contaminated_version_fact("os_version", "192.0.2.10")
        and contains_tool_or_ouroboros_noise("[TOOL_CALL] remember(key='x')")
    )
    return ok, "version+ouroboros filters active (RFC 5737 synthetic)"


def _check_04_linguistics(ctx: BootContext) -> tuple[bool, str]:
    s1 = _bilingual_stem("gniazdami")
    s2 = _bilingual_stem("gniazdo")
    ok = bool(s1 and s1 == s2 and callable(analyze_epistemic_text))
    return ok, f"stem={s1!r}"


def _check_05_dense_vector(ctx: BootContext) -> tuple[bool, str]:
    vs = ctx.vector_store
    if vs is None:
        return False, "vector_store missing"
    enc_backend, _ = resolve_encoder_backend(vs)
    shared_model_dir = get_telemetry_probes().get("resolve_model_dir", lambda: Path("."))()
    local_model_dir = ctx.base_dir / "models"
    has_onnx_file = any(
        d.exists() and any(f.is_file() and f.stat().st_size > 1024 for f in d.rglob("*.onnx"))
        for d in (shared_model_dir, local_model_dir)
    )
    pts_cnt = len(vs.index) if hasattr(vs, "index") else int(getattr(vs, "points_count", -1))
    enc_obj = getattr(vs, "encoder", None)
    probe_vec = (
        np.asarray(enc_obj.encode("atlas boot liveness probe"), dtype=np.float32).reshape(-1)
        if (enc_obj is not None and hasattr(enc_obj, "encode"))
        else np.empty(0, dtype=np.float32)
    )
    vec_valid = bool(probe_vec.shape == (512,) and not np.any(np.isnan(probe_vec)) and not np.any(np.isinf(probe_vec)))
    ok = bool(enc_backend == "onnx_real" and has_onnx_file and ctx.kv_active == pts_cnt and vec_valid)
    return ok, f"backend={enc_backend}, onnx_file={has_onnx_file}, kv_active={ctx.kv_active}, pts={pts_cnt}, dim={probe_vec.size}"


def _check_06_graph_ppr(ctx: BootContext) -> tuple[bool, str]:
    gs = ctx.graph_store
    if gs is None or not hasattr(gs, "get_stats_sync"):
        return False, "graph missing"
    gst = gs.get_stats_sync()
    drift = int(gst.get("graph_drift", -1))
    ok = bool(drift == 0 and int(gst.get("ram_edges", -1)) == int(gst.get("ladybug_edges", -2)))
    return ok, f"ram_edges={gst.get('ram_edges')}, lb_edges={gst.get('ladybug_edges')}, drift={drift}"


def _check_07_hot_buffer(ctx: BootContext) -> tuple[bool, str]:
    hb = ctx.hot_buffer
    ok = bool(hb is not None and callable(getattr(hb, "get_active", None)))
    return ok, f"size={len(hb) if hb is not None and hasattr(hb, '__len__') else 0}"


def _check_08_mnemosyne(ctx: BootContext) -> tuple[bool, str]:
    mnemo_db = get_telemetry_probes().get("resolve_default_mnemosyne_db_path", lambda: resolve_atlas_data_root() / "mnemosyne.db")()
    if not mnemo_db.exists():
        alt_mn = ctx.base_dir.parent / "mnemosyne" / "data" / "mnemosyne.db"
        if alt_mn.exists():
            mnemo_db = alt_mn
    ctx.mnemo_info["db_path"] = str(mnemo_db)
    if mnemo_db.exists() and mnemo_db.is_file() and mnemo_db.stat().st_size > 0:
        probe_fn = get_telemetry_probes().get("probe_mnemosyne_db")
        if callable(probe_fn):
            res = probe_fn(mnemo_db)
            ctx.mnemo_info.update(res)
        fed_getter = get_telemetry_probes().get("get_mnemosyne_federated_searcher")
        fed_s = fed_getter(db_path=mnemo_db) if callable(fed_getter) else None
        fts_ok = False
        if fed_s is not None:
            try:
                fts_ok = bool(fed_s._ensure_initialized())
            except (OSError, RuntimeError, ValueError) as exc:
                log_event("verifier", "WARNING", "08_mnemosyne_bridge_federation init failed: %s", exc)
                fts_ok = False
        ctx.mnemo_info["fts5_ready"] = fts_ok
        if ctx.kv is not None and hasattr(ctx.kv, "get_sync"):
            wm_st = ctx.kv.get_sync("atlas:ingest_watermark:mnemosyne_wm_id")
            if wm_st:
                ctx.mnemo_info["watermark_wm_id"] = wm_st.get("value")
        ok = bool(ctx.mnemo_info.get("qc_ok", True) and len(ctx.mnemo_info.get("tables") or {}) >= 1 and fts_ok)
        return ok, f"tables={list((ctx.mnemo_info.get('tables') or {}).keys())}, fts5={fts_ok}"
    if not os.environ.get("MNEMOSYNE_DB_PATH") and not mnemo_db.parent.exists():
        return True, "optional_absent_clean: N=0 substrate"
    return False, "mnemosyne.db missing"


def _check_09_stiefel(ctx: BootContext) -> tuple[bool, str]:
    sp = get_stiefel_projector()
    ortho_err = float(sp.compute_orthogonality_error()) if hasattr(sp, "compute_orthogonality_error") else 1.0
    w1_s = getattr(sp, "p_512_64", np.empty(0)).shape
    w2_s = getattr(sp, "p_64_32", np.empty(0)).shape
    zst_sp = (ctx.base_dir / "stiefel_projector.zst").exists()
    ok = bool(0.0 <= ortho_err < 1e-12 and w1_s == (512, 64) and w2_s == (64, 32))
    return ok, f"ortho_err={ortho_err:.2e}, shape={w1_s}->{w2_s}, zst={zst_sp}"


def _check_10_l0_ttt(ctx: BootContext) -> tuple[bool, str]:
    ttt_dim = int(getattr(ctx.ttt, "input_dim", 0)) if ctx.ttt is not None else 0
    ttt_st = int(getattr(ctx.ttt, "lifetime_step_count", -1)) if ctx.ttt is not None else -1
    zst_ttt = (ctx.base_dir / "l0_ttt_state.zst").exists()
    return bool(ctx.ttt is not None and ttt_dim == 64 and ttt_st >= 0), f"dim={ttt_dim}, steps={ttt_st}, zst={zst_ttt}"


def _check_11_l1_jepa(ctx: BootContext) -> tuple[bool, str]:
    jepa_dim = int(getattr(ctx.latent, "state_dim", 0)) if ctx.latent is not None else 0
    zst_jepa = (ctx.base_dir / "l1_jepa_hopfield.zst").exists()
    ok = bool(ctx.latent is not None and jepa_dim == 32 and callable(getattr(ctx.latent, "hopfield_retrieve", None)))
    return ok, f"dim={jepa_dim}, zst={zst_jepa}"


def _check_12_dbsf_cpp23(ctx: BootContext) -> tuple[bool, str]:
    lib = get_telemetry_probes().get("get_cpp23_lib", lambda: None)()
    ok = bool(lib is not None and hasattr(lib, "cpp23_soa_tensor_fuse"))
    return ok, f"cpp23_soa_tensor_fuse={ok}"


def _check_13_epistemic_gate(ctx: BootContext) -> tuple[bool, str]:
    fe_cur = float(getattr(ctx.engine, "current_free_energy", 0.0) or 0.0) if ctx.engine is not None else 0.0
    ok = bool(getattr(ctx.daemon, "orchestrator", None) is not None and fe_cur > 0.0)
    return ok, f"free_energy_F={fe_cur:.6f}"


def _check_14_cpof_mcts(ctx: BootContext) -> tuple[bool, str]:
    lib = get_telemetry_probes().get("get_cpp23_lib", lambda: None)()
    ok = bool(getattr(ctx.daemon, "causal_engine", None) is not None and lib is not None and hasattr(lib, "cpp23_latent_mcts_search"))
    return ok, f"cpp23_latent_mcts_search={ok}"


def _check_15_trajectory_buffer(ctx: BootContext) -> tuple[bool, str]:
    tb = getattr(ctx.engine, "trajectory_buffer", None) if ctx.engine is not None else None
    ok = bool(tb is not None and hasattr(tb, "record_real_trajectory"))
    return ok, f"parquet={(ctx.base_dir / 'trajectories.parquet').exists()}"


def _check_16_sleep_notears(ctx: BootContext) -> tuple[bool, str]:
    lib = get_telemetry_probes().get("get_cpp23_lib", lambda: None)()
    ok = bool(lib is not None and hasattr(lib, "cpp23_notears_causal_discover") and callable(getattr(ctx.latent, "anchor_l2_to_l1", None)))
    return ok, f"cpp23_notears={ok}"


def _check_17_procedural(ctx: BootContext) -> tuple[bool, str]:
    ok = bool(getattr(ctx.engine, "procedural_store", None) is not None)
    return ok, f"procedural_store={ok}"


def _check_18_uds_shadow(ctx: BootContext) -> tuple[bool, str]:
    sw = getattr(ctx.daemon, "shadow_worker", None)
    ok = bool(getattr(ctx.daemon, "socket_path", None) is not None and (sw is None or callable(getattr(sw, "start", None))))
    return ok, f"socket={getattr(ctx.daemon, 'socket_path', None)}"


BOOT_CHECKS: tuple[BootCheck, ...] = (
    BootCheck("01_verified_kv_store", _check_01_kv),
    BootCheck("02_conflict_arbiter", _check_02_arbiter),
    BootCheck("03_textnorm_ouroboros_guard", _check_03_textnorm),
    BootCheck("04_polish_normalizer_linguistics", _check_04_linguistics),
    BootCheck("05_onnx_usearch_dense", _check_05_dense_vector),
    BootCheck("06_ladybug_hipporag2_ppr", _check_06_graph_ppr),
    BootCheck("07_hot_buffer_l1", _check_07_hot_buffer),
    BootCheck("08_mnemosyne_bridge_federation", _check_08_mnemosyne),
    BootCheck("09_stiefel_manifold_projector", _check_09_stiefel),
    BootCheck("10_l0_ttt_layer", _check_10_l0_ttt),
    BootCheck("11_l1_jepa_hopfield", _check_11_l1_jepa),
    BootCheck("12_dbsf_cpp23_soa_knapsack", _check_12_dbsf_cpp23),
    BootCheck("13_epistemic_gate_calibration_telemetry", _check_13_epistemic_gate),
    BootCheck("14_system2_cpof_mcts", _check_14_cpof_mcts),
    BootCheck("15_trajectory_buffer_parquet", _check_15_trajectory_buffer),
    BootCheck("16_l3_sleep_notears_anchoring", _check_16_sleep_notears),
    BootCheck("17_l3_procedural_baker", _check_17_procedural),
    BootCheck("18_uds_transport_shadow_worker", _check_18_uds_shadow),
)


def run_18_module_boot_validation(daemon: Any) -> dict[str, Any]:
    """Declarative 18-module strict read-only AGI liveness & substrate validation."""
    t0 = time.perf_counter()
    eng = getattr(daemon, "engine", None)
    kv = getattr(eng, "kv", None) if eng is not None else None
    db_path_raw = getattr(kv, "db_path", None) if kv is not None else None
    base_dir = Path(db_path_raw).resolve().parent if (db_path_raw and str(db_path_raw) != ":memory:") else resolve_atlas_data_root()
    kv_active = (
        len([k for k in kv.list_active_keys_sync() if not str(k).startswith(CONTROL_PLANE_PREFIXES)])
        if (kv is not None and hasattr(kv, "list_active_keys_sync"))
        else 0
    )

    ctx = BootContext(
        daemon=daemon,
        engine=eng,
        kv=kv,
        vector_store=getattr(eng, "vector_store", None) if eng is not None else None,
        graph_store=getattr(daemon, "graph_client", None) or (getattr(eng, "graph", None) if eng is not None else None),
        ttt=getattr(eng, "ttt", None) if eng is not None else None,
        latent=getattr(eng, "latent", None) if eng is not None else None,
        write_path=getattr(daemon, "write_path", None) or (getattr(eng, "write_path", None) if eng is not None else None),
        hot_buffer=getattr(daemon, "hot_buffer", None) or (getattr(eng, "hot_buffer", None) if eng is not None else None),
        base_dir=base_dir,
        kv_active=kv_active,
        mnemo_info={"db_path": "", "exists": False, "tables": {}, "fts5_ready": False, "watermark_wm_id": None},
    )

    modules: dict[str, dict[str, Any]] = {}
    failed_modules: list[str] = []
    for chk in BOOT_CHECKS:
        try:
            ok, detail = chk.fn(ctx)
        except (OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            log_event("verifier", "WARNING", "boot_validation check '%s' error: %s", chk.name, exc)
            ok, detail = False, f"error: {exc}"
        modules[chk.name] = {"status": "PASS" if ok else "FAIL", "detail": detail}
        if not ok:
            failed_modules.append(chk.name)

    status = "READY" if not failed_modules else "DEGRADED"
    passed_cnt = len(BOOT_CHECKS) - len(failed_modules)
    dur_ms = (time.perf_counter() - t0) * 1000.0
    if failed_modules and os.environ.get("ATLAS_STRICT_BOOT") == "1":
        raise RuntimeError(f"ATLAS_STRICT_BOOT=1: boot validation failed for {failed_modules}")

    report = {
        "status": status,
        "passed_modules": passed_cnt,
        "total_modules": len(BOOT_CHECKS),
        "failed_modules": failed_modules,
        "duration_ms": round(dur_ms, 2),
        "modules": modules,
        "mnemosyne": ctx.mnemo_info,
    }
    daemon.boot_validation = report
    return report


__all__ = [
    "BOOT_CHECKS",
    "BootCheck",
    "BootContext",
    "GRAPH_ENGINE_BACKEND",
    "STATS_PAYLOAD_TTL_SECONDS",
    "_build_daemon_stats_payload_fresh",
    "_daemon_build_stamp",
    "_graph_stats",
    "_graph_stats_sync",
    "_kv_vector_divergence_probe",
    "_reset_stats_payload_cache",
    "_vector_store_stats",
    "build_daemon_stats_payload",
    "clamp_rpc_limit",
    "contains_tool_or_ouroboros_noise",
    "get_cognitive_homeostasis_metrics",
    "get_hipporag_telemetry",
    "get_stiefel_projector",
    "load_vector_backend",
    "normalize_upsert_key",
    "resolve_encoder_backend",
    "run_18_module_boot_validation",
]
