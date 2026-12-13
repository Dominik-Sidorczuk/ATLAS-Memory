"""Ring 5 (runtime): Process Bootstrap, Resource Hydration, C++23 & DI Wiring."""
from __future__ import annotations

import asyncio
import contextlib
import hashlib
import os
import re
import sqlite3
import time
from pathlib import Path
from typing import Any

import morfeusz2  # noqa: E402
import numpy as np
import pyarrow as pa

from atlas_memory.cognition import active_sensing as _cognition_active_sensing  # noqa: F401
from atlas_memory.cognition import arbiter as _cognition_arbiter  # noqa: F401
from atlas_memory.cognition import nlp as _cognition_nlp  # noqa: F401
from atlas_memory.cognition import write_pipeline as _cognition_write_pipeline  # noqa: F401
from atlas_memory.cognition.active_sensing import ActiveSensingEngine, OmniRouteShadowWorker
from atlas_memory.cognition.arbiter import ConflictArbiter
from atlas_memory.cognition.engine import HybridMemoryEngine
from atlas_memory.cognition.ingest import (
    MnemosyneIngestEngine,
    resolve_default_mnemosyne_db_path,
)
from atlas_memory.cognition.ingest import contains_tool_or_ouroboros_noise as _probe_ouroboros
from atlas_memory.cognition.nlp import get_spacy_nlp
from atlas_memory.cognition.sleep_pipeline import MemoryAuditor
from atlas_memory.cognition.sop_baker import ASTSafetyScanner, ProcedureStep, StandardProcedure, sop_vector_entry
from atlas_memory.cognition.write_pipeline import MemoryOrchestrator
from atlas_memory.math.cpp23.bridge import get_cpp23_lib
from atlas_memory.math.dynamics import JEPALatentBuffer
from atlas_memory.math.inference import BayesianPrecisionTensor, CalibrationEngine, canonical_artifact_path
from atlas_memory.math.manifolds import get_stiefel_projector
from atlas_memory.math.optimization import SalienceDecayEngine
from atlas_memory.math.ppr import HippoRAG2PPR, get_hipporag_telemetry, is_hipporag_enabled
from atlas_memory.math.ttt import TTTLayer
from atlas_memory.runtime.boot_dag import (
    BootGraph,
    ComponentSpec,
    SubsystemStatus,
    SubsystemTier,
)
from atlas_memory.runtime.cpp23_loader import ensure_loaded as ensure_cpp23_loaded
from atlas_memory.spec import text as native_json
from atlas_memory.spec.artifacts import verify_artifact_manifest
from atlas_memory.spec.bus import WriteCommand
from atlas_memory.spec.constants import CONTROL_PLANE_PREFIXES
from atlas_memory.spec.errors import InvariantViolation
from atlas_memory.spec.models import (
    DEFAULT_PID_PATH,
    DEFAULT_SOCKET_PATH,
    MISSING_CONFIDENCE_DEFAULT,
    EpistemicTelemetrySnapshot,
    MemoryRecord,
    resolve_confidence,
)
from atlas_memory.spec.paths import get_config, reset_config, resolve_atlas_data_root, resolve_hermes_home
from atlas_memory.spec.protocols import (
    bind_calibration_source,
    bind_checkpoint_store,
    bind_telemetry_probes,
    bind_telemetry_sink,
    current_request_context,
    request_context_scope,
)
from atlas_memory.spec.text import (
    DomainProfileRegistry,
    EntityCanonicalizer,
    LanguageAssetManager,
    compute_value_hash,
    normalize_stored_text,
)
from atlas_memory.substrate import checkpoints as _substrate_checkpoints  # noqa: F401
from atlas_memory.substrate import vector_index as _substrate_vector_index  # noqa: F401
from atlas_memory.substrate.audit_wal import get_mnemosyne_federated_searcher
from atlas_memory.substrate.checkpoints import ArrowTrajectoryBuffer
from atlas_memory.substrate.graph_store import LadybugGraphStore
from atlas_memory.substrate.hot_buffer import HotBufferPolicy
from atlas_memory.substrate.kv_wal import VerifiedKVStore
from atlas_memory.substrate.vector_index import (
    DeterministicFallbackEncoder,
    USearchVectorStore,
    build_encoder,
    load_vector_backend,
    normalize_upsert_key,
    resolve_encoder_backend,
    resolve_model_dir,
)
from atlas_memory.substrate.write_path import EpistemicWritePath
from atlas_memory.substrate.write_tx import auto_insert_graph_edges
from atlas_memory.telemetry.logging_sink import EngineTelemetrySink, ensure_boot_logging, log_event
from atlas_memory.telemetry.pipeline import (
    TelemetryCalibrationSource,
    get_default_engine,
    register_cognitive_sensors,
    set_lifecycle_phase,
)

"""Boot builder and declarative BootDAG subsystem initialization for AtlasDaemon."""


def _hydrate_trajectories_from_mnemosyne(traj_buf: ArrowTrajectoryBuffer, base_dir: Path) -> int:
    return hydrate_trajectories_from_mnemosyne(traj_buf, base_dir)

def _seed_canonical_sops_if_empty(k_store: Any, v_store: Any, g_store: Any) -> int:
    return seed_canonical_sops_if_empty(k_store, v_store, g_store)

def reconcile_vector_index_with_kv(kv_store: Any, vector_store: Any) -> dict[str, Any]:
    """Weryfikuje w < 5ms 1:1 zgodność między KV a Vector Store (F-88, F-89)."""
    if kv_store is None or vector_store is None:
        return {"orphans_removed": 0, "missing_indexed": 0, "vectors_count": 0, "active_kv_count": 0, "parity": True}

    t0 = time.perf_counter()
    active_keys: set[str] = set()
    active_records: dict[str, tuple[Any, dict[str, Any], float]] = {}

    db_path = getattr(kv_store, "db_path", None)
    if db_path and Path(db_path).exists():
        try:
            with sqlite3.connect(str(db_path)) as conn:
                cur = conn.cursor()
                cur.execute("SELECT key, value, confidence, metadata, epistemic_status, reach FROM state_variables")
                for r in cur.fetchall():
                    k = str(r[0])
                    val = r[1]
                    raw_conf = float(r[2]) if r[2] is not None else 1.0
                    real_conf = min(1.0, max(0.05, raw_conf))
                    meta: dict[str, Any] = {}
                    if r[3]:
                        try:
                            meta = native_json.loads(r[3]) if hasattr(native_json, "loads") else {}
                        except (ValueError, KeyError, TypeError):
                            meta = {}
                    st = str(r[4] or meta.get("epistemic_status", "active"))
                    reach = str(r[5] or meta.get("reach") or "")
                    if reach:
                        meta["reach"] = reach
                        if reach.startswith("session:") and not meta.get("session_id"):
                            meta["session_id"] = reach.split(":", 1)[1]
                    is_sup = bool(meta.get("is_superseded", False))
                    if st in ("active", "NEEDS_REVERIFICATION") and not is_sup and not k.startswith(CONTROL_PLANE_PREFIXES):
                        meta["epistemic_status"] = st
                        active_keys.add(k)
                        active_records[k] = (val, meta, real_conf)
        except (sqlite3.Error, OSError) as exc:
            log_event("server.boot_builder", "DEBUG", "reconcile KV read error: %s", exc)

    # 1. Usuń wektory-sieroty
    orphans_removed = 0
    key_to_id = getattr(vector_store, "_key_to_id", {})
    if key_to_id:
        vec_keys = list(key_to_id.keys())
        for vk in vec_keys:
            canon = normalize_upsert_key(vk)
            if canon not in active_keys and vk not in active_keys:
                vector_store.delete_by_upsert_key_sync(vk)
                orphans_removed += 1

    # 2. Doszczelnij brakujące wektory dla aktywnych faktów KV (batched ONNX + zachowanie realnego confidence)
    missing_indexed = 0
    if active_records and hasattr(vector_store, "insert_sync"):
        missing_items: list[tuple[str, str, dict[str, Any], float, str, str]] = []
        for k, (val_raw, meta, real_conf) in active_records.items():
            canon = normalize_upsert_key(k)
            pid = vector_store._key_to_id.get(canon) if hasattr(vector_store, "_key_to_id") else None
            if pid is None or (hasattr(vector_store, "index") and pid not in vector_store.index):
                val_dec = val_raw
                if isinstance(val_raw, str):
                    try:
                        val_dec = native_json.loads(val_raw)
                    except (ValueError, KeyError, TypeError):
                        val_dec = val_raw
                val_str = str(val_dec)
                clean_key = str(k).replace(":", " ").replace("_", " ")
                raw_txt = (
                    f"{clean_key}: {val_dec}"
                    if isinstance(val_dec, str)
                    else native_json.dumps_str(val_dec, ensure_ascii=False, default=str)
                )
                missing_items.append((k, val_str, meta, real_conf, canon, raw_txt))

        batch_vecs: list[list[float] | None] = [None] * len(missing_items)
        encode_batch_fn = getattr(vector_store, "encode_batch", None)
        if missing_items and callable(encode_batch_fn):
            for start in range(0, len(missing_items), 64):
                chunk = missing_items[start : start + 64]
                chunk_txts = [normalize_stored_text(item[5]) for item in chunk]
                try:
                    vecs: Any = encode_batch_fn(chunk_txts)
                    if vecs is not None and len(vecs) == len(chunk):
                        for off, v in enumerate(vecs):
                            batch_vecs[start + off] = list(v) if v is not None else None
                except (RuntimeError, ValueError, OSError, KeyError, AttributeError) as enc_err:
                    log_event("server.boot_builder", "DEBUG", "Reconcile encode_batch fallback: %s", enc_err)

        now_ts = time.time()
        use_deferred = hasattr(vector_store, "_insert_internal") and hasattr(vector_store, "_sync_lock")
        lock_ctx = vector_store._sync_lock if use_deferred else contextlib.nullcontext()
        with lock_ctx:
            for idx, (k, val_str, meta, real_conf, canon, raw_txt) in enumerate(missing_items):
                try:
                    rec = MemoryRecord(
                        subject=k,
                        predicate="is",
                        object=val_str,
                        confidence=real_conf,
                        metadata=meta,
                        vector=batch_vecs[idx],
                        timestamp=now_ts,
                        epistemic_status=str(meta.get("epistemic_status") or "active"),
                    )
                    if use_deferred:
                        try:
                            vector_store._insert_internal(rec, raw_text=raw_txt, upsert_key=canon, defer_commit=True)
                        except TypeError:
                            vector_store._insert_internal(rec, raw_text=raw_txt, upsert_key=canon)
                    else:
                        vector_store.insert_sync(rec, raw_text=raw_txt, upsert_key=canon)
                    missing_indexed += 1
                except (RuntimeError, ValueError, OSError, KeyError, AttributeError) as exc:
                    log_event("server.boot_builder", "DEBUG", "Insert missing vector failed for %s: %s", k, exc)

        if (missing_indexed > 0 or orphans_removed > 0) and callable(getattr(vector_store, "flush_sync", None)):
            try:
                vector_store.flush_sync()
            except (sqlite3.Error, OSError, RuntimeError) as fl_err:
                log_event("server.boot_builder", "DEBUG", "Reconcile flush_sync note: %s", fl_err)

    dt_ms = (time.perf_counter() - t0) * 1000.0
    vec_count = len(vector_store.index) if hasattr(vector_store, "index") else 0
    parity = (vec_count == len(active_keys))
    log_event(
        "server.boot_builder",
        "INFO",
        "Reconciled vector_index with KV in %.2f ms | orphans=%d missing_indexed=%d vectors=%d kv=%d parity=%s",
        dt_ms,
        orphans_removed,
        missing_indexed,
        vec_count,
        len(active_keys),
        parity,
    )

    return {
        "orphans_removed": orphans_removed,
        "missing_indexed": missing_indexed,
        "vectors_count": vec_count,
        "active_kv_count": len(active_keys),
        "parity": parity,
        "latency_ms": dt_ms,
    }


_GRAPH_RECONCILE_SKIP_PREFIXES: tuple[str, ...] = (
    "atlas:",
    "attention:",
    "probe:",
    "prediction_error:",
    "transaction_intents:",
    "jepa:",
    "sop:",
)


def reconcile_graph_index_with_kv(
    kv_store: Any,
    graph_store: Any,
    write_path: Any = None,
) -> dict[str, Any]:
    """Deterministically rebuilds missing LadybugDB passages & edges for active KV domain records after crashes."""
    if kv_store is None or graph_store is None:
        return {"checked": 0, "rebuilt_passages": 0, "edges_added": 0, "latency_ms": 0.0}

    t0 = time.perf_counter()
    active_rows: list[tuple[str, Any, float, dict[str, Any]]] = []
    db_path = getattr(kv_store, "db_path", None)
    if db_path and str(db_path) != ":memory:" and Path(str(db_path)).exists():
        try:
            with sqlite3.connect(str(db_path)) as conn:
                rows = conn.execute(
                    "SELECT key, value, confidence, metadata, epistemic_status, reach FROM state_variables"
                ).fetchall()
            for r in rows:
                k = str(r[0] or "")
                raw_v = r[1]
                conf = float(r[2]) if r[2] is not None else 1.0
                meta: dict[str, Any] = {}
                if r[3]:
                    try:
                        parsed_m = native_json.loads(r[3])
                        if isinstance(parsed_m, dict):
                            meta = parsed_m
                    except (ValueError, KeyError, TypeError):
                        meta = {}
                st = str(r[4] or meta.get("epistemic_status", "active"))
                reach = str(r[5] or meta.get("reach") or "") if len(r) > 5 else str(meta.get("reach") or "")
                if reach:
                    meta["reach"] = reach
                    if reach.startswith("session:") and not meta.get("session_id"):
                        meta["session_id"] = reach.split(":", 1)[1]
                if st not in ("active", "NEEDS_REVERIFICATION") or bool(meta.get("is_superseded", False)) or bool(meta.get("is_epistemic_trace")):
                    continue
                if k.startswith(_GRAPH_RECONCILE_SKIP_PREFIXES):
                    continue
                val_dec = raw_v
                if isinstance(raw_v, str):
                    try:
                        val_dec = native_json.loads(raw_v)
                    except (ValueError, TypeError):
                        val_dec = raw_v
                val_str = str(val_dec or "").strip()
                if not val_str:
                    continue
                if k.startswith("mnemosyne:") and len(val_str) > 280:
                    continue
                active_rows.append((k, val_dec, conf, meta))
        except (sqlite3.Error, OSError) as exc:
            log_event("server.boot_builder", "DEBUG", "reconcile_graph_index_with_kv KV read error: %s", exc)
    elif hasattr(kv_store, "get_all_sync"):
        all_states = kv_store.get_all_sync(paged=True, limit=10000) or {}
        for k, row in all_states.items():
            if not row or str(k).startswith(_GRAPH_RECONCILE_SKIP_PREFIXES):
                continue
            meta = row.get("metadata") or {}
            reach = str(row.get("reach") or meta.get("reach") or "")
            if reach:
                meta["reach"] = reach
                if reach.startswith("session:") and not meta.get("session_id"):
                    meta["session_id"] = reach.split(":", 1)[1]
            st = str(row.get("epistemic_status") or meta.get("epistemic_status", "active"))
            if st not in ("active", "NEEDS_REVERIFICATION") or bool(meta.get("is_superseded", False)) or bool(meta.get("is_epistemic_trace")):
                continue
            val_dec = row.get("value")
            val_str = str(val_dec or "").strip()
            if not val_str or (str(k).startswith("mnemosyne:") and len(val_str) > 280):
                continue
            raw_conf = row.get("confidence")
            row_meta = dict(meta)
            if raw_conf is None:
                row_meta["missing_confidence_provenance"] = True
            active_rows.append((str(k), val_dec, resolve_confidence(raw_conf, default=MISSING_CONFIDENCE_DEFAULT), row_meta))

    has_passage_fn = getattr(graph_store, "has_passage", None)
    wp = write_path if write_path is not None else EpistemicWritePath(kv_store=kv_store, graph_store=graph_store)
    checked = len(active_rows)
    rebuilt_passages = 0
    edges_added = 0

    for k, val_dec, conf, meta in active_rows:
        if callable(has_passage_fn) and has_passage_fn(k):
            continue
        try:
            added = int(
                auto_insert_graph_edges(
                    write_path=wp,
                    key=k,
                    val=val_dec,
                    metadata=meta,
                    confidence=conf,
                    session_id=meta.get("session_id"),
                )
                or 0
            )
            if (
                callable(has_passage_fn)
                and not has_passage_fn(k)
                and callable(getattr(graph_store, "index_dual_node_passage", None))
            ):
                dual_added = graph_store.index_dual_node_passage(
                    source_key=k,
                    text=str(val_dec).strip(),
                    ingest_at=str(meta.get("ingest_at") or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())),
                    gist=str(meta.get("gist") or "") or None,
                    explicit_entities=list(meta["entities"]) if isinstance(meta.get("entities"), (list, tuple)) else None,
                    explicit_synonyms=list(meta["synonyms"]) if isinstance(meta.get("synonyms"), list) else None,
                    session_id=str(meta.get("session_id")) if meta.get("session_id") else None,
                )
                added += int(dual_added or 0)
            rebuilt_passages += 1
            edges_added += added
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            log_event("server.boot_builder", "WARNING", "Graph reconcile failed for %s: %s", k, exc)

    if rebuilt_passages > 0 and callable(getattr(graph_store, "checkpoint", None)):
        try:
            graph_store.checkpoint()
        except (sqlite3.Error, OSError, RuntimeError, AttributeError) as exc:
            log_event("server.boot_builder", "DEBUG", "Graph reconcile checkpoint note: %s", exc)

    dt_ms = (time.perf_counter() - t0) * 1000.0
    log_event(
        "server.boot_builder",
        "INFO",
        "Reconciled graph_index with KV in %.2f ms | checked=%d rebuilt_passages=%d edges_added=%d",
        dt_ms,
        checked,
        rebuilt_passages,
        edges_added,
    )
    return {
        "checked": checked,
        "rebuilt_passages": rebuilt_passages,
        "edges_added": edges_added,
        "latency_ms": dt_ms,
    }

async def self_grounding_intrinsic_records(daemon: Any) -> int:
    """V156 (Filar III): Auto-Introspekcja przy starcie (Self-Grounding Boot Hook).

    Zasiewa kanoniczne asercje stanu dla aktywnych modułów silnika (L0 TTT, L1 JEPA,
    L2 Causal Engine, HippoRAG 2) w Verified KV Store (source_type="system_intrinsic"),
    deterministycznie projektuje je do Qdranta i indeksuje relacje dual-node w Kùzu.
    """
    if daemon.engine is None:
        return 0

    kv = getattr(daemon.engine, "kv", None)
    vec_store = getattr(daemon.engine, "vector_store", None)
    graph = getattr(daemon.engine, "graph", daemon.graph_client)

    # Boundary probe: engine variants expose `ttt` or `ttt_layer`.
    ttt = getattr(daemon.engine, "ttt", None) or getattr(daemon.engine, "ttt_layer", None)
    ttt_dim = getattr(ttt, "hidden_dim", 32)
    ttt_in_dim = getattr(ttt, "input_dim", 64)

    # Boundary probe: engine variants expose `latent` or `latent_buffer`.
    latent = getattr(daemon.engine, "latent", None) or getattr(daemon.engine, "latent_buffer", None)
    jepa_state_dim = getattr(latent, "state_dim", 32)
    jepa_act_dim = getattr(latent, "action_dim", 16)
    traj_buf = getattr(daemon.engine, "trajectory_buffer", None)
    traj_cnt = len(getattr(traj_buf, "trajectories", [])) if traj_buf else 0

    causal_nodes = getattr(graph, "node_count", 0) if graph else 0

    intrinsic_records = [
        (
            "module:l0:ttt",
            f"L0 TTT Engine (Test-Time Training): Numba JIT fastmath/SIMD online adaptation Delta W_t "
            f"(input_dim={ttt_in_dim}, hidden_dim={ttt_dim}), ciagla plastycznosc wag z histereza zaniku wykladniczego "
            f"(gamma in [0.85, 0.95]), trwaly licznik krokow zycia lifetime_step_count i symplektyczne punkty fazowe.",
            {
                "source_type": "system_intrinsic",
                "subject": "module:l0:ttt",
                "predicate": "architecture_component",
                "falsifier": "contradictory_observation(module:l0:ttt, architecture_component) with conf > 1.00",
                "category": "l0_dynamic",
                "module": "ttt_layer",
                "origin": "self_grounding_boot",
            },
            ["L0 TTT", "TTTLayer", "Test-Time Training", "Plastyczność Wag", "Numba JIT", "jepa ttf flow"],
        ),
        (
            "module:l1:jepa",
            f"L1 JEPA Latent Buffer: pamiec robocza i predyktor dynamiki swiata "
            f"s_{{t+1}} = tanh(s_t @ W_s + a_t @ W_a + bias) (state_dim={jepa_state_dim}, action_dim={jepa_act_dim}) "
            f"ze strumieniem trajektorii kolumnowych PyArrow, dywergencja przejsc Delta_JEPA "
            f"oraz dynamiczna modulacja bramki predykcji kontekstu (Hot-Path Surprise Modulation).",
            {
                "source_type": "system_intrinsic",
                "subject": "module:l1:jepa",
                "predicate": "architecture_component",
                "falsifier": "contradictory_observation(module:l1:jepa, architecture_component) with conf > 1.00",
                "category": "l1_working",
                "module": "jepa_latent",
                "origin": "self_grounding_boot",
                "boot_trajectory_count": traj_cnt,
            },
            ["L1 JEPA", "JEPALatentBuffer", "PyArrow", "Dywergencja JEPA", "Surprise Modulation", "jepa ttf flow"],
        ),
        (
            "module:causal:engine",
            "L2 Causal Engine: dwukierunkowa dyfuzja przyczynowa na multigrafie Kùzu, "
            "analiza krytycznych sciezek awarii CPoF (Critical Path of Failure), "
            "termodynamiczne wyzarzanie asynchroniczne i spektralny krytyk ryzyka latentnego JEPA-CPoF.",
            {
                "source_type": "system_intrinsic",
                "subject": "module:causal:engine",
                "predicate": "architecture_component",
                "falsifier": "contradictory_observation(module:causal:engine, architecture_component) with conf > 1.00",
                "category": "l2_causal",
                "module": "causal_engine",
                "origin": "self_grounding_boot",
                "boot_causal_nodes": causal_nodes,
            },
            ["L2 Causal Engine", "RetroCausalEngine", "CPoF", "Causal Diffusion", "Wyżarzacz", "Critical Path of Failure"],
        ),
        (
            "module:retrieval:hipporag2",
            "HippoRAG 2 to asocjacyjny silnik grafowy oparty na Personalized PageRank (igraph) "
            "na grafie Dual-Node (Passage/Entity) z adaptacyjnym budzetem czasowym oraz "
            "warunkowanym tunelowaniem aksjomatow.",
            {
                "source_type": "system_intrinsic",
                "subject": "module:retrieval:hipporag2",
                "predicate": "architecture_component",
                "falsifier": "contradictory_observation(module:retrieval:hipporag2, architecture_component) with conf > 1.00",
                "category": "cognitive_retrieval",
                "module": "hipporag2",
                "origin": "self_grounding_boot",
            },
            ["HippoRAG 2", "hipporag2", "PPR", "Personalized PageRank", "igraph", "Dual-Node"],
        ),
    ]

    if kv is None or (not hasattr(kv, "set_sync") and not hasattr(kv, "set")):
        return 0

    seeded_count = 0
    wp = getattr(daemon, "write_path", None)
    if wp is None or not hasattr(wp, "write_async"):
        wp = getattr(daemon.engine, "write_path", None)
    if wp is None or not hasattr(wp, "write_async"):
        wp = EpistemicWritePath(
            kv_store=kv,
            graph_store=graph,
            vector_store=vec_store,
        )

    for key, text, meta, entities in intrinsic_records:
        try:
            expected_hash = compute_value_hash(normalize_stored_text(text))
            existing = None
            if hasattr(kv, "get_sync"):
                try:
                    existing = kv.get_sync(key, include_superseded=True)
                except TypeError:
                    existing = kv.get_sync(key)
            if existing:
                ex_status = str(existing.get("epistemic_status", "active"))
                ex_sup = bool(existing.get("is_superseded", False))
                ex_val = normalize_stored_text(str(existing.get("value", "")))
                ex_hash = str(existing.get("value_hash") or compute_value_hash(ex_val))
                ex_meta = existing.get("metadata") or {}
                ex_fals = str(ex_meta.get("falsifier", ""))
                if (
                    ex_status == "active"
                    and not ex_sup
                    and (ex_hash == expected_hash or ex_val == normalize_stored_text(text))
                    and key in ex_fals
                ):
                    seeded_count += 1
                    continue
                if ex_status != "active" or ex_sup or key not in ex_fals:
                    # V207 (F-64): Heal superseded / corrupted module:* record and reset false revisions
                    healed_meta = dict(ex_meta)
                    healed_meta.update(meta)
                    healed_meta["is_superseded"] = False
                    healed_meta["epistemic_status"] = "active"
                    healed_meta["revision_count"] = 0
                    healed_meta.pop("superseded_by", None)
                    cmd = WriteCommand(
                        key=key,
                        value=text,
                        confidence=1.0,
                        metadata=healed_meta,
                        reason="self_grounding_heal_f64",
                        source_type="system_intrinsic",
                    )
                    if hasattr(wp, "write_command_async"):
                        res = wp.write_command_async(cmd)
                    else:
                        res = wp.write_async(
                            key=key,
                            value=text,
                            confidence=1.0,
                            metadata=healed_meta,
                            reason="self_grounding_heal_f64",
                            source_type="system_intrinsic",
                        )
                    if asyncio.iscoroutine(res):
                        await res
                    seeded_count += 1
                    continue

            write_meta = dict(meta)
            write_meta["entities"] = list(entities)
            cmd = WriteCommand(
                key=key,
                value=text,
                confidence=1.0,
                metadata=write_meta,
                reason="self_grounding_boot",
                source_type="system_intrinsic",
            )
            if hasattr(wp, "write_command_async"):
                res = wp.write_command_async(cmd)
            else:
                res = wp.write_async(
                    key=key,
                    value=text,
                    confidence=1.0,
                    metadata=write_meta,
                    reason="self_grounding_boot",
                    source_type="system_intrinsic",
                )
            if asyncio.iscoroutine(res):
                await res

            seeded_count += 1
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as item_exc:
            log_event('server.atlas_daemon', 'WARNING', '[SelfGrounding] Failed to seed intrinsic record %s: %s', key, item_exc)

    log_event('server.atlas_daemon', 'INFO', '[SelfGrounding] Boot hook completed: %d intrinsic module records verified.', seeded_count)
    return seeded_count

_BOOT_EXC = (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError)


def hydrate_trajectories_from_mnemosyne(traj_buf: ArrowTrajectoryBuffer, base_dir: Path) -> int:
    """Wektor 3: Ingests historical tool executions from Mnemosyne into ArrowTrajectoryBuffer if steps < 20."""
    if os.environ.get("MNEMOSYNE_DB_PATH"):
        mnemo_db = resolve_default_mnemosyne_db_path()
    else:
        mnemo_db = base_dir.parent / "mnemosyne" / "data" / "mnemosyne.db"
    if not mnemo_db.exists():
        return 0
    try:
        conn_uri = f"{mnemo_db.resolve().as_uri()}?mode=ro"
        with contextlib.closing(sqlite3.connect(conn_uri, uri=True, timeout=2.0)) as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT id, content, session_id, timestamp, metadata_json "
                "FROM working_memory "
                "WHERE content LIKE '%tool%' OR content LIKE '%call%' OR content LIKE '%command%' "
                "ORDER BY timestamp ASC LIMIT 500"
            )
            rows = cursor.fetchall()
        session_steps: dict[str, list[dict[str, Any]]] = {}
        for r_id, content, sess, _ts_val, meta_json in rows:
            action = "tool_call"
            m = re.search(r"(\w+\[[^\]]+\]|\b[a-z_]{3,20}_[a-z_]{2,20}\b|\bread_file\b|\bedit_file\b|\bwrite_file\b)", str(content))
            if m:
                action = m.group(1)
            meta = {}
            if meta_json:
                try:
                    meta = native_json.loads(meta_json)
                except _BOOT_EXC:
                    meta = {}
            meta["mnemosyne_id"] = str(r_id)
            meta["content_snippet"] = str(content)[:200]
            s_key = str(sess or "hermes_working")
            session_steps.setdefault(s_key, []).append({
                "tool_name": action,
                "action": action,
                "parameters": meta,
                "reward": 1.0,
                "uncertainty": 0.1,
            })
        added = 0
        for s_key, steps_list in session_steps.items():
            added += traj_buf.record_real_trajectory(steps_list, session_id=s_key)
        if added > 0:
            traj_buf.sync_to_default_parquet(base_dir)
            log_event("server.boot", "INFO", "Ingested %d trajectory steps from Mnemosyne into Arrow buffer", added)
        return added
    except _BOOT_EXC as exc:
        log_event("server.boot", "DEBUG", "Mnemosyne trajectory hydration skipped: %s", exc)
        return 0

def seed_canonical_sops_if_empty(k_store: Any, v_store: Any, g_store: Any) -> int:
    """Wektor 3: Seeds canonical verified SOP into KV and Qdrant if no procedures exist."""
    if k_store is None:
        return 0
    try:
        sop_id = "verified_diagnostic_workflow"
        proc = StandardProcedure(
            procedure_id=sop_id,
            name="Verified Diagnostic Workflow",
            steps=[
                ProcedureStep(tool_name="bash[ls]", action="bash[ls]", parameters={"command": "ls -la"}),
                ProcedureStep(tool_name="read_file", action="read_file", parameters={"path": "STATE.md"}),
                ProcedureStep(tool_name="bash[pytest]", action="bash[pytest]", parameters={"command": "pixi run test"}),
            ],
            success_rate=1.0,
            invocations_count=10,
            signature="bash[ls]->read_file->bash[pytest]",
            metadata={"status": "baked", "source": "canonical_seed", "motif": True},
        )
        steps_dump = [s.model_dump() for s in proc.steps]
        sop_repr = native_json.dumps_sorted_str({
            "procedure_id": proc.procedure_id,
            "signature": proc.signature,
            "steps": steps_dump,
        }, default=str)
        sop_hash = hashlib.sha256(sop_repr.encode("utf-8")).hexdigest()
        payload = {
            "sop_id": proc.procedure_id,
            "name": proc.name,
            "signature": proc.signature,
            "steps": steps_dump,
            "success_rate": 1.0,
            "invocations_count": 10,
            "sop_hash": sop_hash,
            "baked_at": time.time(),
            "metadata": proc.metadata,
            "status": "baked",
        }
        rec = None
        if v_store is not None:
            try:
                rec, _ = sop_vector_entry(proc, sop_hash=sop_hash)
            except _BOOT_EXC:
                rec = None
        wp = EpistemicWritePath(kv_store=k_store, vector_store=v_store, graph_store=g_store)
        wp.write_command(
            WriteCommand(
                key=f"sop:procedure:{sop_id}",
                value=payload,
                confidence=1.0,
                metadata={"type": "baked_sop", "sop_hash": sop_hash, "durable": True},
                reason="seed_canonical_sop_on_boot",
                vector_record=rec,
            ),
            vector_record=rec,
        )
        return k_store.count_prefix_keys_sync("sop:") or 1
    except _BOOT_EXC as exc:
        log_event("server.boot", "DEBUG", "Seed canonical SOP skipped: %s", exc)
        return 0


def enforce_airgapped_runtime_env() -> None:
    """Forces air-gapped HF/Transformers/Mnemosyne flags and bounded PyArrow thread pools before stores initialize."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["MNEMOSYNE_NO_EMBEDDINGS"] = "1"
    os.environ["MNEMOSYNE_SKIP_EMBEDDINGS"] = "1"
    try:
        pa.set_cpu_count(1)
        pa.set_io_thread_count(1)
    except (RuntimeError, ValueError, OSError) as exc:
        log_event("server.boot", "DEBUG", "PyArrow thread pool cap skipped: %s", exc)


def _resolve_allow_degraded(allow_degraded: bool | None = None) -> bool:
    if os.environ.get("ATLAS_STRICT_MODELS", "0").strip() == "1":
        return False
    if allow_degraded is not None:
        return bool(allow_degraded)
    return os.environ.get("ATLAS_ALLOW_DEGRADED", "0").strip() == "1"


def run_mandatory_boot_smoke_gate(
    base_dir: Path,
    v_store: Any,
    *,
    vector_dim: int = 512,
    allow_degraded: bool = False,
    manifest_path: Path | str | None = None,
    poldense_dir: Path | None = None,
    preverified_report: Any | None = None,
) -> dict[str, Any]:
    """Fail-Closed Boot Gate verifying SHA-256 manifest, live PolDense smoke inference, C++23, and NLP."""
    enforce_airgapped_runtime_env()
    eff_atlas_for_manifest = (
        poldense_dir.parent.parent
        if poldense_dir is not None and poldense_dir.name == "poldense68" and poldense_dir.parent.name == "models"
        else base_dir
    )
    report = (
        preverified_report
        if preverified_report is not None
        else verify_artifact_manifest(eff_atlas_for_manifest, manifest_path=manifest_path, verify_sha256=True)
    )

    reasons: list[str] = []
    for miss_p in report.missing_mandatory:
        reasons.append(f"missing:{miss_p}")
    for corr_p in report.corrupted_mandatory:
        reasons.append(f"corrupted:{corr_p}")

    enc_backend, _ = resolve_encoder_backend(v_store)
    cos12: float | None = None
    if enc_backend != "onnx_real":
        reasons.append(f"encoder_backend={enc_backend}")
    else:
        enc = getattr(v_store, "encoder", None)
        try:
            v1 = np.asarray(enc.encode("Brama sieciowa FirewallGW działa na porcie 443."), dtype=np.float32)
            v2 = np.asarray(enc.encode("Quantum annealing optimizes spin glasses in physics."), dtype=np.float32)
            if v1.shape != (vector_dim,) or v2.shape != (vector_dim,):
                reasons.append(f"smoke_shape_invalid:{v1.shape}/{v2.shape}!=({vector_dim},)")
            elif not (bool(np.all(np.isfinite(v1))) and bool(np.all(np.isfinite(v2)))):
                reasons.append("smoke_nonfinite_output")
            else:
                n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
                if abs(n1 - 1.0) >= 1e-4 or abs(n2 - 1.0) >= 1e-4:
                    reasons.append(f"smoke_norm_violation:{n1:.6f},{n2:.6f}")
                cos12 = float(np.dot(v1, v2))
                if cos12 >= 0.99:
                    reasons.append(f"smoke_collapsed_constant_output:cos={cos12:.6f}")
        except (ImportError, OSError, ValueError, RuntimeError, TypeError) as exc:
            log_event("server.boot", "WARNING", "[BOOT_GATE] Smoke inference failed: %s", exc)
            reasons.append(f"smoke_inference_error:{exc}")

    cpp23_ok = ensure_cpp23_loaded() is not None
    if not cpp23_ok:
        reasons.append("cpp23_so_load_failed")

    nlp_ok = False
    try:
        nlp_pl = get_spacy_nlp("pl", fast_lemma_only=True)
        nlp_en = get_spacy_nlp("en", fast_lemma_only=True)
        morf = morfeusz2.Morfeusz()
        pl_lemmas = {t.lemma_.lower() for t in nlp_pl("Bramy sieciowe działają poprawnie.") if t.lemma_} if nlp_pl is not None else set()
        en_lemmas = {t.lemma_.lower() for t in nlp_en("Firewalls were working cleanly.") if t.lemma_} if nlp_en is not None else set()
        morf_lemmas = {str(x[2][1]).split(":", 1)[0].lower() for x in morf.analyse("działają")}
        has_pl_pipe = nlp_pl is not None and "lemmatizer" in getattr(nlp_pl, "pipe_names", ()) and "działać" in pl_lemmas
        has_en_pipe = nlp_en is not None and "lemmatizer" in getattr(nlp_en, "pipe_names", ()) and "work" in en_lemmas
        has_morf = "działać" in morf_lemmas
        nlp_ok = bool(has_pl_pipe and has_en_pipe and has_morf)
    except (ImportError, OSError, ValueError, RuntimeError, TypeError, AttributeError) as exc:
        log_event("server.boot", "WARNING", "[BOOT_GATE] NLP smoke check failed: %s", exc)
        reasons.append(f"nlp_smoke_error:{exc}")
    if not nlp_ok and not any(r.startswith("nlp_smoke_error:") for r in reasons):
        reasons.append("nlp_spacy_or_morfeusz2_failed")

    relex_art = report.get_artifact("relex_onnx")
    relex_status = "READY" if (relex_art is not None and relex_art.ok) else "DEGRADED_OPTIONAL"

    if reasons:
        detail_str = "; ".join(reasons[:6])
        strict_prefix = "ATLAS_STRICT_MODELS=1: " if os.environ.get("ATLAS_STRICT_MODELS", "0").strip() == "1" else ""
        if not allow_degraded:
            raise RuntimeError(
                f"{strict_prefix}Fail-Closed Boot Gate blocked startup ({detail_str}). "
                f"Run: {report.repair_command}"
            )
        log_event(
            "server.boot",
            "WARNING",
            "[BOOT_GATE:DEGRADED] Running in --allow-degraded mode (%s); fix via '%s'",
            detail_str,
            report.repair_command,
        )
        return {
            "status": "DEGRADED",
            "mandatory_ok": False,
            "reasons": reasons,
            "relex_status": relex_status,
            "smoke_cos12": cos12,
            "repair_command": report.repair_command,
        }

    return {
        "status": "READY",
        "mandatory_ok": True,
        "reasons": [],
        "relex_status": relex_status,
        "smoke_cos12": cos12,
        "repair_command": report.repair_command,
    }


def _count_reconcile_gap(kv_store: Any, vector_store: Any) -> tuple[int, int, int]:
    """O(N) SQLite-vs-USearch key parity check (< 2ms, zero ONNX calls)."""
    if kv_store is None or vector_store is None:
        return 0, 0, 0
    active_keys: set[str] = set()
    db_path = getattr(kv_store, "db_path", None)
    if db_path and Path(db_path).exists():
        try:
            with sqlite3.connect(str(db_path)) as conn:
                rows = conn.execute(
                    "SELECT key, metadata, epistemic_status, reach FROM state_variables"
                ).fetchall()
            for r in rows:
                k = str(r[0])
                if k.startswith(CONTROL_PLANE_PREFIXES):
                    continue
                meta: dict[str, Any] = {}
                if r[1]:
                    try:
                        parsed = native_json.loads(r[1])
                        if isinstance(parsed, dict):
                            meta = parsed
                    except (ValueError, KeyError, TypeError):
                        meta = {}
                reach = str(r[3] or meta.get("reach") or "")
                if reach.startswith("session:") and not meta.get("session_id"):
                    meta["session_id"] = reach.split(":", 1)[1]
                st = str(r[2] or meta.get("epistemic_status", "active"))
                if st in ("active", "NEEDS_REVERIFICATION") and not bool(meta.get("is_superseded", False)):
                    active_keys.add(k)
        except (sqlite3.Error, OSError) as exc:
            log_event("server.boot_builder", "DEBUG", "parity gap check read note: %s", exc)
    key_to_id = getattr(vector_store, "_key_to_id", {})
    idx_obj = getattr(vector_store, "index", None)
    orphans = 0
    if key_to_id:
        for vk in key_to_id:
            canon = normalize_upsert_key(vk)
            if canon not in active_keys and vk not in active_keys:
                orphans += 1
    missing = 0
    for k in active_keys:
        canon = normalize_upsert_key(k)
        pid = key_to_id.get(canon) if key_to_id else None
        if pid is None or (idx_obj is not None and pid not in idx_obj):
            missing += 1
    return len(active_keys), missing, orphans


def _resolve_mnemosyne_paths(base_dir: Path) -> tuple[Path, Path]:
    if os.environ.get("MNEMOSYNE_DB_PATH"):
        return resolve_default_mnemosyne_db_path(), base_dir.parent / "memories" / "MEMORY.md"
    return (
        base_dir.parent / "mnemosyne" / "data" / "mnemosyne.db",
        base_dir.parent / "memories" / "MEMORY.md",
    )


def _init_engine_and_audit(
    base_dir: Path,
    cfg: Any,
    k_store: VerifiedKVStore,
    g_store: LadybugGraphStore,
    v_store: USearchVectorStore,
    lifecycle: Any = None,
    *,
    ttt_layer: TTTLayer | None = None,
    latent_buffer: JEPALatentBuffer | None = None,
    reap_intents: bool = True,
    reconcile_graph: bool = False,
) -> tuple[Any, Any, Any, Any, Any, Any, Any, Any, int, int, int, str, str, str]:
    if latent_buffer is None or ttt_layer is None:
        latent = JEPALatentBuffer()
        ttt = TTTLayer(
            input_dim=64,
            learning_rate=cfg.ttt_lr,
            weight_decay=cfg.ttt_weight_decay,
        )
        ttt.hydrate_state(base_dir)
        latent.hydrate_state(base_dir)
        kv_count_boot = int(k_store.count_sync()) if hasattr(k_store, "count_sync") else -1
        ttt_steps_boot = int(ttt.lifetime_step_count or 0)
        jepa_div_boot = float(getattr(latent, "last_divergence", 0.0) or 0.0)
        gamma_boot = 0.25
        if kv_count_boot == 0 and (ttt_steps_boot > 0 or jepa_div_boot > 0.5):
            gamma_boot = 0.35
            log_event(
                "server.boot",
                "WARNING",
                "[BOOT:SUBSTRATE_SKEW] L0/L1 checkpoints hydrated against empty KV (steps=%d, jepa_div=%.4f, kv=0) — running barycentric anchor (gamma=%.2f)",
                ttt_steps_boot,
                jepa_div_boot,
                gamma_boot,
            )
        if not getattr(latent, "_state_hydrated", False) and hasattr(latent, "hydrate_stationary_state"):
            latent.hydrate_stationary_state(k_store)
        if hasattr(latent, "anchor_l0_to_l1"):
            latent.anchor_l0_to_l1(ttt, gamma_boot=gamma_boot)
        if hasattr(latent, "anchor_l2_to_l1"):
            latent.anchor_l2_to_l1(gamma_sleep=0.25, gamma_l0=gamma_boot, ttt_layer=ttt)
    else:
        ttt = ttt_layer
        latent = latent_buffer

    traj_buf = ArrowTrajectoryBuffer(state_dim=latent.state_dim)
    traj_buf.hydrate_from_default_parquet(base_dir)
    if len(traj_buf._steps) < 20:
        _hydrate_trajectories_from_mnemosyne(traj_buf, base_dir)
    canon = EntityCanonicalizer()
    # R5-1: SINGLE DI graph — JEDEN hot_buffer, precision_tensor, conflict_arbiter,
    # active_sensing i write_path powstaja PRZED HybridMemoryEngine i sa wspoldzielone
    # przez engine, auditor, causal_engine, procedural_store, k_store i active_sensing.
    precision_tensor = BayesianPrecisionTensor(kv_store=k_store)
    conflict_arbiter = ConflictArbiter(precision_tensor=precision_tensor)
    active_sensing = ActiveSensingEngine(precision_tensor=precision_tensor, kv_store=k_store)
    decay = SalienceDecayEngine(active_sensing_engine=active_sensing, precision_tensor=precision_tensor)
    hot_buffer = HotBufferPolicy(maxlen=30, ttl_seconds=900.0)
    seeded_count = 0
    if k_store is not None and callable(getattr(k_store, "get_recent_sync", None)):
        try:
            hot_buffer.seed_from_kv(k_store, max_age_seconds=900.0, limit=30)
            seeded_count = len(getattr(hot_buffer, "_buffer", []))
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as seed_exc:
            log_event('server.atlas_daemon', 'DEBUG', 'Failed seeding hot_buffer from KV store: %s', seed_exc)
    write_path = EpistemicWritePath(
        kv_store=k_store,
        graph_store=g_store,
        hot_buffer=hot_buffer,
        conflict_arbiter=conflict_arbiter,
        vector_store=v_store,
        ttt_layer=ttt,
        jepa_buffer=latent,
    )
    auditor = MemoryAuditor(
        graph_store=g_store,
        kv_store=k_store,
        vector_store=v_store,
        decay_engine=decay,
        write_path=write_path,
    )

    engine = HybridMemoryEngine(
        vector_store=v_store,
        graph_client=g_store,
        kv_store=k_store,
        ttt_layer=ttt,
        latent_buffer=latent,
        trajectory_buffer=traj_buf,
        auditor=auditor,
        canonicalizer=canon,
        decay_engine=decay,
        active_sensing_engine=active_sensing,
        write_path=write_path,
        conflict_arbiter=conflict_arbiter,
    )
    # HybridMemoryEngine tworzy wewnetrzny precision tensor; sprowadz graf do
    # jednej instancji i przepnij wszystkich posiadaczy.
    engine.precision_tensor = precision_tensor
    auditor.precision_tensor = precision_tensor
    active_sensing.precision_tensor = precision_tensor
    decay.precision_tensor = precision_tensor
    if write_path.conflict_arbiter is not None:
        write_path.conflict_arbiter.precision_tensor = precision_tensor
    orchestrator = MemoryOrchestrator(engine=engine)
    causal_engine = engine.causal_engine
    if causal_engine is not None:
        causal_engine.precision_tensor = precision_tensor
    write_path.activity_callback = getattr(engine, "note_predictive_activity", None)
    if reconcile_graph:
        reconcile_graph_index_with_kv(k_store, g_store, write_path)

    if reap_intents:
        reap_dangling_pending_intents(k_store)
    dangling_cnt = 0
    try:
        dangling_cnt = k_store.count_prefix_keys_sync("transaction_intents:") or 0
        if dangling_cnt == 0 and hasattr(k_store, "count_pending_intents_sync"):
            try:
                dangling_cnt = int(k_store.count_pending_intents_sync())
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as intent_exc:
                log_event("server.boot", "DEBUG", "count_pending_intents_sync skipped: %s", intent_exc)
                dangling_cnt = 0
    except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
        log_event("server.atlas_daemon", "DEBUG", "[SWALLOW:audit-pending-intent-count-failed] %r", exc, fields={"subsystem": "server.atlas_daemon", "error_type": type(exc).__name__, "error_repr": repr(exc)[:200], "swallow_decision": "hot_path_zero_dangling"})

    sops_cnt = 0
    try:
        sops_cnt = k_store.count_prefix_keys_sync("sop:")
        if sops_cnt == 0:
            sops_cnt = _seed_canonical_sops_if_empty(k_store, v_store, g_store)
    except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
        log_event("server.atlas_daemon", "DEBUG", "[SWALLOW:audit-sops-count-failed] %r", exc, fields={"subsystem": "server.atlas_daemon", "error_type": type(exc).__name__, "error_repr": repr(exc)[:200], "swallow_decision": "hot_path_zero_sops"})
    ast_guard_status = "STRICT" if hasattr(ASTSafetyScanner, "FORBIDDEN_CALLS") else "READY"

    ppr_status = "DISABLED"
    ppr_detail = "disabled_in_config"
    if is_hipporag_enabled() and hasattr(engine, "graph"):
        ppr_warmer = HippoRAG2PPR()
        ppr_warmer._build_graph_structures(engine.graph)
        engine.graph._ppr_engine = ppr_warmer
        ppr_status = "READY"
        ppr_detail = "damping=0.85"

    return (
        engine,
        orchestrator,
        causal_engine,
        active_sensing,
        hot_buffer,
        write_path,
        ttt,
        latent,
        dangling_cnt,
        sops_cnt,
        seeded_count,
        ppr_status,
        ppr_detail,
        ast_guard_status,
    )

def _read_ttt_metrics(ttt_local: Any) -> tuple[int, float, float, str, bool]:
    if ttt_local is None:
        return 0, 0.0, 0.0, "", False
    t_step = int(ttt_local.lifetime_step_count or 0)
    t_step_energy = float(getattr(ttt_local, "step_energy_ewma", 0.0) or 0.0)
    t_life = float(getattr(ttt_local, "lifetime_energy", 0.0) or 0.0)
    t_hash = str(getattr(ttt_local, "ttt_step_hash", "") or "")
    return t_step, t_step_energy, t_life, t_hash, (t_step > 0 or t_step_energy > 0.0 or t_life > 0.0)


def _read_jepa_metrics(latent_local: Any) -> tuple[float, float, float, float, float, float, float, float, bool]:
    if latent_local is None:
        return 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, False
    j_div = float(getattr(latent_local, "last_divergence", 0.0) or 0.0)
    cs = getattr(latent_local, "current_state", None)
    e_raw = getattr(cs, "energy_cosine_dist", None) if cs is not None else None
    if e_raw is None and cs is not None:
        e_raw = getattr(cs, "energy_score", None)
    j_energy = min(max(float(e_raw), 0.0), 2.0) if e_raw is not None else 0.0
    rank_fn = getattr(latent_local, "trajectory_effective_rank", None) or getattr(latent_local, "effective_rank", None)
    eff_rank = float(rank_fn()) if callable(rank_fn) else float(rank_fn or 1.0)
    hm = latent_local.get_hierarchy_metrics() if hasattr(latent_local, "get_hierarchy_metrics") else {}
    f_hier_nats = float(
        (getattr(cs, "f_hier_nats", 0.0) if cs is not None else 0.0)
        or getattr(latent_local, "last_f_hier", 0.0)
        or getattr(latent_local, "_last_f_hier", 0.0)
        or 0.0
    )
    vicreg_loss = float(
        (getattr(cs, "vicreg_loss", 0.0) if cs is not None else 0.0)
        or getattr(latent_local, "last_vicreg_loss", 0.0)
        or getattr(latent_local, "_last_adapt_loss", 0.0)
        or getattr(latent_local, "_last_vicreg_loss", 0.0)
        or 0.0
    )
    return (
        j_energy, j_div, eff_rank,
        float(hm.get("hopfield_energy", 0.0) or 0.0),
        float(hm.get("hierarchy_coherence_l0_l1", 0.0) or 0.0),
        float(hm.get("hierarchy_coherence_l1_l2", 0.0) or 0.0),
        max(0.0, f_hier_nats),
        max(0.0, vicreg_loss),
        cs is not None and e_raw is not None,
    )


def _build_sensor_snapshot(ttt_local: Any, latent_local: Any, causal_engine: Any, engine_local: Any) -> EpistemicTelemetrySnapshot:
    t_step, t_step_energy, t_life_energy, t_hash, prov_ttt = _read_ttt_metrics(ttt_local)
    j_energy, j_div, eff_rank, hop_energy, coh_01, coh_12, f_hier_nats, vicreg_loss, prov_jepa = _read_jepa_metrics(latent_local)
    stiefel_p = get_stiefel_projector()
    stiefel_gain = float(getattr(stiefel_p, "last_evr_gain", 0.0) or 0.0)
    cached_stiefel_err = float(getattr(stiefel_p, "last_orthogonality_error", 0.0) or 0.0)
    stiefel_err = (
        cached_stiefel_err
        if cached_stiefel_err > 0.0
        else float(stiefel_p.compute_orthogonality_error() if hasattr(stiefel_p, "compute_orthogonality_error") else 0.0)
    )
    cp_sev = max(0.0, min(1.0, float(getattr(causal_engine, "_last_cpof_max_severity", 0.0) or 0.0))) if causal_engine is not None else 0.0
    cp_count = int(getattr(causal_engine, "_last_cpof_count", 0) or 0) if causal_engine is not None else 0
    cp_cum = cp_count
    g_obj = getattr(engine_local, "graph", None) if engine_local is not None else None
    if g_obj is not None and callable(getattr(g_obj, "count_critical_paths", None)):
        try:
            cp_cum = int(g_obj.count_critical_paths())
        except (RuntimeError, OSError, ValueError, KeyError, TypeError) as exc:
            log_event("server.boot_builder", "DEBUG", "boot count_critical_paths fallback: %s", exc)
            cp_cum = cp_count
    hm_full = (
        latent_local.get_hierarchy_metrics()
        if (latent_local is not None and callable(getattr(latent_local, "get_hierarchy_metrics", None)))
        else {}
    )
    free_energy_f, epistemic_regime = 0.0, "CRYSTALLIZED"
    if engine_local is not None:
        if hasattr(engine_local, "free_energy_nats"):
            free_energy_f = float(engine_local.free_energy_nats)
            epistemic_regime = str(getattr(engine_local, "current_epistemic_regime", "CRYSTALLIZED"))
        elif hasattr(engine_local, "current_free_energy"):
            free_energy_f = float(engine_local.current_free_energy)
            epistemic_regime = str(getattr(engine_local, "current_epistemic_regime", "CRYSTALLIZED"))
    q_novelty = round(
        min(2.0, max(0.0, float(getattr(latent_local, "last_query_novelty", 0.0) or 0.0)))
        if latent_local is not None
        else 0.0,
        6,
    )
    unc_dict = (getattr(engine_local, "_last_uncertainty", None) if engine_local is not None else None) or {}
    u_alea_val = round(max(0.0, float(unc_dict.get("u_alea_nats", 0.0) or 0.0)), 6)
    u_epist_val = round(max(0.0, float(unc_dict.get("u_epist_nats", 0.0) or 0.0)), 6)
    u_contra_val = round(max(0.0, float(unc_dict.get("u_contra_nats", 0.0) or 0.0)), 6)
    provenance = "measured" if (prov_ttt or prov_jepa or f_hier_nats > 0.0 or free_energy_f > 0.0) else "uninitialized"
    return EpistemicTelemetrySnapshot(
        ttt_step=t_step, ttt_step_hash=t_hash, ttt_step_energy=t_step_energy, ttt_lifetime_energy=t_life_energy,
        jepa_energy=j_energy, jepa_energy_cosine_dist=j_energy,
        jepa_divergence=j_div, query_novelty_cosine_dist=q_novelty,
        f_hier_nats=f_hier_nats, vicreg_loss=vicreg_loss,
        hopfield_energy=hop_energy, effective_rank=eff_rank,
        cpof_count=cp_count, cpof_total_cumulative=cp_cum, cpof_cycle_count=cp_count,
        cpof_severity=cp_sev, cpof_severity_prob=cp_sev,
        stiefel_ortho_err=stiefel_err, stiefel_evr_gain=stiefel_gain,
        hierarchy_coherence_l0_l1=coh_01, hierarchy_coherence_l1_l2=coh_12,
        tau0_delta=float(hm_full.get("tau0_delta", 0.0) or 0.0),
        tau1_delta=float(hm_full.get("tau1_delta", 0.0) or 0.0),
        tau2_delta=float(hm_full.get("tau2_delta", 0.0) or 0.0),
        tau0_norm=float(hm_full.get("tau0_norm", 0.0) or 0.0),
        tau1_norm=float(hm_full.get("tau1_norm", 0.0) or 0.0),
        tau2_norm=float(hm_full.get("tau2_norm", 0.0) or 0.0),
        tau0_sphere_norm=float(hm_full.get("tau0_sphere_norm", hm_full.get("tau0_norm", 0.0)) or 0.0),
        tau1_sphere_norm=float(hm_full.get("tau1_sphere_norm", hm_full.get("tau1_norm", 0.0)) or 0.0),
        tau2_sphere_norm=float(hm_full.get("tau2_sphere_norm", hm_full.get("tau2_norm", 0.0)) or 0.0),
        tau0_barycentric_chord_norm=float(hm_full.get("tau0_barycentric_chord_norm", 0.0) or 0.0),
        tau1_barycentric_chord_norm=float(hm_full.get("tau1_barycentric_chord_norm", 0.0) or 0.0),
        tau2_barycentric_chord_norm=float(hm_full.get("tau2_barycentric_chord_norm", 0.0) or 0.0),
        u_alea_nats=u_alea_val,
        u_epist_nats=u_epist_val,
        u_contra_nats=u_contra_val,
        telemetry_provenance=provenance,
        free_energy_F=free_energy_f, free_energy_nats=free_energy_f,
        epistemic_regime=epistemic_regime,
    )


def _register_sensor_telemetry(ttt: Any, latent: Any, causal_engine: Any, engine: Any | None = None) -> None:
    try:
        def _tensor_source() -> EpistemicTelemetrySnapshot:
            return _build_sensor_snapshot(ttt, latent, causal_engine, engine)
        register_cognitive_sensors("daemon_engine", _tensor_source)
    except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
        log_event("server.atlas_daemon", "ERROR",
                  "[COG:REGISTER] tensor source registration failed: %r", exc,
                  fields={"subsystem": "server.atlas_daemon",
                          "error_type": type(exc).__name__,
                          "error_repr": repr(exc)[:200]})

def create_default_daemon(
    daemon_cls: Any,
    socket_path: Path | str = DEFAULT_SOCKET_PATH,
    pid_path: Path | str = DEFAULT_PID_PATH,
    atlas_dir: (Path | str) | None = None,
    ingest_mnemosyne_on_start: bool = True,
    allow_degraded: bool | None = None,
    **kwargs: Any,
) -> Any:
    """Instantiates AtlasDaemon using a declarative BootDAG and non-blocking post-listen workers."""
    cur_ctx = current_request_context()
    scope = (
        request_context_scope(session_id="boot")
        if cur_ctx.cid in ("", "00000000")
        else contextlib.nullcontext()
    )
    with scope:
        return _create_default_daemon_impl(
            daemon_cls,
            socket_path=socket_path,
            pid_path=pid_path,
            atlas_dir=atlas_dir,
            ingest_mnemosyne_on_start=ingest_mnemosyne_on_start,
            allow_degraded=allow_degraded,
            **kwargs,
        )


def _create_default_daemon_impl(
    daemon_cls: Any,
    socket_path: Path | str = DEFAULT_SOCKET_PATH,
    pid_path: Path | str = DEFAULT_PID_PATH,
    atlas_dir: (Path | str) | None = None,
    ingest_mnemosyne_on_start: bool = True,
    allow_degraded: bool | None = None,
    **kwargs: Any,
) -> Any:
    """Internal BootDAG builder executed under active boot RequestContext."""
    enforce_airgapped_runtime_env()
    initialize_process_bindings()
    set_lifecycle_phase("BOOT")
    base_dir = resolve_atlas_data_root(atlas_dir)
    base_dir.mkdir(parents=True, exist_ok=True)
    log_file = base_dir / "daemon.log"
    ensure_boot_logging(log_file)
    if os.environ.get("ATLAS_STRICT_WRITE_TRAP", "1") == "0":
        log_event(
            "runtime.boot",
            "WARNING",
            "[BOOT] ATLAS_STRICT_WRITE_TRAP=0 — direct KV writes are NOT trapped",
        )
    else:
        try:
            VerifiedKVStore._enforce_direct_write_trap()
        except InvariantViolation:
            trap_physically_enforced = True
        else:
            trap_physically_enforced = False
        if not trap_physically_enforced:
            raise RuntimeError(
                "direct-write trap INACTIVE although ATLAS_STRICT_WRITE_TRAP is not '0'"
            )

    for _orphan in base_dir.glob("*.tmp.*"):
        try:
            _orphan.unlink()
        except OSError as _exc:
            log_event("runtime.boot", "WARNING", "[BOOT] orphan tmp cleanup failed %s: %s", _orphan, _exc)

    cfg = get_config()
    if cfg.hipporag_enabled:
        os.environ.setdefault("ATLAS_HIPPORAG", "1")
    eff_allow_degraded = _resolve_allow_degraded(allow_degraded)
    explicit_sw = kwargs.pop("shadow_worker", None)
    enable_calibrated_thresholds = kwargs.pop("enable_calibrated_thresholds", cfg.enable_calibrated_thresholds)
    explicit_calib = kwargs.pop("calibration_engine", None)

    dag = BootGraph()

    def _m_airgap(st: dict[str, Any]) -> tuple[SubsystemStatus, str]:
        enforce_airgapped_runtime_env()
        st["base_dir"] = base_dir
        return SubsystemStatus.READY, f"root={base_dir}"

    def _m_manifest(st: dict[str, Any]) -> tuple[SubsystemStatus, str]:
        vb = load_vector_backend()
        if vb.model_dir is None and not os.environ.get("ATLAS_EMBED_MODEL_DIR", "").strip():
            vb = type(vb)(
                kind=vb.kind,
                collection=vb.collection,
                dimension=vb.dimension,
                model_dir=str(base_dir / "models" / "poldense68"),
                post_hoc=vb.post_hoc,
                source=vb.source,
            )
        pd_dir = Path(vb.model_dir) if vb.model_dir else None
        atlas_root = (
            pd_dir.parent.parent
            if pd_dir is not None and pd_dir.name == "poldense68" and pd_dir.parent.name == "models"
            else base_dir
        )
        rep = verify_artifact_manifest(atlas_root, verify_sha256=True)
        st["vector_backend"] = vb
        st["poldense_dir"] = pd_dir
        st["pre_report"] = rep
        if not rep.mandatory_ok:
            reasons = [f"missing:{p}" for p in rep.missing_mandatory] + [
                f"corrupted:{p}" for p in rep.corrupted_mandatory
            ]
            return SubsystemStatus.FAILED, f"{'; '.join(reasons[:4])} ({rep.repair_command})"
        return SubsystemStatus.READY, f"sha256=verified dim={vb.dimension}"

    def _m_kv(st: dict[str, Any]) -> tuple[SubsystemStatus, str]:
        ks = VerifiedKVStore(db_path=str(base_dir / "atlas.db"))
        ok_aud, broken_seq = ks.verify_audit_log_sync(deep=False)
        if not ok_aud:
            raise RuntimeError(f"KV audit chain broken at seq {broken_seq}")
        reaped = reap_dangling_pending_intents(ks)
        st["kv"] = ks
        return SubsystemStatus.READY, f"wal=ok audit=verified reaped={reaped}"

    def _m_graph(st: dict[str, Any]) -> tuple[SubsystemStatus, str]:
        gs = LadybugGraphStore(db_path=str(base_dir / "ladybug"))
        hyd = gs.hydrate_from_disk_sync()
        gs._pre_hydrated_report = hyd
        st["graph"] = gs
        st["hydration"] = hyd
        n_nodes = int(hyd.get("loaded_nodes", 0))
        n_ent = int(hyd.get("loaded_entities", n_nodes))
        n_pas = int(hyd.get("loaded_passages", 0))
        n_edges = int(hyd.get("loaded_edges", 0))
        return SubsystemStatus.READY, f"nodes={n_nodes}(E:{n_ent},P:{n_pas}) edges={n_edges}"

    def _m_vector(st: dict[str, Any]) -> tuple[SubsystemStatus, str]:
        vb = st["vector_backend"]
        rep = st["pre_report"]
        enc = None
        if rep.mandatory_ok:
            try:
                enc = build_encoder(vb)
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                log_event("server.boot", "DEBUG", "build_encoder failed; using fallback encoder: %s", exc)
                enc = None
        vs = USearchVectorStore(
            collection_name=vb.collection,
            location=str(base_dir / "qdrant"),
            dimension=vb.dimension,
            encoder=enc,
        )
        if not rep.mandatory_ok:
            vs.encoder = DeterministicFallbackEncoder(dimension=vb.dimension)
        elif getattr(vs, "encoder", None) is not None and type(vs.encoder).__name__ == "OnnxDenseEncoder":
            vs.encoder._initialize()
            if getattr(vs.encoder, "_centering_enabled", False) and getattr(vs.encoder, "_centering_mean", None) is None:
                vs.encoder._fit_centering_mean()
            vs.encoder.encode("warmup")
        gate_res = run_mandatory_boot_smoke_gate(
            base_dir,
            vs,
            vector_dim=vb.dimension,
            allow_degraded=eff_allow_degraded,
            poldense_dir=st["poldense_dir"],
            preverified_report=rep,
        )
        st["vector_store"] = vs
        enc_backend, _ = resolve_encoder_backend(vs)
        if enc_backend != "onnx_real" or not gate_res.get("mandatory_ok", False):
            st["needs_vector_reconcile"] = False
            return SubsystemStatus.FAILED, f"encoder={enc_backend} smoke={gate_res.get('reasons')}"
        vs._enforce_encoder_space_guard()
        active_kv, missing_v, orphan_v = _count_reconcile_gap(st["kv"], vs)
        if missing_v > 0 or orphan_v > 0:
            st["needs_vector_reconcile"] = True
            return SubsystemStatus.RECONCILING, f"kv={active_kv} missing={missing_v} orphans={orphan_v} queued_post_listen"
        st["needs_vector_reconcile"] = False
        return SubsystemStatus.READY, f"dim={vb.dimension} vectors={len(vs.index)}/{active_kv} encoder={enc_backend}"

    def _m_ttt(st: dict[str, Any]) -> tuple[SubsystemStatus, str]:
        ttt_obj = TTTLayer(input_dim=64, learning_rate=cfg.ttt_lr, weight_decay=cfg.ttt_weight_decay)
        ttt_obj.hydrate_state(base_dir)
        st["ttt"] = ttt_obj
        steps = ttt_obj.lifetime_step_count
        return SubsystemStatus.READY, f"steps={steps}"

    def _m_jepa(st: dict[str, Any]) -> tuple[SubsystemStatus, str]:
        lat = JEPALatentBuffer()
        lat.hydrate_state(base_dir)
        k_store = st["kv"]
        ttt_obj = st["ttt"]
        kv_cnt = int(k_store.count_sync()) if hasattr(k_store, "count_sync") else -1
        t_steps = int(ttt_obj.lifetime_step_count or 0)
        j_div = float(getattr(lat, "last_divergence", 0.0) or 0.0)
        gamma_boot = 0.25
        if kv_cnt == 0 and (t_steps > 0 or j_div > 0.5):
            gamma_boot = 0.35
            log_event(
                "server.boot",
                "WARNING",
                "[BOOT:SUBSTRATE_SKEW] L0/L1 hydrated against empty KV (steps=%d, jepa_div=%.4f) anchoring gamma=%.2f",
                t_steps,
                j_div,
                gamma_boot,
            )
        if not getattr(lat, "_state_hydrated", False) and hasattr(lat, "hydrate_stationary_state"):
            lat.hydrate_stationary_state(k_store)
        if hasattr(lat, "anchor_l0_to_l1"):
            lat.anchor_l0_to_l1(ttt_obj, gamma_boot=gamma_boot)
        if hasattr(lat, "anchor_l2_to_l1"):
            lat.anchor_l2_to_l1(gamma_sleep=0.25, gamma_l0=gamma_boot, ttt_layer=ttt_obj)
        st["latent"] = lat
        return SubsystemStatus.READY, f"dim={lat.state_dim} history={len(getattr(lat, 'history', []) or [])}"

    def _m_core(st: dict[str, Any]) -> tuple[SubsystemStatus, str]:
        (
            engine,
            orchestrator,
            causal_engine,
            active_sensing,
            hot_buffer,
            write_path,
            ttt_obj,
            lat_obj,
            _dangling,
            sops_cnt,
            seeded_count,
            ppr_status,
            ppr_detail,
            ast_guard,
        ) = _init_engine_and_audit(
            base_dir,
            cfg,
            st["kv"],
            st["graph"],
            st["vector_store"],
            ttt_layer=st["ttt"],
            latent_buffer=st["latent"],
            reap_intents=False,
            reconcile_graph=False,
        )
        st["engine"] = engine
        st["orchestrator"] = orchestrator
        st["causal_engine"] = causal_engine
        st["active_sensing"] = active_sensing
        st["hot_buffer"] = hot_buffer
        st["write_path"] = write_path
        st["ppr_state"] = (ppr_status, ppr_detail)
        _register_sensor_telemetry(ttt_obj, lat_obj, causal_engine, engine=engine)
        return SubsystemStatus.READY, f"sops={sops_cnt} hot_seeded={seeded_count} ast={ast_guard}"

    def _m_calibration(st: dict[str, Any]) -> tuple[SubsystemStatus, str]:
        if explicit_calib is not None:
            st["calibration_engine"] = explicit_calib
            return SubsystemStatus.READY, "injected=True"
        if not enable_calibrated_thresholds:
            st["calibration_engine"] = None
            return SubsystemStatus.DISABLED, "disabled_in_config"
        calib_candidates = (base_dir / "calibration_artifact.json", base_dir / "calibration.json")
        calib_file = next((p for p in calib_candidates if p.exists()), None)
        if calib_file is None and base_dir.resolve() == resolve_atlas_data_root().resolve():
            alt = canonical_artifact_path()
            if alt is not None and Path(alt).exists():
                calib_file = Path(alt)
        cal = CalibrationEngine(artifact_path=calib_file, enabled=True)
        cal_loaded = getattr(cal, "calibrator", None) is not None
        cal_bounds = getattr(getattr(cal, "calibrator", None), "by_type", {}) or {}
        pub_types = sorted(k for k, v in cal_bounds.items() if v and v.get("is_published"))
        st["calibration_engine"] = cal
        cal_state = "CALIBRATED" if pub_types else "UNPUBLISHED_BOOTSTRAP"
        return (
            SubsystemStatus.READY,
            f"loaded={cal_loaded} published_types={pub_types} cal_state={cal_state}",
        )

    def _m_hipporag(st: dict[str, Any]) -> tuple[SubsystemStatus, str]:
        ppr_status, ppr_detail = st.get("ppr_state", ("DISABLED", "disabled_in_config"))
        if ppr_status == "READY":
            return SubsystemStatus.READY, ppr_detail
        return SubsystemStatus.DISABLED, ppr_detail

    def _m_shadow(st: dict[str, Any]) -> tuple[SubsystemStatus, str]:
        sw = explicit_sw
        if sw is None and cfg.shadow_worker_enabled:
            # OmniRouteShadowWorker.__init__ rejestruje w orkiestratorze
            # asynchroniczny self._extract_spo; NIE nadpisujemy go wersja _sync.
            sw = OmniRouteShadowWorker(orchestrator=st["orchestrator"])
        st["shadow_worker"] = sw
        if sw is None:
            return SubsystemStatus.DISABLED, "disabled_in_config"
        q_max = getattr(getattr(sw, "turn_queue", None), "maxsize", 1000)
        return SubsystemStatus.READY, f"queue_max={q_max}"

    def _m_mnemosyne(st: dict[str, Any]) -> tuple[SubsystemStatus, str]:
        if not ingest_mnemosyne_on_start:
            st["pending_mnemosyne_sync"] = None
            return SubsystemStatus.DISABLED, "ingest_mnemosyne_on_start=False"
        mnemo_db, mem_md = _resolve_mnemosyne_paths(base_dir)
        ingester = MnemosyneIngestEngine(db_path=mnemo_db, memory_md_path=mem_md)
        has_db = mnemo_db.exists() and os.access(mnemo_db, os.R_OK)
        if has_db:
            probe_res = probe_mnemosyne_db_readonly(mnemo_db)
            st["mnemo_info"] = probe_res
            if not probe_res.get("qc_ok", False):
                raise RuntimeError(f"Mnemosyne DB quick_check failed: {mnemo_db}")
            get_mnemosyne_federated_searcher(db_path=mnemo_db)._ensure_initialized()
        if not has_db and not ingester.is_available:
            st["pending_mnemosyne_sync"] = None
            return SubsystemStatus.DISABLED, "mnemosyne.db absent"
        st["pending_mnemosyne_sync"] = (mnemo_db, mem_md)
        return SubsystemStatus.RECONCILING, "sync_queued_post_listen"

    dag.add(ComponentSpec("airgapped_env", SubsystemTier.MANDATORY, (), _m_airgap))
    dag.add(ComponentSpec("artifact_manifest", SubsystemTier.MANDATORY, ("airgapped_env",), _m_manifest))
    dag.add(ComponentSpec("kv_store", SubsystemTier.MANDATORY, ("airgapped_env",), _m_kv))
    dag.add(ComponentSpec("graph_store", SubsystemTier.MANDATORY, ("kv_store",), _m_graph))
    dag.add(ComponentSpec("vector_engine", SubsystemTier.MANDATORY, ("artifact_manifest", "kv_store"), _m_vector))
    dag.add(ComponentSpec("l0_ttt", SubsystemTier.MANDATORY, ("kv_store",), _m_ttt))
    dag.add(ComponentSpec("l1_jepa", SubsystemTier.MANDATORY, ("kv_store", "l0_ttt"), _m_jepa))
    dag.add(
        ComponentSpec(
            "cognitive_core",
            SubsystemTier.MANDATORY,
            ("kv_store", "graph_store", "vector_engine", "l0_ttt", "l1_jepa"),
            _m_core,
        )
    )
    dag.add(ComponentSpec("calibration_engine", SubsystemTier.OPTIONAL, ("cognitive_core",), _m_calibration))
    dag.add(ComponentSpec("hipporag_ppr", SubsystemTier.OPTIONAL, ("graph_store", "cognitive_core"), _m_hipporag))
    dag.add(ComponentSpec("shadow_worker", SubsystemTier.OPTIONAL, ("cognitive_core",), _m_shadow))
    dag.add(ComponentSpec("mnemosyne_bridge", SubsystemTier.OPTIONAL, ("cognitive_core",), _m_mnemosyne))

    health, state = dag.run({}, allow_degraded=eff_allow_degraded)

    engine = state["engine"]
    daemon = daemon_cls(
        socket_path=socket_path,
        pid_path=pid_path,
        engine=engine,
        graph_client=engine.graph,
        latent_buffer=engine.latent,
        orchestrator=state["orchestrator"],
        shadow_worker=state.get("shadow_worker"),
        causal_engine=state["causal_engine"],
        active_sensing=state["active_sensing"],
        gossip=None,
        calibration_engine=state.get("calibration_engine"),
        enable_calibrated_thresholds=enable_calibrated_thresholds,
        hot_buffer=state["hot_buffer"],
        write_path=state["write_path"],
    )
    # HotBufferPolicy is intentionally falsey while empty (__len__ == 0), so
    # daemon.__init__ may allocate a fallback despite receiving the injected one.
    # Rebind the single boot-owned instance across the engine and daemon graph.
    daemon.hot_buffer = state["hot_buffer"]
    daemon._hot_kv_buffer = state["hot_buffer"]
    engine.hot_buffer = state["hot_buffer"]
    daemon._boot_health = health
    daemon._mnemo_info = dict(state.get("mnemo_info") or {})
    daemon.boot_validation = health.to_boot_validation_dict(mnemosyne=daemon._mnemo_info)
    daemon._needs_vector_reconcile = bool(state.get("needs_vector_reconcile", False))
    daemon._pending_mnemosyne_sync = state.get("pending_mnemosyne_sync")
    try:
        mem_dir = base_dir.parent / "memories"
        if mem_dir.exists():
            md_files = [f for f in mem_dir.glob("*.md") if not f.name.endswith(".lock")]
            if md_files:
                daemon._last_memory_md_mtime = max(f.stat().st_mtime for f in md_files)
    except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
        log_event("server.boot_builder", "DEBUG", "memory.md mtime scan skipped: %s", exc)
        daemon._last_memory_md_mtime = time.time()
    return daemon

def _coerce_intent_rows(raw: Any) -> list[Any]:
    """Normalizes a dangling-intent listing payload into a list (defensive, loud on surprises)."""
    if raw is None:
        return []
    if isinstance(raw, (list, tuple)):
        return list(raw)
    log_event(
        "server.boot",
        "WARNING",
        "[BOOT:SAGA_REAP] Unexpected dangling-intent payload type: %s",
        type(raw).__name__,
    )
    return []


def _intent_tx_ids(rows: Any) -> list[str]:
    """Extracts non-empty tx ids from a dangling-intent listing payload."""
    ids: list[str] = []
    for row in _coerce_intent_rows(rows):
        tx_id = str(row.get("tx_id") or "").strip() if hasattr(row, "get") else str(row or "").strip()
        if tx_id:
            ids.append(tx_id)
    return ids


def _run_public_kv_coro(coro_fn: Any) -> Any:
    """Awaits a PUBLIC async KV method in a private loop (never kv._tx_repo/_ensure_conn)."""
    try:
        asyncio.get_running_loop()
    except RuntimeError as no_loop_exc:
        log_event(
            "server.boot",
            "DEBUG",
            "[BOOT:SAGA_REAP] no running loop (%r); awaiting public KV call via asyncio.run",
            no_loop_exc,
        )
    else:
        log_event(
            "server.boot",
            "WARNING",
            "[BOOT:SAGA_REAP] Running event loop detected; public async KV call deferred",
        )
        return None
    return asyncio.run(coro_fn())


def _list_dangling_intent_ids(kv_store: Any) -> list[str]:
    """Enumerates PENDING transaction intents through the PUBLIC KV API only."""
    sync_fn = getattr(kv_store, "get_dangling_intents_sync", None)
    if callable(sync_fn):
        return _intent_tx_ids(sync_fn())
    async_fn = getattr(kv_store, "get_dangling_intents", None)
    if not callable(async_fn):
        log_event(
            "server.boot",
            "WARNING",
            "[BOOT:SAGA_REAP] KV store exposes no public dangling-intent listing; reap skipped",
        )
        return []
    return _intent_tx_ids(_run_public_kv_coro(async_fn))


def _mark_dangling_intent(kv_store: Any, tx_id: str, reason: str) -> bool:
    """Marks one dangling PENDING intent FAILED through the public KV surface."""
    marker = getattr(kv_store, "mark_intent_failed_sync", None)
    if callable(marker):
        try:
            return bool(marker(tx_id, reason))
        except InvariantViolation as trap_exc:
            # ATLAS_STRICT_WRITE_TRAP blocks boot.py as a direct KV writer; the
            # public async API performs the same saga transition without the trap.
            log_event(
                "server.boot",
                "WARNING",
                "[BOOT:SAGA_REAP] sync marker blocked by write trap for tx %s (%s); falling back to public async API",
                tx_id,
                trap_exc,
            )
    async_marker = getattr(kv_store, "mark_intent_failed", None)
    if callable(async_marker):
        _run_public_kv_coro(lambda: async_marker(tx_id, reason))
        return True
    log_event(
        "server.boot",
        "WARNING",
        "[BOOT:SAGA_REAP] KV store exposes no public intent-failure marker; tx %s left PENDING",
        tx_id,
    )
    return False


def reap_dangling_pending_intents(
    kv_store: Any,
    *,
    reason: str = "boot_orphan_reaped",
) -> int:
    """Marks any orphaned PENDING transaction intents in transaction_intent_log as FAILED on boot."""
    if kv_store is None:
        return 0
    reaped = 0
    try:
        for tx_id in _list_dangling_intent_ids(kv_store):
            if _mark_dangling_intent(kv_store, tx_id, reason):
                reaped += 1
    except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
        log_event(
            "server.boot",
            "WARNING",
            "[BOOT:SAGA_REAP] Failed reaping dangling PENDING intents: %r",
            exc,
            fields={"reaped_intents": reaped, "reason": reason, "error_type": type(exc).__name__},
        )
        return reaped

    if reaped > 0:
        log_event(
            "server.boot",
            "WARNING",
            "[BOOT:SAGA_REAP] Reaped %d dangling PENDING intent(s) -> FAILED",
            reaped,
            fields={"reaped_intents": reaped, "reason": reason},
        )
    else:
        log_event(
            "server.boot",
            "INFO",
            "[BOOT:SAGA_REAP] Checked transaction_intent_log: 0 dangling PENDING intents",
            fields={"reaped_intents": 0, "reason": "clean"},
        )
    return reaped





_PROCESS_INITIALIZED: bool = False


def _load_env_defaults() -> None:
    env_file = resolve_hermes_home() / "atlas.env"
    if not env_file.is_file():
        return
    try:
        for raw_line in env_file.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k_clean = k.strip()
            v_clean = v.strip().strip('"').strip("'")
            if k_clean and k_clean not in os.environ:
                os.environ[k_clean] = v_clean
    except OSError as exc:
        log_event("runtime.boot", "DEBUG", "atlas.env read skipped: %s", exc)


def _hydrate_spec_resources() -> None:
    res_dir = Path(__file__).resolve().parents[1] / "spec" / "resources"
    assets = LanguageAssetManager.get_instance()
    lang_dir = res_dir / "lang"
    for lang in ("pl", "en"):
        sw_file = lang_dir / f"stopwords_{lang}.txt"
        if sw_file.is_file():
            words = [
                ln.strip() for ln in sw_file.read_text(encoding="utf-8").splitlines()
                if ln.strip() and not ln.strip().startswith("#")
            ]
            assets.hydrate_stopwords(lang, words)
    ph_file = lang_dir / "phatic_tokens_pl.json"
    if ph_file.is_file():
        ph_data = native_json.loads(ph_file.read_text(encoding="utf-8"))
        if isinstance(ph_data, dict):
            assets.hydrate_phatic_tokens("pl", ph_data.get("trivial", []), ph_data.get("continuation", []))
    ik_file = lang_dir / "intent_keywords_pl.json"
    if ik_file.is_file():
        ik_data = native_json.loads(ik_file.read_text(encoding="utf-8"))
        if isinstance(ik_data, dict):
            assets.hydrate_intent_keywords("pl", ik_data.get("keywords", []))
        elif isinstance(ik_data, list):
            assets.hydrate_intent_keywords("pl", ik_data)

    profiles: dict[str, dict[str, Any]] = {}
    for pdir in (res_dir / "profiles", resolve_atlas_data_root() / "profiles"):
        if not pdir.is_dir():
            continue
        for pf in sorted(pdir.glob("*.json")):
            try:
                loaded = native_json.loads(pf.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    profiles[pf.stem] = loaded
            except (OSError, ValueError, TypeError) as exc:
                log_event("runtime.boot", "WARNING", "Failed loading domain profile %s: %s", pf, exc)
    if profiles:
        DomainProfileRegistry.get_instance().hydrate_profiles(profiles)


def probe_mnemosyne_db_readonly(mnemo_db: Path) -> dict[str, Any]:
    """Reads Mnemosyne SQLite integrity and table counts strictly in read-only URI mode."""
    out: dict[str, Any] = {"exists": False, "tables": {}, "qc_ok": False}
    try:
        with sqlite3.connect(f"file:{mnemo_db}?mode=ro", uri=True, timeout=2.0) as m_conn:
            qc = str((m_conn.execute("PRAGMA quick_check").fetchone() or [""])[0]).lower()
            existing_tbls = {
                str(r[0])
                for r in m_conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            }
            tbl_counts: dict[str, int] = {}
            for t_name in ("memoria_facts", "gists", "working_memory", "facts", "consolidated_facts"):
                if t_name in existing_tbls:
                    tbl_counts[t_name] = int(m_conn.execute(f"SELECT COUNT(*) FROM {t_name}").fetchone()[0])
            out["exists"] = True
            out["tables"] = tbl_counts
            out["qc_ok"] = qc == "ok"
    except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
        log_event("runtime.boot", "WARNING", "probe_mnemosyne_db_readonly error: %s", exc)
    return out


def initialize_process_bindings(*, force: bool = False) -> None:
    """Hydrates env/resources, binds all Ring 0 DI slots, and loads native C++23 kernels."""
    global _PROCESS_INITIALIZED
    if _PROCESS_INITIALIZED and not force:
        return
    _load_env_defaults()
    reset_config()
    _hydrate_spec_resources()
    bind_telemetry_sink(EngineTelemetrySink())
    bind_calibration_source(TelemetryCalibrationSource(get_default_engine()))
    bind_checkpoint_store(_substrate_checkpoints._DEFAULT_CHECKPOINT_STORE)
    ensure_cpp23_loaded()
    bind_telemetry_probes(
        get_hipporag_telemetry=get_hipporag_telemetry,
        get_stiefel_projector=get_stiefel_projector,
        resolve_encoder_backend=resolve_encoder_backend,
        load_vector_backend=load_vector_backend,
        reconcile_vector_index_with_kv=reconcile_vector_index_with_kv,
        resolve_model_dir=resolve_model_dir,
        get_cpp23_lib=get_cpp23_lib,
        get_mnemosyne_federated_searcher=get_mnemosyne_federated_searcher,
        resolve_default_mnemosyne_db_path=resolve_default_mnemosyne_db_path,
        probe_mnemosyne_db=probe_mnemosyne_db_readonly,
        contains_tool_or_ouroboros_noise=_probe_ouroboros,
    )
    _PROCESS_INITIALIZED = True

