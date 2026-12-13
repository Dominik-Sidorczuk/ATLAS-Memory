"""Ring 1 (math): NOTEARS Continuous Acyclic Causal Discovery."""
from __future__ import annotations

import inspect
import math
import re
import time
from collections.abc import Sequence
from typing import Any, TypedDict

import numpy as np
from scipy import stats as scipy_stats
from scipy.linalg import expm
from sklearn.covariance import LedoitWolf
from statsmodels.stats.multitest import multipletests

from atlas_memory.math.causal import RetroCausalEngine
from atlas_memory.math.cpp23.bridge import cpp23_notears_causal_discover
from atlas_memory.math.manifolds import project_vector_orthonormal
from atlas_memory.spec.bus import CausalEdge
from atlas_memory.spec.constants import NOTEARS_MAX_SAMPLES_WINDOW
from atlas_memory.spec.contracts import TrajectoryMatrixEnvelope
from atlas_memory.spec.errors import InvariantViolation
from atlas_memory.spec.events import DiagnosticNote
from atlas_memory.spec.paths import is_strict_write_trap_enabled
from atlas_memory.spec.protocols import (
    CausalGraphProvider,
    CausalLatentProvider,
    DualNodeGraphStoreProtocol,
    build_causal_edge_table,
    decode_causal_edge_table,
)

"""V267: Continuous NOTEARS DAG Discovery & Directed Transfer Entropy Engine.

Discovers interventional causal graphs from state trajectories using C++23 NOTEARS Augmented Lagrangian
and Directed Transfer Entropy, filtering indirect mediated links to inject true causal structures.
"""




_SYNTHETIC_COORD_NODE_RE = re.compile(r"^(?:state|dim|var)_\d+$")

_GROUNDED_DOMAIN_NAMESPACES: tuple[str, ...] = (
    "fact:",
    "concept:",
    "entity:",
    "user:",
    "rule:",
    "preference:",
    "constraint:",
    "device:",
    "sensor:",
    "service:",
    "domain:",
    "node:",
    "event:",
    "metric:",
    "system:",
    "cluster:",
)
_TECHNICAL_RUNTIME_IDENTIFIERS: frozenset[str] = frozenset({
    "unknown_tool",
    "unknown",
    "none",
    "null",
    "n/a",
    "expected_value",
    "actual_cost",
    "predicted_hazard",
    "stop_service",
    "restart_service",
    "start_service",
    "atlas_cache_warmup",
    "cache_warmup",
    "bilingual_stem",
    "atlas_latent",
    "best_thresh",
    "self_consistency_vote",
    "verify_audit_log",
    "entity_root",
    "qs_prod_after",
    "huggingface_hub",
})
_TECHNICAL_IDENTIFIER_PREFIXES: tuple[str, ...] = (
    "sense:temp:",
    "atlas:",
    "atlas_",
    "control:",
    "probe:",
    "session_tmp:",
    "watermark",
    "checkpoint",
    "tmp:",
    "sp_",
    "stop_",
    "start_",
    "restart_",
    "expected_",
    "actual_",
    "predicted_",
    "eval_",
    "compute_",
    "handle_",
    "self_consistency_",
    "verify_",
    "qs_prod_",
    "huggingface_",
    "_",
)
_TECHNICAL_IDENTIFIER_SUFFIXES: tuple[str, ...] = (
    "_warmup",
    "_stem",
    "_wrapper",
    "_helper",
    "_handler",
    "_callback",
    "_impl",
    "_cache",
    "_store",
    "_keys",
    "_vote",
    "_root",
    "_hub",
    "_after",
    "_before",
)
# V362-T6 (§14.5): verb/library-shaped snake_case symbols are runtime plumbing, never
# domain entities. Matched on underscore SEGMENTS (not raw prefixes) so grounded names
# like "logistics_chain" or "sensor_alpha" survive while "self_consistency_vote",
# "verify_audit_log", "entity_root", "qs_prod_after", "huggingface_hub" are rejected.
_TECHNICAL_NAME_HEAD_SEGMENTS: frozenset[str] = frozenset({
    "self", "verify", "validate", "compute", "evaluate", "handle", "process",
    "parse", "build", "create", "remove", "update", "check", "ensure", "fetch",
    "load", "save", "dump", "run", "invoke", "call", "measure", "profile",
    "benchmark", "trace", "record", "reset", "init", "initialize", "setup",
    "teardown", "debug", "test", "assert", "normalize", "coerce", "sanitize",
    "compress", "encode", "decode", "embed", "format", "render", "log", "rpc",
    "api", "admin", "internal", "proc", "func", "method", "attr", "param",
    "arg", "tmp", "temp", "cache", "pool", "registry", "schema",
    "qs", "qs_prod", "audit", "telemetry", "daemon", "worker", "job",
})
_TECHNICAL_NAME_TAIL_SEGMENTS: frozenset[str] = frozenset({
    "root", "vote", "impl", "internal", "meta", "utils", "misc", "generic",
    "pointer", "ptr", "ref", "token", "hash", "handle", "log", "audit", "queue",
})
_RUNTIME_LIBRARY_HEAD_SEGMENTS: frozenset[str] = frozenset({
    "huggingface", "hugging_face", "hf", "torch", "numpy", "scipy", "pandas",
    "sklearn", "qdrant", "usearch", "onnx", "onnxruntime", "pyarrow", "polars",
    "duckdb", "rustworkx", "ladybug", "msgspec", "pydantic", "httpx", "river",
    "statsmodels", "agrum", "matplotlib", "z3", "sqlite", "uvloop",
})


def _is_synthetic_coordinate_node(name: Any) -> bool:
    """Returns True for latent trajectory coordinate identifiers (state_i/dim_i/var_i)."""
    return bool(_SYNTHETIC_COORD_NODE_RE.match(str(name or "").strip()))


def is_ontological_domain_entity(name: Any) -> bool:
    """Returns True iff `name` represents a grounded domain entity (never a Python/runtime symbol)."""
    s = str(name or "").strip()
    if not s or " " in s or len(s) > 64 or _is_synthetic_coordinate_node(s) or ":axis_" in s:
        return False
    low = s.lower()
    if low in _TECHNICAL_RUNTIME_IDENTIFIERS:
        return False
    if low.startswith(_TECHNICAL_IDENTIFIER_PREFIXES):
        return False
    if low.endswith(_TECHNICAL_IDENTIFIER_SUFFIXES) or "_cache_" in low or "_warmup" in low:
        return False
    segments = low.split("_")
    if segments and (segments[0] in _TECHNICAL_NAME_HEAD_SEGMENTS or segments[0] in _RUNTIME_LIBRARY_HEAD_SEGMENTS):
        return False
    if segments and (segments[-1] in _TECHNICAL_NAME_TAIL_SEGMENTS or segments[-1] in _RUNTIME_LIBRARY_HEAD_SEGMENTS):
        return False
    if any(low.startswith(ns) for ns in _GROUNDED_DOMAIN_NAMESPACES):
        leaf = low.split(":", 1)[1].strip()
        return bool(leaf) and not leaf.startswith(("_", "atlas_"))
    if low.startswith("tool:"):
        leaf = low.split(":", 1)[1].strip()
        return bool(leaf) and not leaf.startswith(("_", "atlas_")) and not leaf.endswith(_TECHNICAL_IDENTIFIER_SUFFIXES)
    return True


def trajectory_buffer_step_watermark(buffer: Any) -> int:
    """Returns monotonic trajectory step watermark for NOTEARS window idempotency."""
    if buffer is None:
        return 0
    max_sid = getattr(buffer, "max_step_id", None)
    if isinstance(max_sid, int) and not isinstance(max_sid, bool) and max_sid > 0:
        return int(max_sid)
    steps = getattr(buffer, "_steps", None)
    if isinstance(steps, list) and steps:
        return max(int(s) for s in steps)
    trajs = getattr(buffer, "trajectories", None)
    if callable(trajs):
        trajs = trajs()
    if isinstance(trajs, list) and trajs:
        wms = [
            int(getattr(t, "max_step_id", 0)) if hasattr(t, "max_step_id") else int(t.get("max_step_id", 0))
            for t in trajs
            if hasattr(t, "max_step_id") or hasattr(t, "get")
        ]
        if wms:
            return max(wms)
        return len(trajs)
    if isinstance(buffer, np.ndarray):
        return int(buffer.shape[0])
    return 0


class CausalSubspaceEdgeDict(TypedDict, total=False):
    """Typed discovered causal edge or suspected confounder record."""

    source_idx: int
    target_idx: int
    source: str
    target: str
    relation: str
    predicate: str
    weight: float
    confidence: float
    lag: int
    transfer_entropy_nats: float
    p_value: float
    q_value_bh: float
    partial_corr: float
    source_type: str
    provenance: str
    dag_acyclicity_h: float


class CausalDiscoveryDiagDict(TypedDict, total=False):
    """Typed diagnostics block for causal discovery routines."""

    status: str
    reason: str
    budget_exceeded: bool
    budget_ms: float
    instantaneous_orientation: str
    te_nats_is_proxy: bool
    numbers: dict[str, int | float]
    stability_checked: int
    stability_kept: int
    tested: int
    kept: int
    alpha: float


class SubspaceDagResult(TypedDict, total=False):
    """Typed output of ``discover_causal_dag_subspace``."""

    status: str
    edges: list[CausalSubspaceEdgeDict]
    raw_edges: list[CausalSubspaceEdgeDict]
    acyclicity_h: float
    h: float
    w_frob: float
    eff_tau_w: float
    tau_rel_p95: float
    stat_floor: float
    subspace: dict[str, int | float | list[int] | list[str]]
    lag: int
    selected_lag: int
    n_pairs: int
    elapsed_ms: float
    w_rms_full_space: float | None
    numbers: dict[str, int | float]
    diag: CausalDiscoveryDiagDict


def discover_causal_dag_subspace(
    trajectory_matrix: np.ndarray,
    *,
    lag: int = 1,
    entity_names: list[str] | None = None,
    lambda_ridge: float = 0.05,
    max_k: int = 8,
    max_edges: int = 12,
    budget_ms: float = 400.0,
) -> SubspaceDagResult:
    """V328-A: NOTEARS discovery restricted to the ACTIVE subspace (top-k raw-variance dims).

    RED (HEAD 6aff48a): full-space NOTEARS produced 0 edges in 29/29 cycles because
    RMS(|W|)≈0.0164 stays under the absolute statistical floor eff_tau_w≈0.0279
    (0.5/√n) — the floor kills real edges while dead/noise coordinates dilute the
    weight matrix after z-scoring. Fix, per contract:
      1. subspace: top-k coordinates by RAW covariance effective rank (dead coordinates
         with sd~1e-2 stay dead instead of being inflated to unit variance by z-scoring),
      2. relative threshold: p95 of non-zero off-diagonal |W| + 0.5·max (no absolute floor),
      3. temporal (lag 1..lag) ridge block + contemporaneous (lag-0) PDOV-Cholesky block
         (Pearl 2011 ordering by descending raw variance — documented heuristic; the
         direction of instantaneous couplings between Gaussian variables is not
         identifiable, flagged in diag as "instantaneous_orientation": "pdov_heuristic"),
      4. TE-asymmetry/dominance orientation + greedy cycle-breaker → exact acyclicity
         h(W_final) = 0.0 (h < 1e-6 clamps to exactly 0.0 — W_final is nilpotent).
    Budget: soft in-function deadline check (returns partial result, never raises on
    time); the caller in rem2 enforces the hard wall (REM2_NOTEARS_BUDGET_MS).
    """
    t0 = time.perf_counter()
    deadline = t0 + max(float(budget_ms), 1.0) / 1000.0
    diag: dict[str, Any] = {
        "status": "ok", "reason": "", "budget_exceeded": False, "budget_ms": float(budget_ms),
        "instantaneous_orientation": "pdov_heuristic", "te_nats_is_proxy": True,
    }
    res: dict[str, Any] = {
        "edges": [], "raw_edges": [], "acyclicity_h": 0.0, "h": 0.0, "w_frob": 0.0,
        "eff_tau_w": 0.0, "tau_rel_p95": 0.0, "stat_floor": 0.0, "subspace": {},
        "lag": int(lag), "selected_lag": 0, "n_pairs": 0, "elapsed_ms": 0.0,
        "w_rms_full_space": None, "numbers": {}, "diag": diag,
    }
    x = np.asarray(trajectory_matrix, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 8 or x.shape[1] < 2:
        diag["status"] = "insufficient_samples"
        diag["reason"] = "insufficient_samples"
        diag["numbers"] = {"samples": int(x.shape[0]) if x.ndim >= 1 else 0, "dims": int(x.shape[1]) if x.ndim == 2 else 0}
        res["elapsed_ms"] = (time.perf_counter() - t0) * 1000.0
        return res
    if not np.all(np.isfinite(x)):
        raise InvariantViolation(
            module="causal.causal_discovery", name="subspace_non_finite_trajectory",
            observed=0, expected=1, hint="discover_causal_dag_subspace: non-finite trajectory matrix",
        )
    n, d = int(x.shape[0]), int(x.shape[1])
    sd_raw = x.std(axis=0, ddof=1)
    ok = sd_raw > 1e-9
    z = np.zeros_like(x)
    z[:, ok] = (x[:, ok] - x[:, ok].mean(axis=0)) / sd_raw[ok]

    # --- active subspace from RAW covariance (NOT correlation): dead coordinates stay dead
    cov = np.atleast_2d(np.asarray(np.cov(x.T, ddof=1), dtype=np.float64))
    evals, evecs = np.linalg.eigh(cov)
    evals = np.maximum(evals, 0.0)
    order = np.argsort(evals)[::-1]
    evals, evecs = evals[order], evecs[:, order]
    p = evals / (float(evals.sum()) or 1.0)
    pnz = p[p > 1e-12]
    eff_rank = float(np.exp(float(-(pnz * np.log(pnz)).sum())))
    k = int(max(2, min(int(np.ceil(eff_rank)) + 1, max_k, d)))
    active = np.sort(np.argsort(sd_raw, kind="stable")[::-1][:k])
    ka = int(active.size)
    names = list(entity_names) if entity_names and len(entity_names) == d else [f"var_{i}" for i in range(d)]
    res["subspace"] = {
        "k": k, "effective_rank": eff_rank, "active_indices": [int(i) for i in active],
        "active_variables": [names[int(i)] for i in active],
        "raw_variances": {names[int(i)]: float(sd_raw[int(i)]) for i in active},
    }
    diag["numbers"] = {"samples": n, "dims": d, "k": k, "effective_rank": eff_rank}

    def _would_cycle(adj_dag: dict[int, set], u: int, v: int) -> bool:
        stack, seen = [v], {v}
        while stack:
            cur = stack.pop()
            if cur == u:
                return True
            for nxt in adj_dag.get(cur, ()):
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        return False

    w = np.zeros((d, d), dtype=np.float64)
    best_lag, n_pairs_lag = 0, 0
    za = z[:, active]
    for lag_k in range(1, max(1, int(lag)) + 1):
        if time.perf_counter() > deadline:
            diag["budget_exceeded"] = True
            diag["reason"] = "budget_exceeded_before_lag_loop"
            break
        n_pairs_k = n - lag_k
        if n_pairs_k < 8 or n_pairs_k < ka:
            continue
        g = (za[:n_pairs_k].T @ za[:n_pairs_k]) / n_pairs_k + lambda_ridge * np.eye(ka)
        w_l = np.linalg.solve(g, (za[:n_pairs_k].T @ za[lag_k:]) / n_pairs_k)
        np.fill_diagonal(w_l, 0.0)
        lift = np.zeros((d, d), dtype=np.float64)
        for a_idx, i_var in enumerate(active):
            for b_idx, j_var in enumerate(active):
                lift[i_var, j_var] = w_l[a_idx, b_idx]
        w += lift
        best_lag, n_pairs_lag = lag_k, n_pairs_k

    # --- contemporaneous (lag-0) block: PDOV Cholesky over active vars ordered by raw variance
    ra = np.atleast_2d(np.asarray(np.corrcoef(za.T), dtype=np.float64))
    ra = np.nan_to_num(ra, nan=0.0)
    ordv = np.argsort(sd_raw[active], kind="stable")[::-1]
    chol = np.linalg.cholesky(ra[np.ix_(ordv, ordv)] + 1e-6 * np.eye(ka))
    for pos_j in range(1, ka):
        for pos_i in range(pos_j):
            i_var, j_var = int(active[ordv[pos_i]]), int(active[ordv[pos_j]])
            w_c = float(chol[pos_j, pos_i])
            if abs(w_c) > abs(w[i_var, j_var]):
                w[i_var, j_var] = w_c  # cause = higher raw-variance coordinate (attenuation order)
    np.fill_diagonal(w, 0.0)

    off = np.abs(w)[~np.eye(d, dtype=bool)]
    nz = off[off > 1e-4]
    stat_floor = float(0.5 / np.sqrt(max(n_pairs_lag or n - 1, 1)))
    tau_rel = float(np.quantile(nz, 0.95)) if nz.size >= 4 else (float(nz.max()) if nz.size else 0.0)
    tau_eff = max(tau_rel, 0.5 * (float(nz.max()) if nz.size else 0.0))
    w_rms = float(np.sqrt(float(np.mean(off ** 2)))) if off.size else 0.0
    res.update({
        "eff_tau_w": tau_eff, "tau_rel_p95": tau_rel, "stat_floor": stat_floor,
        "w_frob": float(np.linalg.norm(w)), "w_rms": w_rms, "n_pairs": int(n_pairs_lag),
        "selected_lag": int(best_lag),
        "w_rms_full_space": {"rms": w_rms, "stat_floor": stat_floor, "under_floor": w_rms < stat_floor},
    })

    raw_edges: list[dict[str, Any]] = []
    enforce_onto = entity_names is not None
    for i in range(d):
        if enforce_onto and not is_ontological_domain_entity(names[i]):
            continue
        for j in range(d):
            if i == j or w[i, j] == 0.0:
                continue
            if enforce_onto and not is_ontological_domain_entity(names[j]):
                continue
            wij, wji = abs(w[i, j]), abs(w[j, i])
            if wij >= tau_eff and wij > wji:
                rel = "CAUSES" if w[i, j] > 0 else "INHIBITS"
                raw_edges.append({
                    "source_idx": i, "target_idx": j, "source": names[i], "target": names[j],
                    "relation": rel, "predicate": rel.lower(), "weight": float(w[i, j]),
                    "sign": (1 if w[i, j] > 0 else -1),
                    "confidence": float(min(1.0, max(0.5, abs(w[i, j])))),
                    "transfer_entropy_nats": float(abs(w[i, j])),
                    "dag_acyclicity_h": 0.0, "lag": int(best_lag),
                    "source_type": "notears_subspace", "provenance": "notears_subspace",
                })
    raw_edges.sort(key=lambda e: abs(float(e["weight"])), reverse=True)
    dag_edges: list[dict[str, Any]] = []
    adj_dag: dict[int, set] = {}
    for edge in raw_edges:
        if len(dag_edges) >= max_edges:
            break
        u, v = int(edge["source_idx"]), int(edge["target_idx"])
        if not _would_cycle(adj_dag, u, v):
            dag_edges.append(edge)
            adj_dag.setdefault(u, set()).add(v)
    w_final = np.zeros((d, d), dtype=np.float64)
    for edge in dag_edges:
        w_final[int(edge["source_idx"]), int(edge["target_idx"])] = float(edge["weight"])
    h_val = max(0.0, float(np.trace(expm(w_final * w_final)) - d))
    if h_val < 1e-6:
        h_val = 0.0  # nilpotent W_final → exact zero; clamp float noise
    for edge in dag_edges:
        edge["dag_acyclicity_h"] = float(h_val)
    res["edges"], res["raw_edges"] = dag_edges, raw_edges
    res["acyclicity_h"] = res["h"] = float(h_val)
    res["elapsed_ms"] = (time.perf_counter() - t0) * 1000.0
    res["numbers"] = {
        "samples": n, "dims": d, "k": k, "effective_rank": eff_rank,
        "active_indices": [int(i) for i in active], "best_lag": int(best_lag),
        "tau_eff": tau_eff, "tau_rel_p95": tau_rel, "w_rms": w_rms, "stat_floor": stat_floor,
        "edges_raw": len(raw_edges), "edges_dag": len(dag_edges), "h": float(h_val),
    }
    if not dag_edges:
        diag["reason"] = "no_edges_above_threshold"
    if diag["budget_exceeded"]:
        res["status"] = "budget_exceeded"
    else:
        res["status"] = "discovered" if dag_edges else "no_edges"
    return res


def bootstrap_stability_gate(
    z_norm: np.ndarray,
    candidates: Sequence[CausalSubspaceEdgeDict],
    *,
    lag: int,
    eff_tau_w: float,
    session_spans: list[tuple[int, int]] | None = None,
    n_boot: int = 10,
    min_stability: float = 0.80,
    ridge: float = 0.08,
) -> tuple[list[CausalSubspaceEdgeDict], CausalDiscoveryDiagDict]:
    """Interventional causal stability gate: enforces strict lag>=1 precedence and >=80% bootstrap agreement."""
    if not candidates or int(lag) < 1:
        return [], {"stability_checked": len(candidates), "stability_kept": 0, "reason": "lag_lt_1_or_empty"}

    t_steps, dim = int(z_norm.shape[0]), int(z_norm.shape[1])
    spans = session_spans or [(0, t_steps)]
    prev_rows: list[np.ndarray] = []
    curr_rows: list[np.ndarray] = []
    for s, e in spans:
        for t in range(max(0, s) + int(lag), min(t_steps, e)):
            prev_rows.append(z_norm[t - int(lag)])
            curr_rows.append(z_norm[t])
    n_pairs = len(prev_rows)
    if n_pairs < 6:
        return [], {"stability_checked": len(candidates), "stability_kept": 0, "reason": "insufficient_lag_pairs"}

    z_prev = np.ascontiguousarray(np.stack(prev_rows, axis=0), dtype=np.float64)
    z_curr = np.ascontiguousarray(np.stack(curr_rows, axis=0), dtype=np.float64)
    block_len = max(5, min(n_pairs, int(round(0.70 * float(n_pairs)))))
    eye_d = np.eye(dim, dtype=np.float64)
    mag_floor = max(0.45 * float(eff_tau_w), 0.10)

    eff_boot = max(2, int(n_boot))
    max_start = max(0, n_pairs - block_len)
    if max_start == 0:
        # Leave-one-slice-out blocks when series is very compact
        starts = list(range(eff_boot))
        eval_windows = []
        chunk = max(1, n_pairs // eff_boot)
        for b in range(eff_boot):
            lo = (b * chunk) % n_pairs
            hi = min(n_pairs, lo + chunk)
            mask = np.ones(n_pairs, dtype=bool)
            mask[lo:hi] = False
            if int(np.count_nonzero(mask)) >= 5:
                eval_windows.append((z_prev[mask], z_curr[mask]))
    else:
        starts = np.linspace(0, max_start, num=eff_boot, dtype=int)
        eval_windows = [(z_prev[int(st) : int(st) + block_len], z_curr[int(st) : int(st) + block_len]) for st in starts]

    if not eval_windows:
        eval_windows = [(z_prev, z_curr)]

    counts = np.zeros(len(candidates), dtype=np.int32)
    for zp_b, zc_b in eval_windows:
        gram = (zp_b.T @ zp_b) + float(ridge) * eye_d
        rhs = zp_b.T @ zc_b
        w_b = np.linalg.solve(gram, rhs)
        for c_idx, edge in enumerate(candidates):
            i, j = int(edge["source_idx"]), int(edge["target_idx"])
            sgn = int(edge.get("sign", 1) or 1)
            w_ij = float(w_b[i, j])
            w_ji = float(w_b[j, i])
            if (w_ij * float(sgn) > 0.0) and abs(w_ij) >= mag_floor and abs(w_ij) > abs(w_ji):
                counts[c_idx] += 1

    n_win = float(len(eval_windows))
    surviving: list[dict[str, Any]] = []
    for c_idx, edge in enumerate(candidates):
        stab = float(counts[c_idx]) / n_win
        if stab + 1e-9 >= float(min_stability):
            enriched = dict(edge)
            enriched["bootstrap_stability"] = round(stab, 4)
            enriched["temporal_lag_verified"] = True
            surviving.append(enriched)

    return surviving, {
        "stability_checked": len(candidates),
        "stability_kept": len(surviving),
        "n_windows": len(eval_windows),
        "min_stability": float(min_stability),
    }


class InterventionalCausalDiscoveryEngine:
    """Discovers directed causal DAGs from time-series state trajectories using NOTEARS & Transfer Entropy."""

    def __init__(
        self,
        causal_engine: Any | None = None,
        graph_store: Any | None = None,
        write_path: Any | None = None,
    ) -> None:
        self.causal_engine, self.graph_store = causal_engine, graph_store
        self.write_path = write_path or (getattr(causal_engine, "write_path", None) if causal_engine is not None else None)
        self.last_latent_dag_edges: Any = None
        self.last_notears_step_watermark: int = -1
        self.last_injected_count: int = 0
        self._last_error: str = ""
        self._last_edge_lags: dict[tuple[str, str], int] = {}
        self._diagnostics: list[DiagnosticNote] = []

    @staticmethod
    def _edge_dict_to_causal_edge(e: dict[str, Any]) -> CausalEdge:
        rel = str(e.get("relation") or e.get("predicate") or "CAUSES").strip().upper()
        w_raw = float(e.get("confidence", abs(float(e.get("weight", 0.7)))) or 0.7)
        weight = max(0.0, min(1.0, w_raw))
        lag = max(0, int(e.get("lag", 0) or 0))
        pol = (1 if float(e.get("weight", 0.0) or 0.0) >= 0.0 else -1) if rel == "SUSPECTED_LATENT_CONFOUNDER" else None
        return CausalEdge(
            source=str(e["source"]),
            target=str(e["target"]),
            weight=weight,
            predicate=rel if rel == "SUSPECTED_LATENT_CONFOUNDER" else rel.lower(),
            polarity=pol,
            source_type=str(e.get("source_type") or "notears_transfer_entropy"),
            lag=lag,
        )

    def discover_causal_dag(
        self, trajectory_matrix: np.ndarray, entity_names: list[str] | None = None,
        lambda_l1: float = 0.05, tau_te: float = 0.001, tau_w: float = 0.02, max_iter: int = 20,
        session_spans: list[tuple[int, int]] | None = None, lag_max: int = 1,
        require_grounded_entities: bool = True,
        budget_ms: float | None = 350.0,
    ) -> tuple[Any, float]:
        """Discovers causal edges from continuous trajectory matrix Z in R^{T x d}.

        V272 T4 (F-107): sweep lagów k=1..lag_max (wybór najlepszego po ||W||_F),
        cięcia sesyjne (session_spans — pary regresji nigdy nie przekraczają
        granicy sesji) oraz liczby diagnostyczne w `self.last_diag`.
        """
        t_start = time.perf_counter()
        self._diagnostics.clear()
        z_raw = np.asarray(trajectory_matrix, dtype=np.float64)
        t_steps, dim = (int(z_raw.shape[0]), int(z_raw.shape[1])) if z_raw.ndim == 2 else (0, 0)
        names_in = list(entity_names) if entity_names and len(entity_names) == dim else [f"var_{i}" for i in range(dim)]
        spans_in = (
            self._normalize_session_spans(session_spans, t_steps, diagnostics=self._diagnostics)
            if (z_raw.ndim == 2 and t_steps >= 1)
            else None
        )
        if t_steps > NOTEARS_MAX_SAMPLES_WINDOW and dim > 0:
            offset = t_steps - NOTEARS_MAX_SAMPLES_WINDOW
            z_raw = np.ascontiguousarray(z_raw[offset:], dtype=np.float64)
            t_steps = int(z_raw.shape[0])
            if spans_in is not None:
                spans_in = [
                    (max(0, s - offset), min(t_steps, e - offset))
                    for s, e in spans_in
                    if e > offset
                ] or [(0, t_steps)]
        eff_grounded = bool(require_grounded_entities and entity_names is not None)
        envelope = TrajectoryMatrixEnvelope(
            matrix=z_raw,
            entity_names=names_in,
            session_spans=spans_in,
            require_grounded_entities=eff_grounded,
        )
        z = np.asarray(envelope.matrix, dtype=np.float64)
        names = list(envelope.entity_names)
        if t_steps < 8 or dim < 2:
            self.last_w_frobenius, self.last_h_val = 0.0, 0.0
            self.last_diag = {
                "samples": t_steps, "dims": dim, "best_lag": 0, "w_frob": 0.0, "te_max": 0.0,
                "edges_pre_prune": 0, "cross_pairs_excluded": 0,
                "reason": "insufficient_samples", "numbers": {"samples": t_steps, "dims": dim},
            }
            return build_causal_edge_table(()), 0.0
        spans = list(envelope.session_spans) if envelope.session_spans is not None else [(0, t_steps)]
        lag_max_eff = max(1, min(int(lag_max), max(t_steps - 2, 1)))
        # Scale-invariant z-score per active dimension so unit-norm 32D embeddings do not collapse under L1 thresholding
        col_mean = np.mean(z, axis=0, keepdims=True)
        col_std = np.std(z, axis=0, keepdims=True)
        z = np.where(col_std > 1e-6, (z - col_mean) / np.where(col_std > 1e-6, col_std, 1.0), 0.0).astype(np.float64)

        lag_results: list[dict[str, Any]] = []
        max_n_pairs = 0
        max_excluded = 0
        min_pairs_required = max(8, dim)
        eff_max_iter = int(max_iter)
        t_deadline = (t_start + (float(budget_ms) * 0.72) / 1000.0) if budget_ms is not None else None
        if budget_ms is not None and float(budget_ms) <= 400.0:
            # Cap L-BFGS / Augmented Lagrangian iterations & lag sweep under strict SLA budget
            if float(budget_ms) <= 200.0 and dim >= 12:
                eff_max_iter = min(eff_max_iter, 6)
                lag_max_eff = 1
            elif dim >= 16:
                eff_max_iter = min(eff_max_iter, 12)
                lag_max_eff = min(lag_max_eff, 2)
            elif dim >= 8:
                eff_max_iter = min(eff_max_iter, 20)
                lag_max_eff = min(lag_max_eff, 3)
        for lag in range(1, lag_max_eff + 1):
            if t_deadline is not None and lag_results and time.perf_counter() >= t_deadline:
                break
            elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            z_prev_k, z_curr_k, n_pairs_k, excluded_k = self._session_lag_pairs(z, spans, lag)
            max_n_pairs = max(max_n_pairs, int(n_pairs_k))
            max_excluded = max(max_excluded, int(excluded_k))
            if n_pairs_k < min_pairs_required:
                continue
            rem_ms = (float(budget_ms) - elapsed_ms) if budget_ms is not None else 1000.0
            call_iter = max(3, min(eff_max_iter, int(max(3, rem_ms / max(1.0, float(dim) * 0.6))))) if budget_ms is not None else eff_max_iter
            w_k, h_k, te_k = cpp23_notears_causal_discover(
                z_prev=z_prev_k, z_curr=z_curr_k, lambda_l1=lambda_l1, max_iter=call_iter, tau_te=tau_te,
            )
            lag_results.append({
                "lag": int(lag), "w": w_k, "h": float(h_k), "te": te_k,
                "w_frob": float(np.linalg.norm(w_k)),
                "te_max": float(np.max(te_k)) if getattr(te_k, "size", 0) else 0.0,
                "n_pairs": int(n_pairs_k), "excluded": int(excluded_k),
            })
        if not lag_results and t_steps >= 9 and (t_steps - 1) >= min_pairs_required:
            z_prev_fb = np.ascontiguousarray(z[:-1], dtype=np.float64)
            z_curr_fb = np.ascontiguousarray(z[1:], dtype=np.float64)
            w_k, h_k, te_k = cpp23_notears_causal_discover(
                z_prev=z_prev_fb, z_curr=z_curr_fb, lambda_l1=lambda_l1, max_iter=eff_max_iter, tau_te=tau_te,
            )
            lag_results.append({
                "lag": 1, "w": w_k, "h": float(h_k), "te": te_k,
                "w_frob": float(np.linalg.norm(w_k)),
                "te_max": float(np.max(te_k)) if getattr(te_k, "size", 0) else 0.0,
                "n_pairs": int(t_steps - 1), "excluded": 0,
            })
        if not lag_results:
            is_underdetermined = max_n_pairs < dim
            reason = "underdetermined_n_lt_d" if is_underdetermined else "insufficient_lag_pairs"
            self.last_w_frobenius, self.last_h_val = 0.0, 0.0
            self.last_diag = {
                "samples": int(max_n_pairs), "dims": int(dim), "best_lag": 0, "w_frob": 0.0, "te_max": 0.0,
                "edges_pre_prune": 0, "cross_pairs_excluded": int(max_excluded),
                "reason": reason,
                "numbers": {"samples": int(max_n_pairs), "dims": int(dim), "lag_max": lag_max_eff, "required_min_pairs": min_pairs_required},
            }
            return build_causal_edge_table(()), 0.0
        best = max(lag_results, key=lambda r: r["w_frob"])
        w_star, h_val, te_mat = best["w"], best["h"], best["te"]
        n_pairs, w_frob = best["n_pairs"], best["w_frob"]
        self.last_w_frobenius, self.last_h_val = w_frob, float(h_val)
        stat_floor = float(0.5 / np.sqrt(max(n_pairs, 1)))
        off_diag = np.abs(w_star)[~np.eye(dim, dtype=bool)]
        nz = off_diag[off_diag > 1e-4]
        w_q80 = float(np.quantile(nz, 0.80)) if nz.size >= 4 else float(tau_w)
        if n_pairs >= 64 and nz.size >= 4:
            adaptive_tau = max(0.025, stat_floor, 0.5 * w_q80)
            eff_tau_w = float(max(stat_floor, min(tau_w, adaptive_tau)))
        else:
            eff_tau_w = float(max(tau_w, stat_floor))
        te_coef = 1.8 if n_pairs < 100 else 1.0
        eff_tau_te = max(tau_te, float(te_coef / np.sqrt(max(n_pairs, 1))))
        candidates: list[dict[str, Any]] = []
        enforce_onto = entity_names is not None
        for i in range(dim):
            if enforce_onto and not is_ontological_domain_entity(names[i]):
                continue
            for j in range(dim):
                if i == j:
                    continue
                if enforce_onto and not is_ontological_domain_entity(names[j]):
                    continue
                w_val, te_fwd, te_rev = float(w_star[i, j]), float(te_mat[i, j]), float(te_mat[j, i])
                if abs(w_val) >= eff_tau_w and (te_fwd - te_rev) > eff_tau_te:
                    rel = "CAUSES" if w_val > 0 else "INHIBITS"
                    candidates.append({
                        "source_idx": i, "target_idx": j, "source": names[i], "target": names[j],
                        "relation": rel, "predicate": rel.lower(), "weight": w_val, "sign": (1 if w_val > 0 else -1),
                        "confidence": float(min(1.0, max(0.5, abs(w_val)))), "transfer_entropy_nats": te_fwd,
                        "dag_acyclicity_h": float(h_val), "lag": int(best["lag"]),
                        "source_type": "notears_transfer_entropy", "provenance": "notears_transfer_entropy",
                    })
        filtered_edges: list[dict[str, Any]] = []
        adj = {(e["source_idx"], e["target_idx"]): e for e in candidates}
        for edge in candidates:
            i, j, te_ij = edge["source_idx"], edge["target_idx"], edge["transfer_entropy_nats"]
            is_indirect = any(
                (k != i and k != j and (i, k) in adj and (k, j) in adj and te_ij < min(adj[(i, k)]["transfer_entropy_nats"], adj[(k, j)]["transfer_entropy_nats"]))
                for k in range(dim)
            )
            if not is_indirect:
                filtered_edges.append(edge)
        filtered_edges = sorted(filtered_edges, key=lambda e: (abs(e["weight"]) * e["transfer_entropy_nats"]), reverse=True)
        # V339 Pillar 4: enforce strict lag>=1 temporal precedence & >=80% bootstrap sign-consistent stability
        rem_boot_ms = ((t_deadline - time.perf_counter()) * 1000.0) if t_deadline is not None else 1000.0
        if filtered_edges and rem_boot_ms > 15.0:
            eff_n_boot = 10 if rem_boot_ms >= 80.0 else max(4, int(rem_boot_ms / 10.0))
            filtered_edges, boot_diag = bootstrap_stability_gate(
                z_norm=z,
                candidates=filtered_edges,
                lag=int(best["lag"]),
                eff_tau_w=float(eff_tau_w),
                session_spans=spans,
                n_boot=eff_n_boot,
                min_stability=0.80,
            )
        else:
            boot_diag = {"stability_checked": len(filtered_edges), "stability_kept": len(filtered_edges), "n_windows": 0, "skipped_budget": bool(filtered_edges)}
        # Enforce strict DAG acyclicity on discovered edges (greedy cycle-breaker) and compute exact NOTEARS h(W_final).
        dag_edges: list[dict[str, Any]] = []
        adj_dag: dict[int, set[int]] = {}
        for edge in filtered_edges:
            u, v = int(edge["source_idx"]), int(edge["target_idx"])
            # Check if v can already reach u (if so, adding u->v would create a cycle)
            stack, seen, creates_cycle = [v], {v}, False
            while stack:
                cur = stack.pop()
                if cur == u:
                    creates_cycle = True
                    break
                for nxt in adj_dag.get(cur, ()):
                    if nxt not in seen:
                        seen.add(nxt)
                        stack.append(nxt)
            if not creates_cycle:
                dag_edges.append(edge)
                adj_dag.setdefault(u, set()).add(v)
                if len(dag_edges) >= 12:
                    break
        filtered_edges = dag_edges
        w_final = np.zeros((dim, dim), dtype=np.float64)
        for edge in filtered_edges:
            w_final[int(edge["source_idx"]), int(edge["target_idx"])] = float(edge["weight"])
        bh_stats: dict[str, Any] = {"tested": 0, "rejected": 0}
        rem_fdr_ms = ((t_deadline - time.perf_counter()) * 1000.0) if t_deadline is not None else 1000.0
        if filtered_edges and z.shape[0] >= max(16, dim + 4) and rem_fdr_ms > 10.0:
            fdr_edges, bh_stats = filter_edges_bh_fdr(z, w_final, names, alpha=0.05)
            surv_idx = {(e["source_idx"], e["target_idx"]): e for e in fdr_edges}
            if surv_idx:
                filtered_edges = [
                    {**e, "p_value": surv_idx[(e["source_idx"], e["target_idx"])]["p_value"], "q_value_bh": surv_idx[(e["source_idx"], e["target_idx"])]["q_value_bh"]}
                    for e in filtered_edges
                    if (e["source_idx"], e["target_idx"]) in surv_idx
                ]
                w_final = np.zeros((dim, dim), dtype=np.float64)
                for edge in filtered_edges:
                    w_final[int(edge["source_idx"]), int(edge["target_idx"])] = float(edge["weight"])
        confounder_edges: list[dict[str, Any]] = []
        rem_lw_ms = ((t_deadline - time.perf_counter()) * 1000.0) if t_deadline is not None else 1000.0
        if z.shape[0] >= max(16, dim + 4) and rem_lw_ms > 20.0:
            lag_k = max(0, int(best["lag"]))
            if lag_k >= 1:
                resid_chunks = [
                    z[s + lag_k : e] - (z[s : e - lag_k] @ w_final)
                    for s, e in spans
                    if (e - s) > lag_k
                ]
                resid_mat = np.vstack(resid_chunks) if resid_chunks else None
            else:
                resid_mat = None
            confounder_edges = detect_latent_confounders_ledoit_wolf(
                z, w_final, names, alpha=0.05, min_pcorr=0.24, residuals=resid_mat,
            )
            if confounder_edges:
                filtered_edges.extend(confounder_edges[:6])
        h_val = max(0.0, float(np.trace(expm(w_final * w_final)) - dim))
        self.last_h_val = float(h_val)
        for edge in filtered_edges:
            edge["dag_acyclicity_h"] = float(h_val)
        self.last_diag = {
            "samples": int(n_pairs), "dims": int(dim), "best_lag": int(best["lag"]),
            "w_frob": float(w_frob), "te_max": float(best["te_max"]),
            "edges_pre_prune": int(len(candidates) + len(confounder_edges)),
            "cross_pairs_excluded": int(best["excluded"]),
            "eff_tau_w": float(eff_tau_w), "eff_tau_te": float(eff_tau_te),
            "w_q80": float(w_q80), "z_scored": True,
            "bootstrap_stability": boot_diag,
            "bh_fdr": bh_stats,
            "confounders_detected": len(confounder_edges),
            "lag_scores": {str(r["lag"]): float(r["w_frob"]) for r in lag_results},
            "diagnostics": list(self._diagnostics),
        }
        if not filtered_edges:
            self.last_diag["reason"] = "no_edges_above_threshold"
            self.last_diag["numbers"] = {
                "best_lag": int(best["lag"]), "w_frob": float(w_frob), "te_max": float(best["te_max"]),
                "max_abs_w": float(np.max(np.abs(w_star))) if getattr(w_star, "size", 0) else 0.0,
                "eff_tau_w": float(eff_tau_w), "eff_tau_te": float(eff_tau_te),
                "samples": int(n_pairs), "dims": int(dim),
                "cross_pairs_excluded": int(best["excluded"]),
                "n_sessions": int(len(spans)),
            }
        causal_edges = tuple(self._edge_dict_to_causal_edge(e) for e in filtered_edges)
        self._last_edge_lags = {(ce.source, ce.target): int(ce.lag) for ce in causal_edges if ce.lag}
        return build_causal_edge_table(causal_edges), float(h_val)

    @staticmethod
    def _normalize_session_spans(
        session_spans: list[tuple[int, int]] | None,
        t_steps: int,
        diagnostics: list[DiagnosticNote] | None = None,
    ) -> list[tuple[int, int]]:
        """Validates/clips session spans; defaults to one full-series span."""
        if not session_spans:
            return [(0, t_steps)]
        spans: list[tuple[int, int]] = []
        for item in session_spans:
            try:
                s, e = int(item[0]), int(item[1])
            except (TypeError, ValueError, IndexError, KeyError) as exc:
                note = DiagnosticNote(
                    code="invalid_session_span",
                    severity="warning",
                    detail=f"{item!r}: {exc}",
                )
                if diagnostics is not None:
                    diagnostics.append(note)
                continue
            s, e = max(0, s), min(t_steps, e)
            if e - s >= 2:
                spans.append((s, e))
        spans.sort()
        return spans or [(0, t_steps)]

    @staticmethod
    def _session_lag_pairs(
        z: np.ndarray, spans: list[tuple[int, int]], lag: int,
    ) -> tuple[np.ndarray, np.ndarray, int, int]:
        """Builds lag-k regression pairs strictly inside sessions.

        Returns (z_prev, z_curr, n_pairs, excluded_boundary_pairs).
        Pary (t-lag, t) przekraczające granicę sesji NIE wchodzą do regresji
        (F-107: sklejenie ~18 segmentów sesji fałszowało lag-1 NOTEARS).
        """
        prev_rows: list[np.ndarray] = []
        curr_rows: list[np.ndarray] = []
        for s, e in spans:
            for t in range(s + lag, e):
                prev_rows.append(z[t - lag])
                curr_rows.append(z[t])
        n_pairs = len(prev_rows)
        if n_pairs == 0:
            empty = np.empty((0, z.shape[1]), dtype=np.float64)
            return empty, empty, 0, max(int(z.shape[0]) - lag, 0)
        z_prev = np.ascontiguousarray(np.stack(prev_rows, axis=0), dtype=np.float64)
        z_curr = np.ascontiguousarray(np.stack(curr_rows, axis=0), dtype=np.float64)
        excluded = max(int(z.shape[0]) - lag - n_pairs, 0)
        return z_prev, z_curr, n_pairs, excluded

    def inject_edges_to_graph(self, edges: Any, graph_obj: Any | None = None) -> int:
        """Injects typed Arrow/CausalEdge causal edges into LadybugDB + AtlasMultiDiGraph."""
        ce_graph = self.causal_engine.graph if isinstance(self.causal_engine, CausalGraphProvider) else None
        g = graph_obj or ce_graph or self.graph_store
        if g is None or edges is None:
            return 0
        if isinstance(edges, Sequence) and not isinstance(edges, (str, bytes)):
            if not edges:
                return 0
            if not isinstance(edges[0], CausalEdge):
                raise TypeError(f"inject_edges_to_graph requires pa.Table or Sequence[CausalEdge], got {type(edges[0]).__name__}")
            decoded: tuple[CausalEdge, ...] = tuple(edges)
        else:
            decoded = decode_causal_edge_table(edges)
        if not decoded:
            return 0
        # Authorized Single Choke-Point path when write_path is wired and graph_obj matches or is disk LadybugDB
        wp = self.write_path
        if wp is not None and callable(getattr(wp, "commit_relations_batch", None)) and hasattr(g, "commit_relations_batch_sync"):
            semantic_edges = [
                CausalEdge(
                    source=e.source,
                    target=e.target,
                    weight=e.weight,
                    predicate=e.predicate,
                    polarity=e.polarity,
                    origin=e.origin,
                    source_type=e.source_type,
                    lag=int(e.lag or self._last_edge_lags.get((e.source, e.target), 0)),
                )
                for e in decoded
                if is_ontological_domain_entity(e.source) and is_ontological_domain_entity(e.target)
            ]
            if not semantic_edges:
                return 0
            if getattr(wp, "graph_store", None) is g or graph_obj is None:
                committed = wp.commit_relations_batch(semantic_edges)
                if g is not None and callable(getattr(g, "checkpoint", None)):
                    g.checkpoint()
                return len(committed)
        if is_strict_write_trap_enabled() and hasattr(g, "commit_relations_batch_sync"):
            cur_frame = inspect.currentframe()
            caller_frame = cur_frame.f_back if cur_frame else None
            caller_name = caller_frame.f_code.co_name if caller_frame else ""
            caller_file = caller_frame.f_code.co_filename if caller_frame else ""
            if (
                "write_path.py" not in caller_file
                and "write_tx.py" not in caller_file
                and "sleep_pipeline.py" not in caller_file
            ):
                raise InvariantViolation(
                    module="causal.causal_discovery",
                    name="direct_write_trap",
                    observed=0,
                    expected=1,
                    hint=f"Direct graph write bypassed EpistemicWritePath: caller={caller_name} in {caller_file}",
                )
        semantic_edges = [
            CausalEdge(
                source=e.source,
                target=e.target,
                weight=e.weight,
                predicate=e.predicate,
                polarity=e.polarity,
                origin=e.origin,
                source_type=e.source_type,
                lag=int(e.lag or self._last_edge_lags.get((e.source, e.target), 0)),
            )
            for e in decoded
            if is_ontological_domain_entity(e.source) and is_ontological_domain_entity(e.target)
        ]
        if not semantic_edges:
            return 0
        injected = 0
        if hasattr(g, "commit_relations_batch_sync"):
            try:
                res = g.commit_relations_batch_sync(semantic_edges)
                if callable(getattr(g, "checkpoint", None)):
                    g.checkpoint()
                return int(res) if isinstance(res, int) and res > 0 else len(semantic_edges)
            except InvariantViolation:
                raise
            except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
                self._last_error = str(exc)
        for edge in semantic_edges:
            attrs = {
                "predicate": edge.predicate,
                "relation": str(edge.predicate).upper(),
                "weight": float(edge.weight),
                "polarity": int(edge.polarity or 1),
                "confidence": float(edge.weight),
                "lag": int(edge.lag),
                "source": edge.source_type or "notears_transfer_entropy",
            }
            target_graph = g if hasattr(g, "add_edge") else getattr(g, "nx_graph", None)
            if target_graph is not None and hasattr(target_graph, "add_edge"):
                try:
                    target_graph.add_edge(edge.source, edge.target, **attrs)
                    injected += 1
                except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
                    self._last_error = str(exc)
        return injected

    @staticmethod
    def _normalize_grounded_entity_name(raw_name: Any) -> str:
        s = str(raw_name or "").strip()
        if not is_ontological_domain_entity(s):
            return ""
        if ":" not in s and "_" not in s and not any(ch.isupper() for ch in s):
            return f"node:{s}"
        return s

    def _collect_buffer_entity_labels(self, trajectory_buffer: Any) -> tuple[list[str], list[str]]:
        """Collects per-row entity labels and graph fallback entity candidates from buffer/graph."""
        row_labels: list[str] = []
        meta_dicts = getattr(trajectory_buffer, "_metadata_dicts", None) or []
        action_names = getattr(trajectory_buffer, "_action_names", None) or []
        n_actions = len(action_names) if isinstance(action_names, list) else 0
        for idx in range(max(n_actions, len(meta_dicts) if isinstance(meta_dicts, list) else 0)):
            cand = ""
            if idx < len(meta_dicts) and hasattr(meta_dicts[idx], "get"):
                params = meta_dicts[idx].get("parameters")
                if hasattr(params, "items"):
                    for k in ("entity", "target", "subject", "key"):
                        if params.get(k):
                            cand = self._normalize_grounded_entity_name(params.get(k))
                            if cand:
                                break
                if not cand and meta_dicts[idx].get("entity"):
                    cand = self._normalize_grounded_entity_name(meta_dicts[idx].get("entity"))
            if not cand and idx < n_actions:
                cand = self._normalize_grounded_entity_name(action_names[idx])
            row_labels.append(cand)

        graph_nodes: list[str] = []
        ce_graph = self.causal_engine.graph if isinstance(self.causal_engine, CausalGraphProvider) else None
        g = self.graph_store or ce_graph
        nx_g = g.nx_graph if isinstance(g, DualNodeGraphStoreProtocol) else g
        if nx_g is not None and hasattr(nx_g, "nodes"):
            try:
                for node in nx_g.nodes():
                    norm_n = self._normalize_grounded_entity_name(node)
                    if norm_n and norm_n not in graph_nodes:
                        graph_nodes.append(norm_n)
                        if len(graph_nodes) >= 64:
                            break
            except (TypeError, AttributeError, KeyError) as exc:
                self._last_error = str(exc)
        return row_labels, graph_nodes

    def _map_columns_to_entities(
        self,
        mat: np.ndarray,
        row_labels: list[str],
        graph_nodes: list[str],
        explicit_names: list[str] | None = None,
    ) -> list[str]:
        """Maps latent trajectory columns (descending variance) to unique, lexically grounded entities."""
        d = int(mat.shape[1]) if mat.ndim == 2 else 0
        if d <= 0:
            return []
        if explicit_names and len(explicit_names) == d and not any(_is_synthetic_coordinate_node(n) for n in explicit_names):
            return list(explicit_names)

        distinct_obs: list[str] = []
        for lbl in row_labels:
            if lbl and lbl not in distinct_obs:
                distinct_obs.append(lbl)
        col_sd = np.std(mat, axis=0) if mat.shape[0] > 1 else np.zeros(d, dtype=np.float64)
        col_order = [int(c) for c in np.argsort(col_sd, kind="stable")[::-1]]

        assigned: dict[int, str] = {}
        used_names: set[str] = set()
        # First assign highest-variance active columns to distinct observed entities (affinity-weighted when aligned)
        if distinct_obs:
            has_row_align = len(row_labels) == mat.shape[0]
            remaining_obs = list(distinct_obs)
            for col in col_order:
                if not remaining_obs:
                    break
                if has_row_align:
                    best_ent = max(
                        remaining_obs,
                        key=lambda ent: float(
                            np.mean(
                                [abs(float(mat[r, col])) for r, rl in enumerate(row_labels) if rl == ent]
                            )
                        ),
                    )
                else:
                    best_ent = remaining_obs[0]
                assigned[col] = best_ent
                used_names.add(best_ent)
                remaining_obs.remove(best_ent)

        # Next fill from live domain graph entity nodes
        for col in col_order:
            if col in assigned:
                continue
            cand = next((gn for gn in graph_nodes if gn not in used_names), None)
            if cand is None:
                break
            assigned[col] = cand
            used_names.add(cand)

        # Residual columns get namespaced axis identifiers anchored to observed/graph entities (never state_i/dim_i/var_i)
        anchor_pool = distinct_obs or graph_nodes or ["atlas_latent"]
        for col in col_order:
            if col in assigned:
                continue
            anchor = anchor_pool[col % len(anchor_pool)]
            base_root = anchor.split(":", 1)[-1] if ":" in anchor else anchor
            cand_name = f"{base_root}:axis_{col}"
            while cand_name in used_names:
                cand_name = f"{cand_name}_x"
            assigned[col] = cand_name
            used_names.add(cand_name)

        return [assigned[j] for j in range(d)]

    def extract_trajectory_matrix(self, trajectory_buffer: Any) -> tuple[np.ndarray, list[str]]:
        """Extracts continuous trajectory state matrix and real entity identifiers from trajectory buffer."""
        if trajectory_buffer is None:
            return np.empty((0, 0), dtype=np.float32), []
        if isinstance(trajectory_buffer, np.ndarray):
            arr = np.asarray(trajectory_buffer, dtype=np.float32)
            return arr, self._map_columns_to_entities(arr, [], [])
        row_labels, graph_nodes = self._collect_buffer_entity_labels(trajectory_buffer)
        small_fallback: tuple[np.ndarray, list[str]] | None = None
        if hasattr(trajectory_buffer, "to_numpy_latent_matrix"):
            mat = trajectory_buffer.to_numpy_latent_matrix()
            if mat is not None and isinstance(mat, np.ndarray) and mat.ndim == 2 and mat.shape[0] > 0:
                names = self._map_columns_to_entities(mat, row_labels, graph_nodes)
                if mat.shape[0] >= 8:
                    return mat.astype(np.float32), names
                small_fallback = (mat.astype(np.float32), names)
        records = getattr(trajectory_buffer, "trajectories", None)
        if callable(records):
            records = records()
        elif records is None and isinstance(trajectory_buffer, list):
            records = trajectory_buffer
        if records:
            states: list[np.ndarray] = []
            rec_labels: list[str] = []
            for rec in records:
                lbl = ""
                if hasattr(rec, "get"):
                    lbl = self._normalize_grounded_entity_name(
                        rec.get("entity") or rec.get("tool_name") or rec.get("action") or rec.get("session_id")
                    )
                    if "state_vector" in rec:
                        vec = np.asarray(rec["state_vector"], dtype=np.float32)
                        if vec.size > 0:
                            states.append(vec.ravel())
                            rec_labels.append(lbl)
                elif hasattr(rec, "s0") and rec.s0 is not None:
                    vec = np.asarray(rec.s0, dtype=np.float32)
                    if vec.size > 0:
                        states.append(vec.ravel())
                        rec_labels.append(lbl)
            if states:
                mat = np.stack(states, axis=0)
                names = self._map_columns_to_entities(mat, rec_labels or row_labels, graph_nodes)
                cand = (mat, names)
                if len(states) >= 8:
                    return cand
                if small_fallback is None or mat.shape[0] > small_fallback[0].shape[0]:
                    small_fallback = cand
        # Kontrakt: RetroCausalEngine/ducki dostawca eksponuja `latent` (sonda
        # "latent_buffer" byla martwa — nikt jej nie ustawia); wstecznie przez
        # RetroCausalEngine.engine.latent, gdy bufor niewstrzykniety.
        l_buf = self.causal_engine.latent if isinstance(self.causal_engine, CausalLatentProvider) else None
        if l_buf is None and isinstance(self.causal_engine, RetroCausalEngine) and self.causal_engine.engine is not None:
            l_buf = self.causal_engine.engine.latent
        if l_buf is not None and hasattr(l_buf, "history") and l_buf.history:
            h_vecs: list[np.ndarray] = []
            h_labels: list[str] = []
            for s in l_buf.history:
                if hasattr(s, "vector"):
                    h_vecs.append(
                        np.asarray(
                            project_vector_orthonormal(np.asarray(s.vector, dtype=np.float32).ravel(), target_dim=32),
                            dtype=np.float32,
                        )
                    )
                    tags = getattr(s, "context_tags", None) or []
                    h_labels.append(self._normalize_grounded_entity_name(tags[0]) if tags else "")
            if h_vecs:
                mat = np.stack(h_vecs, axis=0)
                names = self._map_columns_to_entities(mat, h_labels or row_labels, graph_nodes)
                cand = (mat, names)
                if len(h_vecs) >= 8:
                    return cand
                if small_fallback is None or mat.shape[0] > small_fallback[0].shape[0]:
                    small_fallback = cand
        if small_fallback is not None:
            return small_fallback
        return np.empty((0, 0), dtype=np.float32), []

    def discover_and_inject_from_buffer(
        self, trajectory_buffer: Any, graph_obj: Any | None = None,
        lambda_l1: float = 0.05, tau_te: float = 0.001, tau_w: float = 0.08, lag_max: int = 4,
        budget_ms: float = 260.0,
    ) -> tuple[Any, float, float]:
        """Extracts trajectory matrix, discovers DAG, and returns Arrow edge table (V272/V319/V333)."""
        self.last_injected_count = 0
        cur_wm = trajectory_buffer_step_watermark(trajectory_buffer)
        if not isinstance(trajectory_buffer, np.ndarray) and self.last_notears_step_watermark >= 0 and cur_wm <= self.last_notears_step_watermark:
            self.last_w_frobenius, self.last_h_val = 0.0, 0.0
            self.last_diag = {
                "samples": int(cur_wm), "dims": 0, "best_lag": 0, "w_frob": 0.0, "te_max": 0.0,
                "edges_pre_prune": 0, "cross_pairs_excluded": 0,
                "status": "noop_unchanged_window", "reason": "noop_unchanged_window", "watermark": int(cur_wm),
            }
            return build_causal_edge_table(()), 0.0, 0.0
        mat, names = self.extract_trajectory_matrix(trajectory_buffer)
        if mat.shape[0] < 8:
            self.last_notears_step_watermark = cur_wm
            self.last_w_frobenius, self.last_h_val = 0.0, 0.0
            self.last_diag = {"samples": int(mat.shape[0]), "dims": int(mat.shape[1]) if mat.ndim == 2 else 0, "best_lag": 0, "w_frob": 0.0, "te_max": 0.0, "edges_pre_prune": 0, "cross_pairs_excluded": 0, "reason": "insufficient_samples", "numbers": {"samples": int(mat.shape[0])}}
            return build_causal_edge_table(()), 0.0, 0.0
        spans, order = self._session_spans_from_buffer(trajectory_buffer, mat.shape[0])
        if order is not None:
            mat = np.ascontiguousarray(mat[order], dtype=np.float32)
        t_inj0 = time.perf_counter()
        edge_table, h_val = self.discover_causal_dag(
            mat,
            names,
            lambda_l1=lambda_l1,
            tau_te=tau_te,
            tau_w=tau_w,
            session_spans=spans,
            lag_max=lag_max,
            budget_ms=budget_ms,
            require_grounded_entities=not isinstance(trajectory_buffer, np.ndarray),
        )
        rem_lag_ms = float(budget_ms) - ((time.perf_counter() - t_inj0) * 1000.0)
        if mat.shape[0] >= 16 and len(names) >= 2 and rem_lag_ms > 25.0:
            lag_edges, _lag_diag = discover_lagged_causal_edges(
                mat, names, lags=(1, 2), alpha=0.05, session_spans=spans,
            )
            if lag_edges:
                base_edges = list(decode_causal_edge_table(edge_table))
                idx_by_pair = {(e.source, e.target): idx for idx, e in enumerate(base_edges)}
                for le in lag_edges:
                    ce_lag = self._edge_dict_to_causal_edge(le)
                    pair = (ce_lag.source, ce_lag.target)
                    self._last_edge_lags[pair] = max(self._last_edge_lags.get(pair, 0), ce_lag.lag)
                    if pair in idx_by_pair:
                        pos = idx_by_pair[pair]
                        prev_e = base_edges[pos]
                        if ce_lag.lag > prev_e.lag:
                            base_edges[pos] = CausalEdge(
                                source=prev_e.source, target=prev_e.target, weight=prev_e.weight,
                                predicate=prev_e.predicate, polarity=prev_e.polarity,
                                origin=prev_e.origin, source_type=prev_e.source_type, lag=ce_lag.lag,
                            )
                    else:
                        idx_by_pair[pair] = len(base_edges)
                        base_edges.append(ce_lag)
                edge_table = build_causal_edge_table(base_edges)
        self.last_notears_step_watermark = cur_wm
        self.last_latent_dag_edges = edge_table
        if edge_table.num_rows > 0:
            self.last_injected_count = int(self.inject_edges_to_graph(edge_table, graph_obj))
        return edge_table, float(self.last_h_val), float(self.last_w_frobenius)

    @staticmethod
    def _session_spans_from_buffer(buffer: Any, n_rows: int) -> tuple[list[tuple[int, int]] | None, np.ndarray | None]:
        """Maps buffer `_session_ids` onto Z rows: returns (spans, reorder) or (None, None)."""
        try:
            sids = getattr(buffer, "_session_ids", None)
            if not sids:
                return None, None
            n = min(int(n_rows), len(sids))
            if n < 8:
                return None, None
            groups: dict[str, list[int]] = {}
            for idx in range(n):
                groups.setdefault(str(sids[idx]), []).append(idx)
            if len(groups) <= 1:
                return [(0, n)], None
            order, spans = [], []
            for indices in groups.values():
                start = len(order)
                order.extend(indices)
                spans.append((start, len(order)))
            return spans, np.asarray(order, dtype=np.int64)
        except (TypeError, ValueError, AttributeError):
            return None, None


def _standardize_columns_f64(mat: np.ndarray) -> np.ndarray:
    x = np.asarray(mat, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 2:
        return x
    mu = np.mean(x, axis=0, keepdims=True)
    sd = np.std(x, axis=0, keepdims=True)
    return np.where(sd > 1e-8, (x - mu) / np.where(sd > 1e-8, sd, 1.0), 0.0)


def filter_edges_bh_fdr(
    matrix: np.ndarray,
    weight_mat: np.ndarray,
    entity_names: Sequence[str],
    alpha: float = 0.05,
) -> tuple[list[CausalSubspaceEdgeDict], CausalDiscoveryDiagDict]:
    """Tests directed NOTEARS edges via partial-regression t-tests and Benjamini-Hochberg FDR."""
    z = _standardize_columns_f64(matrix)
    w = np.asarray(weight_mat, dtype=np.float64)
    n, d = z.shape if z.ndim == 2 else (0, 0)
    if n < 8 or d < 2 or w.shape != (d, d):
        return [], {"tested": 0, "kept": 0, "alpha": float(alpha)}

    raw_cands: list[dict[str, Any]] = []
    p_vals: list[float] = []
    for i in range(d):
        for j in range(d):
            if i == j or abs(float(w[i, j])) <= 1e-6:
                continue
            parents = [p for p in range(d) if p != j and abs(float(w[p, j])) > 1e-6]
            if i not in parents:
                parents.append(i)
            x_design = np.column_stack([z[:, parents], np.ones(n, dtype=np.float64)])
            y_vec = z[:, j]
            beta, *_ = np.linalg.lstsq(x_design, y_vec, rcond=None)
            resid = y_vec - x_design @ beta
            df_res = max(1, n - x_design.shape[1])
            s2 = float(np.dot(resid, resid)) / float(df_res)
            xtx_inv = np.linalg.pinv(x_design.T @ x_design)
            pos_i = parents.index(i)
            se = math.sqrt(max(1e-18, s2 * float(xtx_inv[pos_i, pos_i])))
            t_stat = float(beta[pos_i]) / se
            p_val = float(min(1.0, max(1e-300, 2.0 * scipy_stats.t.sf(abs(t_stat), df=df_res))))
            p_vals.append(p_val)
            rel = "CAUSES" if float(w[i, j]) > 0 else "INHIBITS"
            raw_cands.append({
                "source_idx": i,
                "target_idx": j,
                "source": str(entity_names[i]),
                "target": str(entity_names[j]),
                "relation": rel,
                "predicate": rel.lower(),
                "weight": float(w[i, j]),
                "confidence": float(min(1.0, max(0.5, abs(float(w[i, j]))))),
                "p_value": p_val,
            })

    if not raw_cands:
        return [], {"tested": 0, "kept": 0, "alpha": float(alpha)}

    reject, q_vals, _, _ = multipletests(p_vals, alpha=float(alpha), method="fdr_bh")
    kept: list[dict[str, Any]] = []
    for cand, rej, qv in zip(raw_cands, reject, q_vals, strict=True):
        if bool(rej):
            cand["q_value_bh"] = float(qv)
            kept.append(cand)
    return kept, {"tested": len(raw_cands), "kept": len(kept), "alpha": float(alpha)}


def detect_latent_confounders_ledoit_wolf(
    matrix: np.ndarray,
    weight_mat: np.ndarray,
    entity_names: Sequence[str],
    alpha: float = 0.05,
    min_pcorr: float = 0.24,
    *,
    residuals: np.ndarray | None = None,
) -> list[CausalSubspaceEdgeDict]:
    """Detects latent common-cause confounders via Ledoit-Wolf residual precision + BH-FDR."""
    z = _standardize_columns_f64(matrix)
    w = np.asarray(weight_mat, dtype=np.float64)
    n, d = z.shape if z.ndim == 2 else (0, 0)
    if n < 8 or d < 2 or w.shape != (d, d):
        return []

    if residuals is not None:
        r_arr = np.asarray(residuals, dtype=np.float64)
        if r_arr.ndim != 2 or r_arr.shape[1] != d or r_arr.shape[0] < 8:
            return []
        resid = _standardize_columns_f64(r_arr)
        n = int(resid.shape[0])
    else:
        resid = z - z @ w
    lw = LedoitWolf(store_precision=True, assume_centered=False).fit(resid)
    prec = np.asarray(lw.precision_, dtype=np.float64)
    df_res = max(2, n - d)

    pairs: list[tuple[int, int, float, float]] = []
    p_vals: list[float] = []
    for i in range(d):
        if abs(float(prec[i, i])) <= 1e-15:
            continue
        for j in range(i + 1, d):
            if abs(float(prec[j, j])) <= 1e-15:
                continue
            if abs(float(w[i, j])) > 0.20 or abs(float(w[j, i])) > 0.20:
                continue
            pcorr = float(-prec[i, j] / math.sqrt(max(1e-18, prec[i, i] * prec[j, j])))
            pcorr = float(max(-0.9999, min(0.9999, pcorr)))
            t_stat = abs(pcorr) * math.sqrt(float(df_res) / max(1e-9, 1.0 - pcorr * pcorr))
            p_val = float(min(1.0, max(1e-300, 2.0 * scipy_stats.t.sf(t_stat, df=df_res))))
            pairs.append((i, j, pcorr, p_val))
            p_vals.append(p_val)

    if not pairs:
        return []

    reject, q_vals, _, _ = multipletests(p_vals, alpha=float(alpha), method="fdr_bh")
    confounders: list[dict[str, Any]] = []
    for (i, j, pcorr, p_val), rej, qv in zip(pairs, reject, q_vals, strict=True):
        if bool(rej) and abs(pcorr) >= float(min_pcorr):
            confounders.append({
                "source_idx": i,
                "target_idx": j,
                "source": str(entity_names[i]),
                "target": str(entity_names[j]),
                "relation": "SUSPECTED_LATENT_CONFOUNDER",
                "predicate": "SUSPECTED_LATENT_CONFOUNDER",
                "partial_corr": round(float(pcorr), 6),
                "p_value": p_val,
                "q_value_bh": float(qv),
                "weight": float(pcorr),
                "confidence": round(float(min(0.98, max(0.5, abs(pcorr)))), 4),
                "source_type": "ledoit_wolf_bh_fdr",
                "provenance": "ledoit_wolf_bh_fdr",
            })
    return confounders


def discover_lagged_causal_edges(
    matrix: np.ndarray,
    entity_names: Sequence[str],
    lags: Sequence[int] = (1, 2),
    alpha: float = 0.05,
    min_pcorr: float = 0.20,
    session_spans: Sequence[tuple[int, int]] | None = None,
) -> tuple[list[CausalSubspaceEdgeDict], CausalDiscoveryDiagDict]:
    """Discovers time-lagged causal edges (lag 1..L) via partial regression t-tests and BH-FDR."""
    z = _standardize_columns_f64(matrix)
    n, d = z.shape if z.ndim == 2 else (0, 0)
    lag_list = sorted({int(lv) for lv in (lags or ()) if int(lv) >= 1})
    max_lag = max(lag_list) if lag_list else 0
    if not lag_list or d < 2 or len(entity_names) != d or n < max_lag + 12:
        return [], {"tested": 0, "kept": 0, "alpha": float(alpha)}

    valid_idx: list[int] = []
    if session_spans:
        for s_start, s_end in session_spans:
            lo = max(0, int(s_start)) + max_lag
            hi = min(n, int(s_end))
            if hi > lo:
                valid_idx.extend(range(lo, hi))
    if len(valid_idx) < 12:
        valid_idx = list(range(max_lag, n))
    idx_arr = np.asarray(valid_idx, dtype=np.int64)
    n_eff = int(idx_arr.size)

    raw_cands: list[dict[str, Any]] = []
    p_vals: list[float] = []
    for lag_val in lag_list:
        x_lag = z[idx_arr - lag_val, :]
        for j in range(d):
            cols: list[np.ndarray] = [x_lag]
            if lag_val > 1:
                cols.append(z[idx_arr - 1, j : j + 1])
            cols.append(np.ones((n_eff, 1), dtype=np.float64))
            x_design = np.hstack(cols)
            if x_design.shape[0] <= x_design.shape[1] + 2:
                continue
            y_vec = z[idx_arr, j]
            xtx = x_design.T @ x_design + 1e-6 * np.eye(x_design.shape[1], dtype=np.float64)
            xtx_inv = np.linalg.pinv(xtx)
            beta = xtx_inv @ (x_design.T @ y_vec)
            resid = y_vec - x_design @ beta
            df_res = max(2, n_eff - x_design.shape[1])
            s2 = float(np.dot(resid, resid)) / float(df_res)
            for i in range(d):
                if i == j:
                    continue
                se = math.sqrt(max(1e-18, s2 * float(xtx_inv[i, i])))
                t_stat = float(beta[i]) / se
                pcorr = float(t_stat / math.sqrt(t_stat * t_stat + float(df_res)))
                p_val = float(min(1.0, max(1e-300, 2.0 * scipy_stats.t.sf(abs(t_stat), df=df_res))))
                p_vals.append(p_val)
                rel = "CAUSES" if float(beta[i]) > 0.0 else "INHIBITS"
                raw_cands.append({
                    "source_idx": i,
                    "target_idx": j,
                    "source": str(entity_names[i]),
                    "target": str(entity_names[j]),
                    "relation": rel,
                    "predicate": rel.lower(),
                    "lag": int(lag_val),
                    "partial_corr": round(pcorr, 6),
                    "weight": float(beta[i]),
                    "confidence": round(float(min(0.99, max(0.5, abs(pcorr)))), 4),
                    "p_value": p_val,
                    "source_type": "lagged_pcorr_bh_fdr",
                    "provenance": "lagged_pcorr_bh_fdr",
                })

    if not raw_cands:
        return [], {"tested": 0, "kept": 0, "alpha": float(alpha)}

    reject, q_vals, _, _ = multipletests(p_vals, alpha=float(alpha), method="fdr_bh")
    kept: list[dict[str, Any]] = []
    for cand, rej, qv in zip(raw_cands, reject, q_vals, strict=True):
        if bool(rej) and abs(float(cand["partial_corr"])) >= float(min_pcorr):
            cand["q_value_bh"] = float(qv)
            kept.append(cand)
    return kept, {"tested": len(raw_cands), "kept": len(kept), "alpha": float(alpha)}
