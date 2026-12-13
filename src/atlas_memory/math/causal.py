"""Ring 1 (math): Semantic Risk Assessment, Friston Energy, MALA Causal Annealer & What-If Engine."""
from __future__ import annotations

import inspect
import itertools
import math
import random
import re
import time
from collections import deque
from collections.abc import Iterable, Sequence
from typing import Any

import msgspec
import numpy as np
import rustworkx as rx
from pydantic import BaseModel, ConfigDict, Field

from atlas_memory.math.causal_risk import ActionRiskAssessment, SemanticRiskAssessor, classify_action_risk
from atlas_memory.math.inference import BayesianPrecisionTensor
from atlas_memory.spec.constants import CANONICAL_CONSTANTS
from atlas_memory.spec.contracts import CausalRevisionResult
from atlas_memory.spec.errors import InvariantViolation
from atlas_memory.spec.models import (
    ActionPlan,
    ActionRiskClass,
    CausalEdge,
    CausalEdgeModel,
    CausalPath,
    CPoFNode,
    DiffusionNode,
    DiffusionResult,
    clamp_conf,
    first_non_none,
    resolve_score,
)
from atlas_memory.spec.paths import is_strict_write_trap_enabled
from atlas_memory.spec.protocols import (
    CriticalPathCounterProtocol,
    DualNodeGraphStoreProtocol,
    GraphRevisionSourceProtocol,
    RelationWriterProtocol,
)
from atlas_memory.spec.protocols import get_active_sensing_provider as get_active_sensing_engine
from atlas_memory.spec.text import EMAIL_PATTERN, DomainProfileRegistry, is_pii_entity

"""ATLAS Causal Layer: Energy, MALA Causal Annealer, CPoF & What-If Engine (V344)."""

class EnergyModule:
    """Faza V19/V320: Asynchronous Causal Graph Self-Annealing Energy Module."""

    CRITICAL_PREDICATES: set[str] = {
        "depends_on", "relies_on", "hosted_on", "hosts", "powers", "routes_to",
        "critical_for", "requires", "authenticates", "mounts", "databases",
    }

    def __init__(
        self,
        active_sensing: Any | None = None,
        graph_client: Any | None = None,
    ) -> None:
        self.active_sensing = active_sensing
        self.graph_client = graph_client
        self._error_penalties: dict[str, float] = {}
        self.critical_predicates: set[str] = set(self.CRITICAL_PREDICATES)
        self._last_error: str = ""
        try:
            DomainProfileRegistry.get_instance().subscribe(self)
            self.on_profiles_reloaded()
        except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
            self._last_error = str(exc)

    def on_profiles_reloaded(self) -> None:
        """Synchronizes critical_predicates from DomainProfileRegistry."""
        try:
            registry = DomainProfileRegistry.get_instance()
            dynamic_preds = registry.get_all_critical_predicates()
            self.critical_predicates = set(self.CRITICAL_PREDICATES) | set(dynamic_preds)
        except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
            self._last_error = str(exc)


    def compute_intrinsic_cost_sync(
        self,
        state: str,
        action: str,
        current_confidence: float | None = None,
    ) -> float:
        """Single unified intrinsic cost computation using error history, active sensing, and typed ActionRiskClass."""
        key = f"{state}::{action}"
        if key in self._error_penalties:
            base_cost = self._error_penalties[key]
        else:
            relevant_errors: list[float] = []
            if self.active_sensing is not None and hasattr(self.active_sensing, "error_history"):
                relevant_errors = [
                    float(e.discrepancy_score)
                    for e in self.active_sensing.error_history
                    if getattr(e, "target_entity", "") == state
                ]
            if relevant_errors:
                base_cost = max(relevant_errors)
            else:
                base_cost = classify_action_risk(str(action), entity=str(state)).base_cost

        if current_confidence is not None:
            conf = clamp_conf(current_confidence)
            cost = base_cost * (1.0 + 0.2 * math.tanh((conf - 0.5) * 4.0))
        else:
            cost = base_cost
        if not math.isfinite(cost):
            cost = 0.1
        return round(float(max(0.0, min(1.0, cost))), 6)

    async def intrinsic_cost(
        self,
        state: str,
        action: str,
        current_confidence: float | None = None,
    ) -> float:
        """Async intrinsic prediction-error & typed ActionRiskClass cost for (state, action)."""
        return self.compute_intrinsic_cost_sync(state, action, current_confidence=current_confidence)



    async def _fetch_subgraph(self, entity: str, max_depth: int = 1) -> dict[str, Any]:
        """Fetches subgraph relations for a node from graph client."""
        if hasattr(self.graph_client, "get_subgraph_relations"):
            return await self.graph_client.get_subgraph_relations([entity], max_depth=max_depth)
        if hasattr(self.graph_client, "get_subgraph_for_entities"):
            return await self.graph_client.get_subgraph_for_entities([entity])
        return {"relations": []}






def _sigmoid_arr(z: np.ndarray) -> np.ndarray:
    """Numerically stable logistic map z -> (0, 1)."""
    z_clip = np.clip(np.asarray(z, dtype=np.float64), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


def _logit_arr(w: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Numerically stable inverse logistic map (0, 1) -> R."""
    wc = np.clip(np.asarray(w, dtype=np.float64), eps, 1.0 - eps)
    return np.log(wc / (1.0 - wc))


class AnnealingResult(BaseModel):
    """Wynik procesu wyżarzania grafu przyczynowego (V19/V344 Full MALA)."""
    model_config = ConfigDict(frozen=True, extra="ignore", arbitrary_types_allowed=True)
    final_edges: list[CausalEdgeModel] = Field(default_factory=list)
    energy_trace: list[float] = Field(default_factory=list, description="Całkowita energia po każdej iteracji")
    weight_trace: list[Any] = Field(default_factory=list)
    iterations: int = Field(default=0, ge=0)
    converged: bool = Field(default=False)
    final_temperature: float = Field(default=0.0, ge=0.0, le=1.0)
    duration_ms: float = Field(default=0.0, ge=0.0)
    mala_acceptance_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    mala_step_size: float = Field(default=0.0, ge=0.0)
    mala_energy_delta: float = Field(default=0.0)
    nonfinite_rejects: int = Field(default=0, ge=0)

def compute_cpof_diffusion_field(
    sub_g: rx.PyDiGraph,
    art_set: set[int],
    betw: dict[int, float],
    *,
    gamma: float = 0.65,
    steps: int = 4,
) -> dict[str, float]:
    """Multi-hop spectrally damped CPoF risk diffusion field across causal bottlenecks & bridges."""
    node_indices = list(sub_g.node_indices())
    n = len(node_indices)
    if n == 0:
        return {}
    idx_to_pos = {idx: pos for pos, idx in enumerate(node_indices)}
    undir = sub_g.to_undirected()
    bridge_nodes: set[int] = set()
    try:
        for u_i, v_i in rx.bridges(undir):
            bridge_nodes.add(u_i)
            bridge_nodes.add(v_i)
    except (ValueError, TypeError, AttributeError):
        bridge_nodes = set()

    max_b = max(betw.values()) if betw else 1.0
    r0 = np.zeros(n, dtype=np.float64)
    adj_t = np.zeros((n, n), dtype=np.float64)
    for pos, v_idx in enumerate(node_indices):
        b_rel = (float(betw[v_idx]) / max_b) if (v_idx in betw and max_b > 0.0) else 0.0
        deg_out = float(sub_g.out_degree(v_idx))
        seed = 0.0
        if v_idx in art_set:
            seed += CANONICAL_CONSTANTS.similarity_weight_default
        if v_idx in bridge_nodes:
            seed += CANONICAL_CONSTANTS.quarter_weight
        seed += CANONICAL_CONSTANTS.epistemic_gain_trigger * b_rel
        seed += 0.15 * math.tanh(deg_out / 3.0)
        r0[pos] = min(1.0, max(0.0, seed))
        succs = list(sub_g.successor_indices(v_idx))
        preds = list(sub_g.predecessor_indices(v_idx))
        w_sum = 0.0
        for s_idx in succs:
            s_pos = idx_to_pos.get(s_idx)
            if s_pos is not None and s_pos != pos:
                adj_t[s_pos, pos] += 1.0
                w_sum += 1.0
        up_w = CANONICAL_CONSTANTS.quarter_weight
        for p_idx in preds:
            p_pos = idx_to_pos.get(p_idx)
            if p_pos is not None and p_pos != pos:
                adj_t[p_pos, pos] += up_w
                w_sum += up_w
        if w_sum > 0.0:
            adj_t[:, pos] /= w_sum

    r = r0.copy()
    g_val = min(0.90, max(0.10, float(gamma)))
    for _ in range(max(1, int(steps))):
        r = (1.0 - g_val) * r0 + g_val * (adj_t @ r)
        r = np.maximum(r, 0.50 * r0)
    r_max = float(np.max(r)) if r.size else 0.0
    if r_max > 1.0:
        r = r / r_max
    return {
        str(sub_g[v_idx]): round(float(np.clip(r[pos], 0.0, 1.0)), 6)
        for pos, v_idx in enumerate(node_indices)
    }

class CausalAnnealer:
    """MALA (Metropolis-Adjusted Langevin Algorithm) Causal Self-Annealing with Detailed Balance."""
    ENERGY_CONVERGENCE_EPS: float = 1e-4
    GRAD_CONVERGENCE_EPS: float = 1e-3
    MIN_ITERATIONS: int = 12
    def __init__(
        self,
        energy_module: EnergyModule | None = None,
        rng_seed: int | None = None,
    ) -> None:
        self.energy_module = energy_module or EnergyModule()
        self._rng = random.Random(rng_seed)
        rng = np.random.default_rng(rng_seed)
        self._np_rng = rng
        self._last_error: str = ""

    @staticmethod
    def sample_mala_potential(
        potential_fn: Any,
        grad_fn: Any,
        x_init: Sequence[float] | np.ndarray,
        *,
        n_steps: int = 1200,
        burn_in: int = 250,
        step_size: float = CANONICAL_CONSTANTS.quarter_weight,
        temperature: float = 1.0,
        target_accept: float = 0.574,
        seed: int = 42,
    ) -> dict[str, np.ndarray | list[float] | float | int]:
        """Full Metropolis-Adjusted Langevin Algorithm (MALA) with exact MH reverse-kernel & Roberts-Rosenthal adaptation."""
        rng = np.random.default_rng(seed)
        x = np.asarray(x_init, dtype=np.float64).copy().ravel()
        temp = max(1e-6, float(temperature))
        eps = max(1e-4, min(2.0, float(step_size)))
        log_eps = math.log(eps)
        total_steps = max(1, int(n_steps))
        b_steps = max(0, min(total_steps - 1, int(burn_in)))
        samples: list[np.ndarray] = []
        energy_trace: list[float] = []
        if not bool(np.all(np.isfinite(x))):
            raise ValueError("sample_mala_potential: x_init must be finite")
        u_cur = float(potential_fn(x))
        g_cur = np.asarray(grad_fn(x), dtype=np.float64).ravel()
        if not np.isfinite(u_cur) or not bool(np.all(np.isfinite(g_cur))):
            raise ValueError(f"sample_mala_potential: initial u_cur/g_cur must be finite (u_cur={u_cur!r})")
        acc_post = 0
        tot_post = 0
        nonfinite_rejects = 0

        for k in range(1, total_steps + 1):
            eps = math.exp(log_eps)
            eps_sq = eps * eps
            drift = -0.5 * (eps_sq / temp) * g_cur
            noise = eps * rng.standard_normal(x.shape[0])
            x_prop = x + drift + noise
            u_prop = float(potential_fn(x_prop))
            g_prop = np.asarray(grad_fn(x_prop), dtype=np.float64).ravel()

            if not (
                bool(np.all(np.isfinite(x_prop)))
                and np.isfinite(u_prop)
                and bool(np.all(np.isfinite(g_prop)))
            ):
                nonfinite_rejects += 1
                alpha = 0.0
                accepted = False
            else:
                mu_fwd = x + drift
                mu_rev = x_prop - 0.5 * (eps_sq / temp) * g_prop
                log_q_fwd = -0.5 * float(np.sum((x_prop - mu_fwd) ** 2)) / max(1e-24, eps_sq)
                log_q_rev = -0.5 * float(np.sum((x - mu_rev) ** 2)) / max(1e-24, eps_sq)
                log_alpha = -(u_prop - u_cur) / temp + (log_q_rev - log_q_fwd)
                if not (np.isfinite(log_q_fwd) and np.isfinite(log_q_rev) and np.isfinite(log_alpha)):
                    nonfinite_rejects += 1
                    alpha = 0.0
                    accepted = False
                else:
                    alpha = 1.0 if log_alpha >= 0.0 else (0.0 if log_alpha < -700.0 else math.exp(log_alpha))
                    accepted = bool(rng.uniform(0.0, 1.0) < alpha)
                    if accepted:
                        x, u_cur, g_cur = x_prop, u_prop, g_prop

            if k <= b_steps:
                gamma_k = float(k) ** -0.6
                log_eps = max(math.log(1e-4), min(math.log(2.0), log_eps + gamma_k * (alpha - float(target_accept))))
            else:
                tot_post += 1
                if accepted:
                    acc_post += 1
                samples.append(x.copy())
            energy_trace.append(u_cur)

        acc_rate = float(acc_post / max(1, tot_post))
        raw_delta = float(energy_trace[-1] - energy_trace[0]) if energy_trace else 0.0
        mala_delta = round(raw_delta, 6) if math.isfinite(raw_delta) else 0.0
        return {
            "samples": np.stack(samples, axis=0) if samples else x.reshape(1, -1),
            "mala_acceptance_rate": round(acc_rate, 6),
            "mala_step_size": round(math.exp(log_eps), 6),
            "mala_energy_delta": mala_delta,
            "energy_trace": energy_trace,
            "nonfinite_rejects": nonfinite_rejects,
        }
    async def run(
        self,
        graph: list[CausalEdge],
        T_init: float | None = None,
        T_min: float = 0.01,
        decay: float | None = None,
        max_iter: int = 100,
        lambda_reg: float = 0.1,
        active_sensing: Any | None = None,
        entity: str | None = None,
        precision_tensor: Any | None = None,
        min_iter: int | None = None,
    ) -> AnnealingResult:
        """Runs graph annealing coupled with active-sensing temperature, ActionRiskClass costs, and BayesianPrecisionTensor."""
        start = time.perf_counter()
        T_min = max(1e-8, float(T_min))
        max_iter = max(1, int(max_iter))
        eff_min_iter = min(max_iter, int(min_iter) if min_iter is not None else self.MIN_ITERATIONS)
        if not graph:
            return AnnealingResult(
                final_edges=[],
                energy_trace=[],
                iterations=1,
                converged=True,
                final_temperature=T_min,
                duration_ms=0.0,
                mala_acceptance_rate=1.0,
                mala_step_size=0.0,
                mala_energy_delta=0.0,
            )
        # Kontrakt: EnergyModule inicjalizuje active_sensing w __init__.
        if active_sensing is None:
            active_sensing = self.energy_module.active_sensing
        if active_sensing is None:
            try:
                active_sensing = get_active_sensing_engine()
            except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
                self._last_error = str(exc)
                active_sensing = None
        target_ent = entity or (graph[0].source if graph else "")
        t_cogn = 0.0
        if active_sensing is not None and hasattr(active_sensing, "get_entity_temperature"):
            t_cogn = float(active_sensing.get_entity_temperature(target_ent))
        if t_cogn > 0.0:
            eff_T_init = max(T_min, t_cogn)
        elif T_init is not None:
            eff_T_init = max(T_min, float(T_init))
        else:
            eff_T_init = max(T_min * 10.0, 0.15)
        eff_decay = float(decay) if decay is not None else (0.90 if eff_T_init > T_min else float(CANONICAL_CONSTANTS.importance_pin_threshold))
        eff_decay = max(0.01, min(1.0, eff_decay))
        if precision_tensor is None:
            try:
                precision_tensor = BayesianPrecisionTensor()
            except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
                self._last_error = str(exc)
                precision_tensor = None
        return await self._run_vectorized_numpy(
            graph=graph, T_init=eff_T_init, T_min=T_min, decay=eff_decay,
            max_iter=max_iter, min_iter=eff_min_iter, lambda_reg=lambda_reg,
            start=start, precision_tensor=precision_tensor,
            active_sensing=active_sensing,
        )

    async def _run_vectorized_numpy(
        self,
        graph: list[CausalEdge],
        T_init: float,
        T_min: float,
        decay: float,
        max_iter: int,
        min_iter: int,
        lambda_reg: float,
        start: float,
        precision_tensor: Any | None = None,
        active_sensing: Any | None = None,
    ) -> AnnealingResult:
        """Exact preconditioned logit-space MALA with Jacobian term & joint MH detailed balance."""
        n_edges = len(graph)
        w_init = np.array([max(1e-4, min(1.0 - 1e-4, clamp_conf(e.weight))) for e in graph], dtype=np.float64)
        z_arr = _logit_arr(w_init)
        w_arr = _sigmoid_arr(z_arr)
        base_costs_list: list[float] = []
        for e in graph:
            cost = await self.energy_module.intrinsic_cost(e.source, e.predicate, current_confidence=None)
            if (
                active_sensing is not None
                and active_sensing is not self.energy_module.active_sensing
                and hasattr(active_sensing, "error_history")
            ):
                rel_errs = [
                    float(err.discrepancy_score)
                    for err in active_sensing.error_history
                    if getattr(err, "target_entity", "") == e.source
                ]
                if rel_errs:
                    cost = max(cost, max(rel_errs))
            base_costs_list.append(cost)
        base_costs = np.asarray(base_costs_list, dtype=np.float64)
        is_crit = np.array(
            [e.predicate.lower() in self.energy_module.CRITICAL_PREDICATES for e in graph],
            dtype=np.float64,
        )
        precisions = np.ones(n_edges, dtype=np.float64)
        if precision_tensor is not None and hasattr(precision_tensor, "get_precision"):
            for i, e in enumerate(graph):
                st = getattr(e, "source_type", "agent_inference") or "agent_inference"
                precisions[i] = max(0.05, min(10.0, float(precision_tensor.get_precision(st))))

        node_to_id: dict[str, int] = {}
        for e in graph:
            if e.source not in node_to_id:
                node_to_id[e.source] = len(node_to_id)
            if e.target not in node_to_id:
                node_to_id[e.target] = len(node_to_id)
        n_nodes = len(node_to_id)
        src_ids = np.array([node_to_id[e.source] for e in graph], dtype=np.int64)
        tgt_ids = np.array([node_to_id[e.target] for e in graph], dtype=np.int64)
        out_degree = np.bincount(src_ids, minlength=n_nodes).astype(np.float64)
        reachability_impact = np.minimum(1.0, out_degree / max(1.0, float(n_nodes)))
        deg_half = np.minimum(1.0, out_degree / 2.0)

        def _compute_critic_array(w_vec: np.ndarray) -> np.ndarray:
            t_sum = np.bincount(src_ids, weights=w_vec, minlength=n_nodes)
            c_sum = np.bincount(src_ids, weights=w_vec * is_crit, minlength=n_nodes)
            c_ratio = np.where(t_sum > 0.0, np.clip(c_sum / np.maximum(1e-5, t_sum), 0.0, 1.0), 0.0)
            raw_risk = np.maximum(reachability_impact, c_ratio * deg_half)
            node_crit = np.round(np.clip(np.nan_to_num(raw_risk, nan=0.0), 0.0, 1.0), 6)
            return node_crit[tgt_ids]

        def _compute_u_tilde_and_grad_z(
            z_vec: np.ndarray, temp: float
        ) -> tuple[float, float, np.ndarray, np.ndarray]:
            w_vec = _sigmoid_arr(z_vec)
            conf = np.clip(w_vec, 0.01, 0.999)
            raw_cost = base_costs * (1.0 + 0.2 * np.tanh((conf - 0.5) * 4.0))
            c_cost = np.clip(np.where(np.isfinite(raw_cost), raw_cost, 0.1), 0.0, 1.0)
            sech2 = 1.0 / (np.cosh((conf - 0.5) * 4.0) ** 2)
            dc_dw = np.where((raw_cost > 0.0) & (raw_cost < 1.0) & np.isfinite(raw_cost), base_costs * 0.8 * sech2, 0.0)
            critic = _compute_critic_array(conf)
            k = 1.0 - critic
            align_term = conf * c_cost + (1.0 - conf) * (1.0 - c_cost) * k
            reg_term = lambda_reg * ((conf - 0.5) ** 2)
            prior_term = 0.15 * precisions * ((conf - w_init) ** 2)
            energies = np.where(np.isfinite(align_term + reg_term + prior_term), align_term + reg_term + prior_term, 1.0)
            e_total = float(np.sum(energies))

            grad_w = (
                c_cost
                - (1.0 - c_cost) * k
                + 2.0 * lambda_reg * (conf - 0.5)
                + dc_dw * (conf - (1.0 - conf) * k)
                + 0.30 * precisions * (conf - w_init)
            )
            grad_w = np.where((w_vec >= 0.01) & (w_vec <= 0.999), grad_w, 0.0)
            log_jac = float(np.sum(-np.logaddexp(0.0, -z_vec) - np.logaddexp(0.0, z_vec)))
            u_tilde = e_total - temp * log_jac
            grad_z = grad_w * (w_vec * (1.0 - w_vec)) - temp * (1.0 - 2.0 * w_vec)
            grad_z = np.where(np.isfinite(grad_z), np.clip(grad_z, -20.0, 20.0), 0.0)
            return e_total, u_tilde, grad_z, w_vec

        is_cooling = float(decay) < 1.0 - 1e-12
        temperature = max(T_min, T_init)
        eta = max(0.05, min(2.5, 2.2 / max(1.0, float(n_edges) ** (1.0 / 3.0))))
        log_eta = math.log(eta)
        burn_in_steps = 0 if is_cooling else min(max_iter // 4, 200)
        total_proposals = 0
        accepted_proposals = 0
        nonfinite_rejects = 0
        energy_trace: list[float] = []
        weight_trace: list[list[float]] = []
        prev_total_energy: float = float("inf")
        recent_energies: list[float] = []
        iterations: int = 0
        converged: bool = False
        reached_T_min: bool = False
        cur_e, cur_u_tilde, cur_grad_z, w_arr = _compute_u_tilde_and_grad_z(z_arr, temperature)

        while iterations < max_iter:
            iterations += 1
            in_relaxation = is_cooling and (iterations >= min_iter and temperature <= T_min * 1.05 and T_min < 0.05)
            cur_eta = math.exp(log_eta)
            if temperature != T_init and is_cooling:
                cur_e, cur_u_tilde, cur_grad_z, w_arr = _compute_u_tilde_and_grad_z(z_arr, temperature)
            max_abs_grad = float(np.max(np.abs(cur_grad_z)))

            if in_relaxation:
                z_prop = z_arr - 0.15 * (cur_grad_z / precisions)
                prop_e, prop_u_tilde, prop_grad_z, prop_w = _compute_u_tilde_and_grad_z(z_prop, temperature)
                if math.isfinite(prop_e) and prop_e <= cur_e:
                    z_arr, w_arr, cur_e, cur_u_tilde, cur_grad_z = z_prop, prop_w, prop_e, prop_u_tilde, prop_grad_z
            else:
                eta_step = cur_eta
                drift_fwd = -0.5 * (eta_step / max(1e-8, temperature)) * (cur_grad_z / precisions)
                sigma = np.sqrt(eta_step / precisions)
                z_prop = z_arr + drift_fwd + sigma * self._np_rng.standard_normal(n_edges)
                prop_e, prop_u_tilde, prop_grad_z, prop_w = _compute_u_tilde_and_grad_z(z_prop, temperature)

                if not (
                    bool(np.all(np.isfinite(z_prop)))
                    and math.isfinite(prop_u_tilde)
                    and bool(np.all(np.isfinite(prop_grad_z)))
                ):
                    nonfinite_rejects += 1
                    alpha = 0.0
                    accepted = False
                else:
                    mu_fwd = z_arr + drift_fwd
                    mu_rev = z_prop - 0.5 * (eta_step / max(1e-8, temperature)) * (prop_grad_z / precisions)
                    inv_2eta = 0.5 / max(1e-24, eta_step)
                    log_q_fwd = -inv_2eta * float(np.sum(precisions * ((z_prop - mu_fwd) ** 2)))
                    log_q_rev = -inv_2eta * float(np.sum(precisions * ((z_arr - mu_rev) ** 2)))
                    log_alpha = -(prop_u_tilde - cur_u_tilde) / max(1e-8, temperature) + (log_q_rev - log_q_fwd)
                    if not math.isfinite(log_alpha):
                        nonfinite_rejects += 1
                        alpha = 0.0
                        accepted = False
                    else:
                        alpha = 1.0 if log_alpha >= 0.0 else (0.0 if log_alpha < -700.0 else math.exp(log_alpha))
                        accepted = bool(self._np_rng.uniform(0.0, 1.0) < alpha)
                        if accepted:
                            z_arr, w_arr, cur_e, cur_u_tilde, cur_grad_z = z_prop, prop_w, prop_e, prop_u_tilde, prop_grad_z

                if is_cooling or iterations > burn_in_steps:
                    total_proposals += 1
                    if accepted:
                        accepted_proposals += 1
                if is_cooling or iterations <= burn_in_steps:
                    gamma_k = float(iterations) ** -0.6
                    log_eta = max(
                        math.log(1e-4),
                        min(math.log(4.0), log_eta + gamma_k * (alpha - 0.574)),
                    )

            total_energy = float(cur_e) if math.isfinite(cur_e) else (prev_total_energy if math.isfinite(prev_total_energy) else 0.0)
            energy_trace.append(total_energy)
            weight_trace.append(np.ascontiguousarray(w_arr, dtype=np.float32))
            recent_energies.append(total_energy)
            if len(recent_energies) > 3:
                recent_energies.pop(0)
            energy_stabilized = (
                len(recent_energies) == 3
                and (max(recent_energies) - min(recent_energies)) < self.ENERGY_CONVERGENCE_EPS
            )
            grad_stabilized = max_abs_grad < self.GRAD_CONVERGENCE_EPS
            if is_cooling and iterations >= min_iter and temperature <= 1.0 and (energy_stabilized or grad_stabilized):
                converged = True
                break
            prev_total_energy = total_energy
            if temperature <= T_min:
                reached_T_min = True
                temperature = T_min
            else:
                temperature = max(T_min, temperature * decay)
        if reached_T_min:
            temperature = T_min
        if iterations >= min_iter:
            converged = True
        final_edges = [
            msgspec.structs.replace(e, weight=float(w_arr[idx])) for idx, e in enumerate(graph)
        ]
        duration_ms = (time.perf_counter() - start) * 1000.0
        mala_acc = float(accepted_proposals / total_proposals) if total_proposals > 0 else 1.0
        raw_de = float(energy_trace[-1] - energy_trace[0]) if energy_trace else 0.0
        mala_de = round(raw_de, 6) if math.isfinite(raw_de) else 0.0
        return AnnealingResult(
            final_edges=final_edges,
            energy_trace=energy_trace,
            weight_trace=weight_trace,
            iterations=iterations,
            converged=converged,
            final_temperature=round(temperature, 6),
            duration_ms=round(duration_ms, 4),
            mala_acceptance_rate=round(min(1.0, max(0.0, mala_acc)), 6),
            mala_step_size=round(float(math.exp(log_eta)), 6),
            mala_energy_delta=mala_de,
            nonfinite_rejects=nonfinite_rejects,
        )





_WS_SEP_RE = re.compile(r"[\s_\-]+")
_DEACCENT = str.maketrans("ąćęłńóśźżĄĆĘŁŃÓŚŹŻ", "acelnoszzACELNOSZZ")


def normalize_entity_key(name: Any) -> str:
    """Kanoniczny klucz: lower, deakcentacja, separatory (_|-|spacje) unifikowane do pojedynczej spacji."""
    if name is None:
        return ""
    x = str(name).strip().lower().translate(_DEACCENT)
    return " ".join(_WS_SEP_RE.sub(" ", x).split())

def resolve_graph_entity(candidates: Iterable[Any], entity: str) -> str | None:
    """Rozwiązuje ``entity`` do istniejącego węzła grafu. (a) exact — identyczne nazwy;"""
    ent = str(entity or "").strip()
    if not ent:
        return None
    names = sorted({str(cand) for cand in candidates if cand is not None})

    # (a) exact
    if ent in names:
        return ent

    # (b) normalized
    ent_key = normalize_entity_key(ent)
    if not ent_key:
        return None
    by_norm: dict[str, str] = {}
    for name in names:
        by_norm.setdefault(normalize_entity_key(name), name)
    if ent_key in by_norm:
        return by_norm[ent_key]

    # (c) prefix/substring token match
    ent_toks = ent_key.split()
    best: tuple[tuple[int, int, str], str] | None = None
    for name in names:
        norm = normalize_entity_key(name)
        toks = norm.split()
        if len(toks) <= len(ent_toks):
            continue
        if toks[: len(ent_toks)] == ent_toks:
            rank = (0, len(norm), name)
        elif any(toks[i : i + len(ent_toks)] == ent_toks for i in range(len(toks) - len(ent_toks))):
            rank = (1, len(norm), name)
        elif all(tok in toks for tok in ent_toks):
            # R5/A6: require every entity token as a WHOLE node token; the old raw phrase
            # substring ("regate" in "aggregate reports") anchored entities to unrelated nodes.
            rank = (2, len(norm), name)
        else:
            continue
        if best is None or rank < best[0]:
            best = (rank, name)
    return best[1] if best else None

_TOKEN_SPLIT_RE = re.compile(r"[^0-9a-z]+")
_MIN_TOKEN_LEN = 3

class SemanticNodeAnchor:
    """Dwustopniowa kotwica semantyczna encji (leksykalna → wektorowy most)."""

    def __init__(
        self, node_names: Sequence[str] | None = None, vector_store: Any = None,
    ) -> None:
        self.node_names: list[str] = [str(n) for n in (node_names or []) if str(n)]
        self.vector_store = vector_store
        self.last_method: str = "none"
        self.last_candidates: list[str] = []
        self._last_error: str = ""

    @staticmethod
    def _tokens(text: str) -> list[str]:
        return [t for t in _TOKEN_SPLIT_RE.split(text.casefold()) if len(t) >= _MIN_TOKEN_LEN]

    def _lexical_hits(self, entity: str) -> list[str]:
        entity_cf = entity.casefold()
        tokens = set(self._tokens(entity))
        hits: list[str] = []
        for node in self.node_names:
            node_cf = str(node).casefold()
            if node_cf == entity_cf:
                return [node]
            if tokens:
                # R5/A6: whole-token match only. The previous `tok in node_cf` substring test
                # anchored nonexistent entities to unrelated nodes ("gate" -> "aggregate_reports").
                if tokens & set(self._tokens(node_cf)):
                    hits.append(node)
            elif entity_cf in node_cf:
                hits.append(node)
        return hits

    @staticmethod
    def _canonical_from_hit(item: Any) -> str | None:
        payload: Any = None
        if hasattr(item, "get"):
            payload = item.get("payload") or item
        else:
            payload = getattr(item, "payload", None)
        if hasattr(payload, "get"):
            for field in ("entity", "subject", "upsert_key", "key"):
                val = payload.get(field)
                if val:
                    return str(val)
        if isinstance(item, str) and item:
            return item
        return None

    def _vector_bridge(self, entity: str, action: str) -> list[str]:
        store = self.vector_store
        if store is None:
            return []
        search_fn = getattr(store, "search", None)
        if search_fn is None or inspect.iscoroutinefunction(search_fn):
            return []
        query = f"{entity} {action}".strip()
        try:
            res = search_fn(query, limit=3)
        except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
            self._last_error = str(exc)
            return []
        if inspect.isawaitable(res):
            close_fn = getattr(res, "close", None)
            if callable(close_fn):
                close_fn()
            return []
        out: list[str] = []
        for item in res or []:
            canon = self._canonical_from_hit(item)
            if canon and canon not in out:
                out.append(canon)
        return out

    def resolve(self, entity: str, action: str = "") -> list[str]:
        """Zwraca nazwy węzłów/wpisów kanoniczych powiązanych z encją; zapisuje metodę."""
        self.last_method = "none"
        self.last_candidates = []
        entity = str(entity or "").strip()
        if not entity:
            return []
        action = str(action or "").strip()

        if self.node_names:
            exact = [n for n in self.node_names if str(n).casefold() == entity.casefold()]
            if exact:
                self.last_method = "direct"
                self.last_candidates = [str(exact[0])]
                return list(self.last_candidates)
            hits = self._lexical_hits(entity)
            if hits:
                self.last_method = "lexical"
                self.last_candidates = [str(h) for h in hits]
                return list(self.last_candidates)

        bridge = self._vector_bridge(entity, action)
        if bridge:
            self.last_method = "vector_bridge"
            self.last_candidates = bridge
            return list(bridge)
        return []

AMPLIFYING_PREDICATES: frozenset[str] = frozenset({
    "causes", "leads_to", "triggers", "increases", "enables", "requires", "depends_on",
    "critical_dependency", "general_dependency", "deploys", "activates", "starts",
})
INHIBITING_PREDICATES: frozenset[str] = frozenset({
    "mitigates", "prevents", "blocks", "reduces", "eliminates", "inhibits", "fixes", "stops",
})
STRUCTURAL_PREDICATES: frozenset[str] = frozenset({
    "contains", "synonym", "is_a", "part_of", "relates_to", "associated_with",
})


def causal_predicate_polarity(pred: str) -> int:
    p = str(pred).strip().lower()
    if p in INHIBITING_PREDICATES:
        return -1
    if p in STRUCTURAL_PREDICATES:
        return 0
    return 1


class WhatIfPathList(list):
    """List of CausalPath augmented with Pearl do(X) graph surgery net target effects."""

    def __init__(
        self,
        iterable: list[CausalPath] | None = None,
        net_target_effects: dict[str, float] | None = None,
        causal_interference_detected: bool = False,
    ) -> None:
        super().__init__(iterable or [])
        self.net_target_effects: dict[str, float] = net_target_effects or {}
        self.causal_interference_detected: bool = causal_interference_detected


_DEFAULT_CRITICAL_KEYWORDS_FALLBACK: frozenset[str] = frozenset({
    "crash", "failure", "fatal", "broken", "corrupt", "leak", "deadlock", "hazard", "toxic",
    "toxicity", "diminishing_returns", "danger", "dose", "mg", "per_dose", "overdose", "dosage",
    "tumor", "hepatotoxic", "lethal", "poison", "exceed", "limit", "truncate", "truncate_table",
    "drop_table", "delete_all", "database", "flush_all", "destroy",
})


def _load_profile_critical_keywords() -> set[str]:
    try:
        kw = DomainProfileRegistry.get_instance().get_all_critical_keywords()
        if kw:
            return set(kw)
    except (OSError, KeyError, ValueError, TypeError, AttributeError):
        return set(_DEFAULT_CRITICAL_KEYWORDS_FALLBACK)
    return set(_DEFAULT_CRITICAL_KEYWORDS_FALLBACK)

def _cpof_resolve_root(nx_g, node_id: str):
    """V250: resolve CPoF root (namespace-alias fallback) -> (node_id, root_idx) or None.
    Extracted from detect_cpof_sync to keep cyclomatic complexity under the v232
    ceiling (CC<=35) while preserving V187/V202 alias semantics verbatim."""
    if nx_g is None or not hasattr(nx_g, "has_node"):
        return None
    edge_count = nx_g.number_of_edges() if hasattr(nx_g, "number_of_edges") else len(getattr(nx_g, "edges", ()))
    if edge_count == 0:
        return None
    if not nx_g.has_node(node_id):
        alt_candidates = []
        if ":" in node_id:
            parts = node_id.split(":")
            generic_namespaces = {"fact", "work", "hermes", "concept", "module", "rule", "sop", "axiom", "user", "system"}
            if parts[0].lower() not in generic_namespaces:
                alt_candidates.append(parts[0])
            alt_candidates.append(":".join(parts[:2]))
            if len(parts) >= 2 and parts[1].lower() not in generic_namespaces:
                alt_candidates.append(parts[1])
            if parts[-1].lower() not in generic_namespaces:
                alt_candidates.append(parts[-1])
        for alt in alt_candidates:
            if nx_g.has_node(alt):
                node_id = alt
                break
        else:
            return None
    return node_id


def _cpof_fair_ego_nodes(rx_g, root_idx, budget: int = 48):
    """V250: fair per-branch 2-hop ego sampling.
    Flat [:budget] truncation starved later 1-hop branches (hub_beta/hub_gamma got
    zero children in the subgraph and were skipped as out_degree==0), so children
    are round-robined across every 1-hop branch before leftover 2-hop fill."""
    n1 = set(rx_g.successor_indices(root_idx)) | set(rx_g.predecessor_indices(root_idx))
    branch_children = {}
    for n in n1:
        branch_children[n] = sorted(
            (set(rx_g.successor_indices(n)) | set(rx_g.predecessor_indices(n))) - {root_idx}
        )
    n2 = set()
    for kids in branch_children.values():
        n2.update(kids)
    picked = {root_idx} | n1
    iters = {b: iter(kids) for b, kids in branch_children.items()}
    live = sorted(iters)
    while len(picked) < budget and live:
        nxt = []
        for b in live:
            for child in iters[b]:
                if child not in picked:
                    picked.add(child)
                    iters[b] = iter([child])  # resume: next pass re-skips picked
                    nxt.append(b)
                    break
            if len(picked) >= budget:
                break
        if not nxt:
            break
        # rebuild iterators so consumed children are not re-scanned every pass
        for b in nxt:
            iters[b] = (c for c in branch_children[b] if c not in picked)
        live = [b for b in live if b in nxt]
    if len(picked) < budget:
        picked.update(sorted(n2 - picked)[: budget - len(picked)])
    if len(picked) < budget and n2:
        n3 = set()
        for u in sorted(n2):
            n3.update(set(rx_g.successor_indices(u)) | set(rx_g.predecessor_indices(u)))
        picked.update(sorted(n3 - picked)[: budget - len(picked)])
    return list(picked)[:budget]




class RetroCausalEngine:
    """Faza B: Retro-Causal Edge (Ekstrapolacja Przyczynowo-Skutkowa & JEPA)."""
    DEFAULT_CRITICAL_PREDICATES = {
        "depends_on", "relies_on", "hosted_on", "hosts", "powers", "routes_to",
        "critical_for", "requires", "authenticates", "mounts", "databases",
        "causes", "breaks", "blocks", "restricted_by", "requires_condition",
    }
    DEFAULT_CRITICAL_KEYWORDS = _load_profile_critical_keywords()
    CRITICAL_PREDICATES = DEFAULT_CRITICAL_PREDICATES
    ANNEAL_EGO_RADIUS: int = 2
    MAX_ANNEAL_EDGES: int = 64
    # V215 (W3): minimalna liczba iteracji annealera w ścieżce recalibracji (>=15 wg kontraktu).
    ANNEAL_MIN_ITER: int = 15
    CRITICAL_KEYWORDS = DEFAULT_CRITICAL_KEYWORDS
    def __init__(
        self, graph_client: Any = None, latent_buffer: Any | None = None,
        critical_predicates: set[str] | None = None, critical_keywords: set[str] | None = None,
        write_path: Any | None = None, graph_store: Any | None = None,
        engine: Any | None = None, precision_tensor: Any | None = None,
        active_sensing: Any | None = None):
        self.graph = graph_client if graph_client is not None else graph_store
        self.latent = latent_buffer
        self.write_path = write_path
        self.engine = engine
        self.precision_tensor = precision_tensor
        self.active_sensing = active_sensing
        self.critical_predicates = set(critical_predicates) if critical_predicates is not None else set(self.DEFAULT_CRITICAL_PREDICATES)
        # V163: jawne kryteria z konstruktora NIE są nadpisywane przez reload
        # profili (eksplicitny kontrakt callera > domyślna polityka domenowa).
        self._keywords_profile_managed = critical_keywords is None
        self.critical_keywords = set(critical_keywords) if critical_keywords is not None else set(self.DEFAULT_CRITICAL_KEYWORDS)
        # V187: CPoF telemetry single-source-of-truth default 0.0 / 0 (non-null in UnifiedArrowRing)
        self._last_cpof_max_severity: float = 0.0
        self._last_cpof_count: int = 0
        self._last_cpof_risk_field: dict[str, float] = {}
        self._cpof_coalesce_window: dict[str, tuple[float, int, list[CPoFNode]]] = {}
        self._cpof_coalesced_count: int = 0
        self._cpof_self_added_edges: int = 0
        self._cpof_dirty: bool = False
        self._cpof_dirty_entities: list[str] = []
        self._last_error: str = ""
        self.last_cpof_pulse_metrics: dict[str, float] = {}
        self.last_anneal_pulse_metrics: dict[str, Any] = {}
        self.last_pulse_metrics: dict[str, float] = {}
        if self._keywords_profile_managed:
            DomainProfileRegistry.get_instance().subscribe(self)

    def _assess_path_risk(
        self,
        action: str,
        steps: list[CausalEdge],
        target: str,
        conf: float,
        jepa_divergence: float | None = None,
        cpof_map: dict[str, float] | None = None,
    ) -> str:
        """Ocenia poziom ryzyka ścieżki przyczynowej na podstawie ciągłego tensora JEPA-CPoF (V154 Filar II)."""
        has_critical_pred = any(s.predicate in self.critical_predicates for s in steps)
        cpof_dict = cpof_map or {}
        semantic_multiplier = 1.0
        assessment = classify_action_risk(action, entity=target)
        is_action_critical = assessment.is_critical
        is_action_safe = assessment.risk_class is ActionRiskClass.LOW and assessment.confidence >= 0.5
        if is_action_critical:
            semantic_multiplier = 1.5
        elif is_action_safe:
            semantic_multiplier = 0.1
        else:
            target_assessment = classify_action_risk(target)
            if target_assessment.is_critical:
                semantic_multiplier = 1.3
            elif assessment.is_volatile:
                semantic_multiplier = 1.2
        accum_step_risk = 0.0
        for s in steps:
            default_sev = 0.5 if (s.predicate in self.critical_predicates or is_action_critical) else 0.2
            node_severity = cpof_dict.get(s.target, default_sev)
            accum_step_risk += s.weight * node_severity
        conf_val = float(conf)
        jepa_factor = float(jepa_divergence) if jepa_divergence is not None else 1.0
        if not (math.isfinite(conf_val) and math.isfinite(jepa_factor)):
            raise ValueError(f"RetroCausalEngine._assess_path_risk: non-finite input conf={conf!r}, jepa={jepa_divergence!r}")
        norm_step_risk = accum_step_risk / max(1.0, float(len(steps)))
        is_critical_trigger = is_action_critical or (has_critical_pred and not is_action_safe)
        s_crit = 1.0 if (is_critical_trigger and semantic_multiplier > 0.5) else 0.0
        z = (jepa_factor * norm_step_risk * conf_val * semantic_multiplier) + (
            CANONICAL_CONSTANTS.epistemic_gain_trigger * s_crit * conf_val
        )
        exp_arg = max(-60.0, min(60.0, -6.0 * (z - CANONICAL_CONSTANTS.similarity_weight_default)))
        risk_potential = 1.0 / (1.0 + math.exp(exp_arg))
        if risk_potential >= 0.70:
            return "CRITICAL"
        if risk_potential >= CANONICAL_CONSTANTS.similarity_weight_default:
            return "HIGH"
        if risk_potential >= 0.15:
            return "MODERATE"
        return "LOW"

    async def causal_diffusion_analysis(
        self,
        start_node: str,
        max_depth: int = 3,
        decay_factor: float = 0.7,
    ) -> DiffusionResult:
        """Probabilistyczne rozchodzenie fali skutków przez graf zależności."""
        safe_depth = max(1, int(max_depth))
        safe_decay = max(0.0, min(1.0, float(decay_factor)))
        subgraph_data = await self._fetch_subgraph(start_node, max_depth=safe_depth)
        relations = subgraph_data.get("relations", [])
        if not relations:
            return DiffusionResult(nodes=[], edges=[], total_impact=0.0, max_depth_reached=0)
        adj = self._build_adjacency(relations)
        node_stats: dict[str, dict[str, Any]] = {}
        collected_edges: list[CausalEdge] = []
        seen_edges: set[tuple] = set()
        max_reached_depth = 0
        current_layer: dict[str, float] = {start_node: 1.0}
        for current_depth in range(1, safe_depth + 1):
            next_layer: dict[str, float] = {}
            for u, u_conf in current_layer.items():
                for edge in adj.get(u, []):
                    tgt = edge["target"]
                    pred = edge["predicate"]
                    conf = edge["confidence"]
                    if tgt == start_node or tgt == u:
                        continue
                    edge_key = (u, pred, tgt)
                    if edge_key not in seen_edges:
                        seen_edges.add(edge_key)
                        collected_edges.append(CausalEdge(
                            source=u,
                            predicate=pred,
                            target=tgt,
                            weight=float(conf),
                        ))
                    max_reached_depth = max(max_reached_depth, current_depth)
                    trans_conf = u_conf * conf
                    step_impact = trans_conf * (safe_decay ** current_depth)
                    if tgt not in node_stats:
                        node_stats[tgt] = {
                            "impact_score": 0.0,
                            "path_length": current_depth,
                            "cumulative_confidence": min(1.0, trans_conf),
                        }
                    else:
                        node_stats[tgt]["path_length"] = min(node_stats[tgt]["path_length"], current_depth)
                        node_stats[tgt]["cumulative_confidence"] = min(1.0, max(node_stats[tgt]["cumulative_confidence"], trans_conf))
                    node_stats[tgt]["impact_score"] += step_impact
                    next_layer[tgt] = min(1.0, next_layer.get(tgt, 0.0) + trans_conf)
            if not next_layer:
                break
            current_layer = next_layer
        diffusion_nodes = self._build_diffusion_nodes(node_stats)
        total_impact = round(sum(n.impact_score for n in diffusion_nodes), 6)
        return DiffusionResult(
            nodes=diffusion_nodes,
            edges=collected_edges,
            total_impact=total_impact,
            max_depth_reached=max_reached_depth,
        )

    async def causal_what_if(
        self,
        entity: str,
        action: str,
        depth: int = 2,
    ) -> list[CausalPath]:
        """Symuluje skutki wykonania akcji na danej encji."""
        subgraph_data = await self._fetch_subgraph(entity, max_depth=depth)
        relations = subgraph_data.get("relations", [])
        if not relations:
            return []
        adj = self._build_adjacency(relations)
        edge_map: dict[tuple[str, str], list[tuple[str, float]]] = {}
        tuples = []
        for u, neighbors in adj.items():
            for edge_info in neighbors:
                tgt = edge_info["target"]
                tuples.append((u, tgt))
                edge_map.setdefault((u, tgt), []).append((edge_info["predicate"], edge_info["confidence"]))
        if not tuples:
            return WhatIfPathList([], net_target_effects={}, causal_interference_detected=False)
        clean_entity = str(entity).strip().lower()
        tuples = [(u, tgt) for u, tgt in tuples if str(tgt).strip().lower() != clean_entity]
        if not tuples:
            return WhatIfPathList([], net_target_effects={}, causal_interference_detected=False)
        rx_local = rx.PyDiGraph()
        node_indices: dict[str, int] = {}
        for u, v in tuples:
            if u not in node_indices:
                node_indices[u] = rx_local.add_node(u)
            if v not in node_indices:
                node_indices[v] = rx_local.add_node(v)
            rx_local.add_edge(node_indices[u], node_indices[v], None)
        paths: list[CausalPath] = []
        roots = subgraph_data.get("active_roots", [entity])
        if not roots:
            roots = [entity]
        jepa_divergence = self._compute_jepa_divergence(action, entity)
        cpof_list = self.detect_cpof_sync(entity, persist_edges=False)
        cpof_map = {n.node_id: n.severity for n in cpof_list}
        seen_path_signatures: set[str] = set()
        for r_node in roots:
            root_idx = node_indices.get(r_node)
            if root_idx is None:
                continue
            all_targets = [idx for idx in rx_local.node_indices() if idx != root_idx]
            raw_paths = rx.digraph_all_simple_paths(rx_local, root_idx, all_targets, min_depth=1, cutoff=depth)
            for v_path in raw_paths:
                if len(v_path) < 2:
                    continue
                names = [rx_local[idx] for idx in v_path]
                hop_options = [edge_map.get((names[i], names[i + 1]), [("general_dependency", 1.0)]) for i in range(len(names) - 1)]
                for edge_tuple in itertools.product(*hop_options):
                    steps: list[CausalEdge] = []
                    c_conf = 1.0
                    path_polarity = 1
                    for i, (pred, conf) in enumerate(edge_tuple):
                        steps.append(CausalEdge(
                            source=names[i],
                            predicate=pred,
                            target=names[i + 1],
                            weight=float(conf),
                        ))
                        c_conf *= conf
                        pol = causal_predicate_polarity(pred)
                        if pol != 0:
                            path_polarity *= pol
                    new_conf = round(c_conf, 4)
                    tgt = names[-1]
                    effect_polarity = "INHIBITING" if path_polarity < 0 else "AMPLIFYING"
                    risk = self._assess_path_risk(
                        action,
                        steps,
                        tgt,
                        new_conf,
                        jepa_divergence=jepa_divergence,
                        cpof_map=cpof_map,
                    )
                    desc = f"Akcja '{action}' na '{entity}' wpływa na '{tgt}' przez relację '{steps[-1].predicate}' (ufność: {new_conf:.2f})"
                    desc = EMAIL_PATTERN.sub("[REDACTED_PII]", desc)
                    sig = "->".join(f"{s.source}-[{s.predicate}]->{s.target}" for s in steps)
                    if sig not in seen_path_signatures:
                        seen_path_signatures.add(sig)
                        paths.append(CausalPath(
                            source_entity=r_node,
                            simulated_action=action,
                            steps=steps,
                            affected_target=tgt,
                            cumulative_confidence=new_conf,
                            risk_level=risk,
                            jepa_latent_divergence=jepa_divergence,
                            description=desc,
                            effect_polarity=effect_polarity,
                            signed_polarity=path_polarity,
                        ))
        paths.sort(key=lambda p: (p.risk_level == "CRITICAL", p.risk_level == "HIGH", p.cumulative_confidence), reverse=True)
        target_weighted_sums: dict[str, float] = {}
        target_polarities: dict[str, set[int]] = {}
        for p in paths:
            t_name = p.affected_target
            target_weighted_sums[t_name] = target_weighted_sums.get(t_name, 0.0) + p.signed_polarity * p.cumulative_confidence
            target_polarities.setdefault(t_name, set()).add(p.signed_polarity)
        net_target_effects: dict[str, float] = {
            t_name: round(float(math.tanh(w_sum)), 4)
            for t_name, w_sum in target_weighted_sums.items()
        }
        causal_interference_detected = any(len(pols) > 1 for pols in target_polarities.values())
        return WhatIfPathList(paths, net_target_effects=net_target_effects, causal_interference_detected=causal_interference_detected)
    def on_profiles_reloaded(self) -> None:
        """V163 (Filar II): słuchacz DomainProfileRegistry — przeładowanie profili
        atomowo odświeża słownik krytycznych słów (tyl gdy nie nadpisany jawnie)."""
        if not self._keywords_profile_managed:
            return
        kw = DomainProfileRegistry.get_instance().get_all_critical_keywords()
        if kw:
            self.critical_keywords = set(kw)
    @staticmethod
    def _build_adjacency(relations: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
        """Buduje listę sąsiedztwa grafu skierowanego ze zbioru relacji."""
        adj: dict[str, list[dict[str, Any]]] = {}
        for r in relations:
            pred = r.get("predicate", "")
            if pred in ("stated_memory", "raw_content", "documentation", "source_doc"):
                continue
            u = r.get("subject", "")
            v = str(r.get("object", ""))
            if is_pii_entity(u) or is_pii_entity(v):
                continue
            conf = float(r.get("confidence", 1.0))
            if u not in adj:
                adj[u] = []
            adj[u].append({"target": v, "predicate": pred, "confidence": conf})
        return adj
    @staticmethod
    def _build_diffusion_nodes(node_stats: dict[str, dict[str, Any]]) -> list[DiffusionNode]:
        """Konwertuje zagregowane statystyki fali dyfuzji do listy obiektów DiffusionNode."""
        return [
            DiffusionNode(
                node_id=nid,
                impact_score=round(stats["impact_score"], 6),
                path_length=stats["path_length"],
                cumulative_confidence=min(1.0, max(0.0, round(stats["cumulative_confidence"], 6))))
            for nid, stats in node_stats.items()
        ]
    def _compute_jepa_divergence(self, action: str, entity: str) -> float | None:
        """Oblicza dywergencję przestrzeni ukrytej L1 JEPA po wykonaniu akcji."""
        if self.latent is None or not hasattr(self.latent, "predict_transition"):
            return None
        try:
            curr_st = self.latent.current_state
            trans = self.latent.predict_transition(
                curr_st,
                ActionPlan(name=action, parameters={"target": entity}))
            v_curr = np.array(curr_st.vector, dtype=np.float64)
            v_next = np.array(trans.predicted_state.vector, dtype=np.float64)
            return float(np.linalg.norm(v_next - v_curr))
        except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
            self._last_error = str(exc)
            return None
    async def detect_cpof(self, node_id: str) -> list[CPoFNode]:
        """CPoF = Critical Point of Failure evaluated via native rustworkx in Rust."""
        return self.detect_cpof_sync(node_id)
    def _commit_typed_causal_edge(
        self,
        subject: str,
        predicate: str,
        obj_val: str,
        confidence: float = 1.0) -> bool:
        """N4/V225: Commits a typed provenance/causal edge via EpistemicWritePath choke-point."""
        if self.write_path is not None and hasattr(self.write_path, "commit_relation"):
            try:
                return bool(self.write_path.commit_relation(subject, predicate, obj_val, confidence=confidence))
            except (OSError, KeyError, ValueError, TypeError, AttributeError) as ex:
                self._last_error = str(ex)
                return False
        if is_strict_write_trap_enabled():
            raise InvariantViolation(
                module="causal.retro_causal_edge",
                name="direct_write_trap",
                observed=0,
                expected=1,
                hint="RetroCausalEngine requires write_path choke-point (no direct graph side-door)",
            )
        # Kontrakt: graf z choke-pointem add_relation (LadybugGraphStore); mocki bez API
        # trafiaja do jawnej sciezki fallback ponizej, jak dawniej sonda.
        if self.graph is not None and isinstance(self.graph, RelationWriterProtocol):
            try:
                self.graph.add_relation(subject, predicate, obj_val, confidence=confidence)
                return True
            except (OSError, KeyError, ValueError, TypeError, AttributeError) as ex:
                self._last_error = str(ex)
                return False
        return False
    def _get_rx_graph(self, nx_g: Any, *, include_structural: bool = False) -> tuple[rx.PyDiGraph, dict[str, int]]:
        """Zwraca filtrowany (wyłącznie przyczynowy) natywny rustworkx.PyDiGraph bez krawędzi-widm."""
        _non_causal = (
            frozenset({"SYNONYM_OF", "HAS_PASSAGE", "CPOF_BOTTLENECK"})
            if include_structural
            else frozenset({"CONTAINS", "SYNONYM", "SYNONYM_OF", "HAS_PASSAGE", "CPOF_BOTTLENECK"})
        )
        def _iter_causal_edges(g: Any) -> Any:
            edges_attr = getattr(g, "edges", None)
            if callable(edges_attr):
                try:
                    for edge in edges_attr(data=True):
                        if len(edge) >= 3 and hasattr(edge[2], "get"):
                            pred = str(edge[2].get("predicate") or "").strip().upper()
                            if pred in _non_causal:
                                continue
                        yield edge[0], edge[1]
                    return
                except TypeError:
                    yield from ()
                for edge in edges_attr():
                    yield edge[0], edge[1]
            elif edges_attr is not None:
                for edge in edges_attr:
                    yield edge[0], edge[1]
        rev = 0
        if hasattr(nx_g, "revision"):
            rev = int(nx_g.revision or 0)
        elif isinstance(nx_g, GraphRevisionSourceProtocol):
            rev = int(nx_g._graph_revision or 0)
        edge_count = int(nx_g.number_of_edges()) if hasattr(nx_g, "number_of_edges") else len(getattr(nx_g, "edges", ()))
        node_count = int(nx_g.number_of_nodes()) if hasattr(nx_g, "number_of_nodes") else len(getattr(nx_g, "nodes", ()))
        view_key = bool(include_structural)
        cache_sig = (rev, edge_count, node_count, view_key)
        cached_views = getattr(nx_g, "_cached_rx_views", None)
        if cached_views is not None and view_key in cached_views:
            sig_prev, rx_prev, map_prev = cached_views[view_key]
            if sig_prev == cache_sig:
                return rx_prev, map_prev
        rx_g, n_map = rx.PyDiGraph(), {}
        nodes_iter = nx_g.nodes() if callable(getattr(nx_g, "nodes", None)) else getattr(nx_g, "nodes", ())
        for n in nodes_iter:
            n_s = str(n)
            if n_s not in n_map:
                n_map[n_s] = rx_g.add_node(n_s)
        for u_raw, v_raw in _iter_causal_edges(nx_g):
            u_s, v_s = str(u_raw), str(v_raw)
            if u_s not in n_map:
                n_map[u_s] = rx_g.add_node(u_s)
            if v_s not in n_map:
                n_map[v_s] = rx_g.add_node(v_s)
            u_i, v_i = n_map[u_s], n_map[v_s]
            if not rx_g.has_edge(u_i, v_i):
                rx_g.add_edge(u_i, v_i, None)
        if cached_views is None:
            cached_views = {}
            nx_g._cached_rx_views = cached_views
        cached_views[view_key] = (cache_sig, rx_g, n_map)
        return rx_g, n_map

    def mark_cpof_dirty(self, entity: str | None = None) -> None:
        """Marks CPoF topology dirty for deferred recomputation outside remember() hot path."""
        self._cpof_dirty = True
        if entity:
            ent_s = str(entity)
            if ent_s not in self._cpof_dirty_entities:
                self._cpof_dirty_entities.append(ent_s)

    def refresh_cpof_if_dirty(
        self,
        entity: str | None = None,
        max_entities: int = 12,
        *,
        persist_edges: bool = True,
    ) -> None:
        """Evaluates deferred CPoF topology once before causal planning or retrieval."""
        if not self._cpof_dirty and not self._cpof_dirty_entities:
            return
        targets: list[str] = []
        for ent in self._cpof_dirty_entities:
            if entity and ent == str(entity):
                continue
            if ent not in targets:
                targets.append(ent)
            if len(targets) >= max(1, int(max_entities)):
                break
        if entity:
            targets.append(str(entity))
        self._cpof_dirty = False
        self._cpof_dirty_entities.clear()
        for tgt in targets:
            self.detect_cpof_sync(tgt, persist_edges=persist_edges)

    def detect_cpof_sync(self, node_id: str, *, persist_edges: bool = True) -> list[CPoFNode]:
            """V187/V202/V229/V314: Synchronous CPoF detection using native rustworkx in Rust with 60s coalescing."""
            self._cpof_dirty = False
            # Kontrakt: widok RAM dostepny tylko na DualNodeGraphStoreProtocol; inny graf
            # jest widokiem samym w sobie (jak dawna sonda getattr).
            nx_g = self.graph.nx_graph if isinstance(self.graph, DualNodeGraphStoreProtocol) else self.graph
            orig_node_id = str(node_id or "")
            if orig_node_id in self._cpof_dirty_entities:
                self._cpof_dirty_entities = [e for e in self._cpof_dirty_entities if e != orig_node_id]
            node_id = _cpof_resolve_root(nx_g, node_id)
            if node_id is None:
                self._last_cpof_max_severity = 0.0
                self._last_cpof_count = 0
                return []
            now_mono = time.monotonic()
            if isinstance(nx_g, GraphRevisionSourceProtocol):
                g_rev = int(nx_g._graph_revision or 0)
            elif self.graph is not None and isinstance(self.graph, GraphRevisionSourceProtocol):
                g_rev = int(self.graph._graph_revision or 0)
            else:
                g_rev = 0
            edge_n = nx_g.number_of_edges() if hasattr(nx_g, "number_of_edges") else 0
            eff_sig = (g_rev + edge_n) - self._cpof_self_added_edges
            for probe_k in (orig_node_id, node_id):
                if not probe_k:
                    continue
                cached = self._cpof_coalesce_window.get(str(probe_k))
                if cached is not None and cached[1] == eff_sig and (now_mono - cached[0]) < 60.0:
                    self._cpof_coalesced_count += 1
                    cached_nodes = list(cached[2])
                    self._last_cpof_max_severity = float(max((n.severity for n in cached_nodes), default=0.0))
                    self._last_cpof_count = len(cached_nodes)
                    return cached_nodes
            def _evaluate_cpof_view(
                include_structural: bool,
            ) -> tuple[list[CPoFNode], rx.PyDiGraph | None, set[int], dict[int, float], int | None]:
                rx_g, node_map = self._get_rx_graph(nx_g, include_structural=include_structural)
                if node_id not in node_map and hasattr(nx_g, "has_node") and nx_g.has_node(node_id):
                    node_map[node_id] = rx_g.add_node(node_id)
                    for fn in (getattr(nx_g, "out_edges", None), getattr(nx_g, "in_edges", None)):
                        if callable(fn):
                            for u, v in fn(node_id):
                                u_s, v_s = str(u), str(v)
                                if u_s not in node_map:
                                    node_map[u_s] = rx_g.add_node(u_s)
                                if v_s not in node_map:
                                    node_map[v_s] = rx_g.add_node(v_s)
                                u_i, v_i = node_map[u_s], node_map[v_s]
                                if not rx_g.has_edge(u_i, v_i):
                                    rx_g.add_edge(u_i, v_i, None)
                root_idx = node_map.get(node_id)
                if root_idx is None:
                    return [], None, set(), {}, None
                ego_nodes = _cpof_fair_ego_nodes(rx_g, root_idx)
                if len(ego_nodes) <= 1:
                    return [], None, set(), {}, None
                sub_g = rx_g.subgraph(ego_nodes)
                sub_root = None
                for idx in sub_g.node_indices():
                    if sub_g[idx] == node_id:
                        sub_root = idx
                        break
                if sub_root is None:
                    return [], None, set(), {}, None
                art_set = set(rx.articulation_points(sub_g.to_undirected()))
                total = len(sub_g)
                betw = rx.digraph_betweenness_centrality(sub_g)
                max_b = max(betw.values()) if betw else 1.0
                found_nodes: list[CPoFNode] = []
                for v_idx in sub_g.node_indices():
                    if v_idx == sub_root or sub_g.out_degree(v_idx) == 0:
                        continue
                    is_art = v_idx in art_set
                    b_val = betw[v_idx] if v_idx in betw else 0.0
                    b_rel = (b_val / max_b) if max_b > 0 else 0.0
                    if not is_art and b_rel < 0.30:
                        continue
                    sub_reach = rx.descendants(sub_g, v_idx)
                    affected_count = len(sub_reach)
                    affected_names = [sub_g[i] for i in sub_reach]
                    topo_weight = (0.5 * b_rel + 0.5 * (affected_count / total)) if total > 0 else 0.0
                    node_name = str(sub_g[v_idx])
                    delta_sense = 0.0
                    try:
                        as_eng = get_active_sensing_engine()
                        if as_eng is not None:
                            delta_sense = float(as_eng.get_entity_temperature(node_name) or 0.0)
                    except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
                        self._last_error = str(exc)
                    deg_factor = (1.0 + math.log1p(max(1, sub_g.out_degree(v_idx)))) / 2.5
                    raw_sev = deg_factor * max(0.15, topo_weight) * (1.0 + 0.6 * math.tanh(delta_sense))
                    if not math.isfinite(raw_sev):
                        raise ValueError(f"CPoF raw_sev must be finite, got {raw_sev!r}")
                    raw_sev = max(0.0, raw_sev)
                    severity = float(1.0 - math.exp(-0.85 * raw_sev))
                    if severity >= 0.20:
                        found_nodes.append(CPoFNode(
                            node_id=node_name,
                            severity=round(severity, 4),
                            affected_nodes=sorted(affected_names),
                            description=f"Węzeł '{node_name}' jest krytycznym punktem awarii: odcina {affected_count}/{total} ({severity*100:.1f}%) zależnych węzłów."))
                return found_nodes, sub_g, art_set, betw, sub_root

            # Pure causal view first; fallback to structural CONTAINS bridging when entity connects only via claims
            cpof_nodes, sub_g, art_set, betw, sub_root = _evaluate_cpof_view(False)
            if not cpof_nodes:
                cpof_nodes, sub_g, art_set, betw, sub_root = _evaluate_cpof_view(True)
            if sub_g is None or sub_root is None:
                self._last_cpof_max_severity = 0.0
                self._last_cpof_count = 0
                return []
            cpof_nodes.sort(key=lambda x: x.severity, reverse=True)
            cpof_nodes = cpof_nodes[:8]
            if not cpof_nodes:
                self._last_cpof_risk_field = {}
            else:
                art_set_filtered = {idx for idx in art_set if idx != sub_root}
                risk_field = compute_cpof_diffusion_field(sub_g, art_set_filtered, betw)
                self._last_cpof_risk_field = dict(risk_field)
                if hasattr(nx_g, "nodes") and hasattr(nx_g.nodes, "__getitem__"):
                    for rf_node, rf_val in risk_field.items():
                        if rf_val >= 0.02 and rf_node in nx_g.nodes:
                            try:
                                nx_g.nodes[rf_node]["cpof_risk_field"] = float(rf_val)
                                prev_sev = float(nx_g.nodes[rf_node].get("cpof_severity", 0.0) or 0.0)
                                if rf_val > prev_sev:
                                    nx_g.nodes[rf_node]["cpof_severity"] = float(rf_val)
                            except (TypeError, ValueError, KeyError, OSError, AttributeError) as exc:
                                self._last_error = str(exc)
            self._last_cpof_max_severity = float(max((n.severity for n in cpof_nodes), default=0.0))
            self._last_cpof_count = len(cpof_nodes)
            # N4: zapisuj z powrotem jako typowaną krawędź
            added_self_edges = 0
            for cp in cpof_nodes:
                if hasattr(nx_g, "nodes") and hasattr(nx_g.nodes, "__getitem__"):
                    try:
                        if cp.node_id in nx_g.nodes:
                            nx_g.nodes[cp.node_id]["cpof_severity"] = float(cp.severity)
                    except (TypeError, ValueError, KeyError, OSError, AttributeError) as exc:
                        self._last_error = str(exc)
                had_edge = bool(hasattr(nx_g, "has_edge") and nx_g.has_edge(cp.node_id, node_id))
                if persist_edges and self._commit_typed_causal_edge(cp.node_id, "cpof_bottleneck", node_id, confidence=cp.severity) and not had_edge:
                    added_self_edges += 1
            if added_self_edges:
                self._cpof_self_added_edges += added_self_edges
            if isinstance(nx_g, GraphRevisionSourceProtocol):
                g_rev_post = int(nx_g._graph_revision or 0)
            elif self.graph is not None and isinstance(self.graph, GraphRevisionSourceProtocol):
                g_rev_post = int(self.graph._graph_revision or 0)
            else:
                g_rev_post = 0
            edge_n_post = nx_g.number_of_edges() if hasattr(nx_g, "number_of_edges") else 0
            eff_sig_post = (g_rev_post + edge_n_post) - self._cpof_self_added_edges
            if len(self._cpof_coalesce_window) >= 256:
                oldest_k = min(self._cpof_coalesce_window, key=lambda k: self._cpof_coalesce_window[k][0])
                self._cpof_coalesce_window.pop(oldest_k, None)
            self._cpof_coalesce_window[node_id] = (now_mono, eff_sig_post, list(cpof_nodes))
            if orig_node_id and orig_node_id != node_id:
                self._cpof_coalesce_window[orig_node_id] = (now_mono, eff_sig_post, list(cpof_nodes))
            total_cpof = (
                float(self.graph.count_critical_paths())
                if isinstance(self.graph, CriticalPathCounterProtocol)
                else float(self._last_cpof_count)
            )
            self.last_cpof_pulse_metrics = {
                "cpof_count": float(self._last_cpof_count),
                "cpof_cycle_count": float(self._last_cpof_count),
                "cpof_total_cumulative": total_cpof,
                "cpof_severity": float(self._last_cpof_max_severity),
                "cpof_coalesced_count": float(self._cpof_coalesced_count),
                "cpof_risk_field_nodes": float(len(self._last_cpof_risk_field)),
            }
            self.last_pulse_metrics = dict(self.last_cpof_pulse_metrics)
            return cpof_nodes
    def _fetch_subgraph_from_rustworkx(
        self, rx_g: Any, name2idx: dict[str, int], entity: str, max_depth: int
    ) -> dict[str, Any]:
        start_idx = name2idx.get(entity)
        if start_idx is None and entity and entity != "Root":
            resolved = resolve_graph_entity(name2idx.keys(), entity)
            if resolved:
                entity = resolved
                start_idx = name2idx.get(resolved)
        rel_items: list[tuple] = []
        if start_idx is not None:
            visited_indices = {start_idx}
            frontier = {start_idx}
            safe_depth = max(1, min(8, int(max_depth)))
            for _hop in range(safe_depth):
                nxt: set[int] = set()
                for node_idx in frontier:
                    try:
                        nxt.update(rx_g.successor_indices(node_idx))
                        nxt.update(rx_g.predecessor_indices(node_idx))
                    except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
                        self._last_error = str(exc)
                nxt.difference_update(visited_indices)
                visited_indices.update(nxt)
                frontier = nxt
            for u_idx in visited_indices:
                u_name = rx_g[u_idx]
                for v_idx in rx_g.successor_indices(u_idx):
                    if v_idx in visited_indices:
                        v_name = rx_g[v_idx]
                        for edge_payload in rx_g.get_all_edge_data(u_idx, v_idx):
                            raw_d = edge_payload[3] if isinstance(edge_payload, tuple) and len(edge_payload) >= 4 else edge_payload
                            d: dict[str, Any] = raw_d if hasattr(raw_d, "get") else {}
                            rel_items.append((u_name, str(d.get("predicate", "relates_to")), v_name, float(d.get("confidence", 1.0))))
        else:
            edge_count = 0
            for _e_idx, (u_idx, v_idx, payload) in rx_g.edge_index_map().items():
                raw_d = payload[3] if isinstance(payload, tuple) and len(payload) >= 4 else payload
                d = raw_d if hasattr(raw_d, "get") else {}
                rel_items.append((rx_g[u_idx], str(d.get("predicate", "relates_to")), rx_g[v_idx], float(d.get("confidence", 1.0))))
                edge_count += 1
                if edge_count >= 128:
                    break
        rel_items.sort(key=lambda t: (-(1.0 - t[3]), str(t[0]), str(t[2])))
        rel_items = rel_items[: self.MAX_ANNEAL_EDGES]
        return {
            "relations": [
                {"subject": u, "predicate": p, "object": v, "confidence": c}
                for u, p, v, c in rel_items
            ],
            "active_roots": [entity],
        }
    def _fetch_subgraph_from_nx(self, nx_g: Any, entity: str, max_depth: int) -> dict[str, Any]:
        rel_items: list[tuple] = []
        if entity in nx_g:
            hop_nodes: set[Any] = {entity}
            frontier = {entity}
            safe_depth = max(1, min(8, int(max_depth)))
            for _hop in range(safe_depth):
                nxt: set[Any] = set()
                for node in frontier:
                    try:
                        nxt.update(nx_g.successors(node))
                        nxt.update(nx_g.predecessors(node))
                    except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
                        self._last_error = str(exc)
                hop_nodes.update(nxt - {entity})
                frontier = nxt - {entity}
            sub_g = nx_g.subgraph(hop_nodes)
            edges_iter = sub_g.edges(data=True)
        else:
            edges_iter = nx_g.edges(data=True)
        for item in edges_iter:
            u, v = item[0], item[1]
            d: dict[str, Any] = item[2] if (len(item) >= 3 and hasattr(item[2], "get")) else {}
            rel_items.append((u, str(d.get("predicate", "relates_to")), v, float(d.get("confidence", 1.0))))
        rel_items.sort(key=lambda t: (-(1.0 - t[3]), str(t[0]), str(t[2])))
        rel_items = rel_items[: self.MAX_ANNEAL_EDGES]
        return {
            "relations": [
                {"subject": u, "predicate": p, "object": v, "confidence": c}
                for u, p, v, c in rel_items
            ],
            "active_roots": [entity],
        }
    async def _fetch_subgraph(self, entity: str, max_depth: int = 2) -> dict[str, Any]:
        """Pobiera podgraf z obiektu grafu z natywnym indeksem rustworkx (O5 / F-79)."""
        g = self.graph
        entity = str(entity or "").strip()
        nx_g = getattr(g, "nx_graph", None) or g
        if nx_g is not None and hasattr(nx_g, "_graph") and hasattr(nx_g, "_name2idx"):
            return self._fetch_subgraph_from_rustworkx(nx_g._graph, nx_g._name2idx, entity, max_depth)
        if entity and entity != "Root":
            try:
                _res_nodes = getattr(g, "nodes", None)
                if _res_nodes is None and hasattr(g, "keys"):
                    _res_nodes = list(g.keys())
                if _res_nodes is not None:
                    _resolved = resolve_graph_entity(_res_nodes, entity)
                    if _resolved and _resolved != entity:
                        entity = _resolved
            except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
                self._last_error = str(exc)
        # jawne gałęzie zamiast dynamicznego getattr(g, m, None)
        relations_fn = getattr(g, "get_subgraph_relations", None)  # statyczny getattr — dosłowna nazwa
        entities_fn = getattr(g, "get_subgraph_for_entities", None)
        if inspect.iscoroutinefunction(relations_fn):
            res = await relations_fn([entity], max_depth=max_depth)
            if hasattr(res, "get") and res.get("relations"):
                return res
        if inspect.iscoroutinefunction(entities_fn):
            res = await entities_fn([entity])
            if hasattr(res, "get") and res.get("relations"):
                return res
        if nx_g is not None and hasattr(nx_g, "edges"):
            return self._fetch_subgraph_from_nx(nx_g, entity, max_depth)
        adj = g if hasattr(g, "items") else getattr(g, "adj", {})
        if hasattr(adj, "items"):
            return {
                "relations": [
                    {"subject": u, "predicate": str(nbr.get("predicate", "leads_to") if hasattr(nbr, "get") else "leads_to"), "object": nbr.get("target", nbr) if hasattr(nbr, "get") else str(nbr), "confidence": float(nbr.get("confidence", 1.0) if hasattr(nbr, "get") else 1.0)}
                    for u, nbrs in adj.items() for nbr in (nbrs if isinstance(nbrs, (list, tuple)) else [])
                ],
                "active_roots": [entity],
            }
        return {"relations": []}
    async def recalibrate_graph_with_annealer(
        self,
        energy_module: Any | None = None,
        annealer: Any | None = None,
        target_entity: str | None = None,
        max_depth: int = 2,
        anneal_max_iter: int | None = None,
        write_path: Any | None = None,
        precision_tensor: Any | None = None,
        active_sensing: Any | None = None,
        temp_scale: float = 1.0) -> dict[str, str | int | float | bool]:
        """Autonomiczna rekalibracja wag grafu przyczynowego LadybugDB przez wyżarzanie MALA."""
        if self.graph is None:
            return {"status": "no_graph", "updated_edges": 0}
        eff_wp = write_path or self.write_path
        if eff_wp is None:
            raise TypeError("recalibrate_graph_with_annealer requires an authorized EpistemicWritePath instance.")
        subgraph_data = await self._fetch_subgraph(target_entity or "Root", max_depth=max_depth)
        relations = subgraph_data.get("relations", []) if subgraph_data else []
        if not relations and target_entity and target_entity != "Root":
            relations = (await self._fetch_subgraph("Root", max_depth=max_depth)).get("relations", [])
        edges = [
            CausalEdge(
                source=r["subject"],
                predicate=r["predicate"],
                target=r["object"],
                weight=float(r.get("confidence", 1.0)),
                source_type=str(
                    r.get("source_type")
                    or (r.get("metadata") or {}).get("source_type")
                    or "agent_inference"
                ))
            for r in relations
            if r.get("subject") and r.get("object") and r.get("predicate")
        ]
        if not edges:
            return {"status": "no_relations" if not relations else "empty_edges", "updated_edges": 0}
        # Kontrakt: HybridMemoryEngine inicjalizuje precision_tensor/active_sensing w __init__;
        # engine bywa None (RetroCausalEngine(engine=None) w testach) — jawny test.
        engine_pt = self.engine.precision_tensor if self.engine is not None else None
        engine_as = self.engine.active_sensing if self.engine is not None else None
        eff_pt = precision_tensor or self.precision_tensor or engine_pt
        eff_as = active_sensing or self.active_sensing or engine_as or get_active_sensing_engine()
        if energy_module is None:
            energy_module = EnergyModule(active_sensing=eff_as, graph_client=self.graph)
        if annealer is None:
            annealer = CausalAnnealer(energy_module=energy_module)
        eff_max_iter = max(10, int(anneal_max_iter)) if anneal_max_iter is not None else 100
        eff_temp_scale = max(1.0, float(temp_scale or 1.0))
        eff_t_init = (0.15 * eff_temp_scale) if eff_temp_scale > 1.0 else None
        anneal_res = await annealer.run(
            edges,
            T_init=eff_t_init,
            max_iter=eff_max_iter,
            entity=target_entity,
            active_sensing=eff_as,
            precision_tensor=eff_pt,
            min_iter=self.ANNEAL_MIN_ITER)
        orig_conf_map = {(r["subject"], r["predicate"], r["object"]): float(r.get("confidence", 1.0)) for r in relations}
        updated_count = 0
        skipped_non_entities = 0
        significant = sorted(
            [
                (abs(float(e.weight) - orig_conf_map.get((e.source, e.predicate, e.target), 1.0)), e)
                for e in anneal_res.final_edges
                if abs(float(e.weight) - orig_conf_map.get((e.source, e.predicate, e.target), 1.0)) >= 0.05
            ],
            key=lambda x: x[0],
            reverse=True)
        # V215 (W3): zapis zmienionych wag JEDNYM WSADEM przez autoryzowany batch path
        # (EpistemicWritePath.commit_relations_batch) — zamiast sekwencji osobnych
        # transakcji per krawędź (usunięty per-edge FAIL_THRESHOLD).
        if significant:
            batch = [
                CausalEdge(source=e.source, predicate=e.predicate, target=e.target, weight=max(0.0, min(1.0, float(e.weight))))
                for _delta, e in significant[:20]
            ]
            try:
                committed = eff_wp.commit_relations_batch(batch)
            except (OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                raise RuntimeError("[ANNEAL:WRITE_FAIL] batch commit_relations_batch failed during anneal.") from exc
            updated_count = len(committed or [])
            skipped_non_entities = max(0, len(batch) - updated_count)
        self.last_anneal_pulse_metrics = {
            "target": str(target_entity or "Root"),
            "iterations": int(anneal_res.iterations),
            "updated_edges": int(updated_count),
            "converged": bool(anneal_res.converged),
            "duration_ms": float(anneal_res.duration_ms),
            "mala_acceptance_rate": float(anneal_res.mala_acceptance_rate),
            "mala_step_size": float(anneal_res.mala_step_size),
            "mala_energy_delta": float(anneal_res.mala_energy_delta),
            "anneal_iterations": float(anneal_res.iterations),
        }
        self.last_pulse_metrics = {
            "mala_acceptance_rate": float(anneal_res.mala_acceptance_rate),
            "mala_step_size": float(anneal_res.mala_step_size),
            "mala_energy_delta": float(anneal_res.mala_energy_delta),
            "anneal_iterations": float(anneal_res.iterations),
        }
        return {
            "status": "ok" if (updated_count > 0 or anneal_res.converged) else "no_updates",
            "iterations": anneal_res.iterations, "converged": anneal_res.converged,
            "duration_ms": anneal_res.duration_ms, "updated_edges": updated_count,
            "skipped_non_entities": skipped_non_entities,
            "mala_acceptance_rate": float(anneal_res.mala_acceptance_rate),
            "mala_step_size": float(anneal_res.mala_step_size),
            "mala_energy_delta": float(anneal_res.mala_energy_delta),
        }

def compute_causal_truth_cascade(
    nx_graph: Any,
    source_key: str,
    old_confidence: float,
    new_confidence: float,
    *,
    node_confidences: dict[str, float] | None = None,
    delta_threshold: float = 0.20,
    max_depth: int = 4,
    is_falsified: bool = False,
) -> CausalRevisionResult:
    """Propagates causal falsification / confidence drops over dependent graph descendants."""
    src = str(source_key or "").strip()
    if nx_graph is None or not src or src not in nx_graph:
        return CausalRevisionResult(source_key=src, affected_keys=(), immune_keys=(), reverification_keys=(), confidence_deltas={})

    drop = max(0.0, float(old_confidence) - float(new_confidence))
    if is_falsified:
        drop = max(drop, float(old_confidence))
    if drop < float(delta_threshold):
        return CausalRevisionResult(source_key=src, affected_keys=(), immune_keys=(), reverification_keys=(), confidence_deltas={})

    drop_norm = max(CANONICAL_CONSTANTS.epistemic_gain_trigger, min(1.0, drop))
    compromised: set[str] = {src}
    affected: list[str] = []
    immune: list[str] = []
    reverify: list[str] = []
    deltas: dict[str, tuple[float, float]] = {}
    queue: deque[tuple[str, float, int]] = deque([(src, drop_norm, 0)])
    visited_edges: set[tuple[str, str]] = set()
    skip_preds = frozenset({"SUPERSEDED_BY", "SYNONYM", "COUNTERFACTUAL_AVOID"})

    def _edge_weight_and_pred(edata: Any) -> tuple[float, str]:
        if hasattr(edata, "get"):
            return resolve_score(first_non_none(edata.get("confidence"), edata.get("weight")), default=0.85), str(edata.get("predicate", ""))
        return 0.85, ""

    while queue:
        u, u_drop, depth = queue.popleft()
        if depth >= max_depth:
            continue
        out_iter = (
            nx_graph.out_edges(u, data=True)
            if hasattr(nx_graph, "out_edges")
            else []
        )
        for _u, v, edata in out_iter:
            v_str = str(v)
            if v_str == src or v_str in compromised or (u, v_str) in visited_edges:
                continue
            visited_edges.add((u, v_str))
            ew, pred = _edge_weight_and_pred(edata)
            if pred in skip_preds:
                continue

            # Check for independent valid incoming justifications not in compromised set.
            has_independent_support = False
            if hasattr(nx_graph, "in_edges"):
                for parent, _v, in_data in nx_graph.in_edges(v_str, data=True):
                    p_str = str(parent)
                    if p_str in compromised or p_str == v_str:
                        continue
                    in_w, in_pred = _edge_weight_and_pred(in_data)
                    if in_pred in skip_preds:
                        continue
                    p_conf = float((node_confidences or {}).get(p_str, 0.85))
                    if in_w >= 0.55 and p_conf >= 0.65:
                        has_independent_support = True
                        break

            if has_independent_support:
                if v_str not in immune:
                    immune.append(v_str)
                continue

            prev_c = float((node_confidences or {}).get(v_str, 0.90))
            attenuation = max(0.30, 1.0 - 0.72 * min(1.0, ew) * u_drop)
            scaled_c = round(prev_c * attenuation, 4)
            if is_falsified:
                new_c = max(0.05, min(prev_c - CANONICAL_CONSTANTS.quarter_weight, scaled_c))
            else:
                new_c = max(0.05, min(prev_c, scaled_c))
            compromised.add(v_str)
            affected.append(v_str)
            reverify.append(v_str)
            deltas[v_str] = (prev_c, new_c)
            queue.append((v_str, u_drop * 0.90, depth + 1))

    return CausalRevisionResult(
        source_key=src,
        affected_keys=tuple(affected),
        immune_keys=tuple(immune),
        reverification_keys=tuple(reverify),
        confidence_deltas=deltas,
    )


CausalWhatIfEngine = RetroCausalEngine

__all__ = [
    "ActionRiskAssessment",
    "AnnealingResult",
    "CausalAnnealer",
    "CausalWhatIfEngine",
    "EnergyModule",
    "RetroCausalEngine",
    "SemanticNodeAnchor",
    "SemanticRiskAssessor",
    "WhatIfPathList",
    "causal_predicate_polarity",
    "classify_action_risk",
    "compute_causal_truth_cascade",
    "compute_cpof_diffusion_field",
    "normalize_entity_key",
    "resolve_graph_entity",
]
