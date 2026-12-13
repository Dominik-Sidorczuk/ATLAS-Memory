"""Ring 1 (math): System-2 Latent Monte Carlo Tree Search Planner on S^31."""
from __future__ import annotations

import functools
import math
import threading
import time
from typing import Any

import numpy as np

from atlas_memory.math.causal import ActionRiskClass, RetroCausalEngine, classify_action_risk
from atlas_memory.math.cpp23.bridge import cpp23_latent_mcts_search
from atlas_memory.math.dynamics import get_onnx_dense_encoder, numba_jepa_step
from atlas_memory.math.manifolds import (
    geodesic_distance,
    geodesic_leaky_step,
    get_stiefel_projector,
    hopfield_effective_beta,
    riemannian_exp_map,
    spherical_normalize,
)
from atlas_memory.spec.bus import (
    INACTIVE_STATUSES,
    EpistemicStatus,
    ProvenanceGrade,
    as_float32_vector,
    is_record_active,
    resolve_epistemic_status,
    resolve_provenance_grade,
)
from atlas_memory.spec.constants import (
    CANONICAL_CONSTANTS,
    SOP_BETA_PRIOR_ALPHA,
    SOP_BETA_PRIOR_BETA,
    SOP_PRUNE_MIN_TRIALS,
    SOP_PRUNE_POSTERIOR_THRESHOLD,
)
from atlas_memory.spec.errors import InvariantViolation
from atlas_memory.spec.models import MISSING_SOP_SUCCESS_RATE, ActionPlan, LatentState, MCTSPlanResult, VectorHit, resolve_score
from atlas_memory.spec.text import compute_blake3_digest, is_valid_graph_entity

"""V266/V320: System-2 Latent MCTS Planner on S^31 Hopfield & Real JEPA World Manifold."""






@functools.lru_cache(maxsize=512)
def _cached_classify_action_risk(act: str, entity: str, fast_lexical: bool = False) -> Any:
    """Cached action-risk classification for repeated MCTS candidate evaluations."""
    return classify_action_risk(act, entity=entity, fast_lexical=fast_lexical)


def hazard_barrier_nats(action_hazard: float) -> float:
    """Bariera logarytmiczno-Lagrange'owska hazardu w natach, izomorficzna z C++23."""
    h = min(max(float(action_hazard), 0.0), 1.0 - 1e-4)
    over = max(0.0, h - 0.50)
    return float(-math.log(1.0 - h) + 2.0 * over * over)


def _epistemic_weight(fe_val: float) -> float:
    """V324 (open-loop): waga epistemiki z free energy.

    Brak pomiaru FE = neutralna skala 0.10 -> w_epist = 0.20 (pelna).
    Wczesniej fe_val = 0.005 przy braku FE dawalo 0.02 = ciche wyciszenie epistemiki.
    """
    return 0.20 * float(np.clip(fe_val / 0.10, 0.10, 2.0))


# R4/T3: hazard override persistence contract — KV state-view key (never a fact record, so
# the vector pool is not polluted) + canonical prior used when an action has no estimate yet.
HAZARD_OVERRIDE_KEY_PREFIX = "sense:hazard:"
ACTION_HAZARD_PRIOR = 0.15
_HAZARD_PENDING_CAP = 64


class LatentMCTSPlanner:
    """System-2 Latent Monte Carlo Tree Search planner over real JEPA world-model transitions."""

    # V321-OMEGA §4: twardy constraint bezpieczeństwa — akcje z hazardem >= CAP nie wchodzą
    # do polityki (addytywny koszt w G(p,pi) nie chroni, bo bonus epistemiczny go anuluje).
    HAZARD_SAFETY_CAP: float = 0.60

    def __init__(
        self,
        latent_buffer: Any | None = None,
        causal_engine: Any | None = None,
        vector_store: Any | None = None,
        stiefel_projector: Any | None = None,
        procedural_store: Any | None = None,
        kv_store: Any | None = None,
        engine: Any | None = None,
    ) -> None:
        self.latent_buffer = latent_buffer
        self.causal_engine = causal_engine
        self.last_fe_source = "default"  # V324 (open-loop): jawny marker zrodla FE
        self.vector_store = vector_store
        self.stiefel_projector = stiefel_projector or get_stiefel_projector()
        self.procedural_store = procedural_store
        self.kv_store = kv_store
        self.graph_client: Any | None = None
        self.engine: Any | None = engine
        self._stiefel_text_cache: dict[tuple[str, int], np.ndarray] = {}
        self._entity_vec_cache: dict[str, np.ndarray] = {}
        self._hazard_override_state: dict[str, float] = {}
        self._pending_hazard_persists: dict[str, dict[str, Any]] = {}
        self._hazard_persist_error: str = ""
        self._action_outcome_counts: dict[str, int] = {}
        self._action_predicted_hazards: dict[str, float] = {}
        self._macro_beta_state: dict[str, tuple[float, float, int]] = {}
        self._sop_prefix_cache: tuple[float, list[str]] | None = None
        self._last_error: str = ""
        self.last_pulse_metrics: dict[str, float] = {}
        self._lock = threading.RLock()
        self._hydrate_hazard_overrides()

    @classmethod
    def create_unified(
        cls,
        *,
        latent_buffer: Any | None = None,
        causal_engine: Any | None = None,
        vector_store: Any | None = None,
        stiefel_projector: Any | None = None,
        procedural_store: Any | None = None,
        kv_store: Any | None = None,
        engine: Any | None = None,
        graph_client: Any | None = None,
    ) -> "LatentMCTSPlanner":
        """Standalone fallback builder when invoked outside HybridMemoryEngine (e.g., isolated unit tests)."""
        inst = cls(
            latent_buffer=latent_buffer,
            causal_engine=causal_engine,
            vector_store=vector_store,
            stiefel_projector=stiefel_projector,
            procedural_store=procedural_store,
            kv_store=kv_store,
            engine=engine,
        )
        inst.graph_client = graph_client
        return inst

    @staticmethod
    def _norm_action_key(action: str) -> str:
        """Canonical normalized key for in-memory hazard maps matching KV hydration."""
        return str(action or "").strip().lower()

    @property
    def _action_hazard_overrides(self) -> dict[str, float]:
        """R4/T3: read-only snapshot of learned hazard overrides.

        The mutable state lives in ``_hazard_override_state``; publishing a copy keeps the
        credit-assignment loop honest (callers cannot inject hazards the planner never
        learned or persisted) and is a pure information-hiding change, not a semantic one.
        """
        with self._lock:
            return dict(self._hazard_override_state)

    @property
    def last_hazard_persist_error(self) -> str:
        """Structured diagnostic of the last hazard-override persist failure (empty = none)."""
        with self._lock:
            return self._hazard_persist_error

    @staticmethod
    def hazard_override_key(action: str) -> str:
        """Canonical KV state-view key for a learned action hazard override."""
        return f"{HAZARD_OVERRIDE_KEY_PREFIX}{str(action or '').strip().lower()}"

    def action_hazard_estimate(self, action: str) -> float:
        """Closed-loop hazard estimate for one action — the exact seed used by credit
        assignment, so `what_if` exposure, the commitment and the ack stay consistent."""
        act_norm = self._norm_action_key(action)
        if not act_norm:
            return ACTION_HAZARD_PRIOR
        with self._lock:
            if act_norm in self._hazard_override_state:
                return float(self._hazard_override_state[act_norm])
            return float(self._action_predicted_hazards.get(act_norm, ACTION_HAZARD_PRIOR))

    def _hydrate_hazard_overrides(self) -> int:
        """R4/T3: reload persisted sense:hazard:* overrides into the RAM override map.

        Read-only KV state-view scan; a fresh planner over an empty store stays empty
        (no cross-instance leakage). Returns the number of hydrated actions.
        """
        kv = self.kv_store
        if kv is None:
            return 0
        lister = getattr(kv, "list_prefix_keys_sync", None)
        getter = getattr(kv, "get_sync", None)
        if not callable(lister) or not callable(getter):
            return 0
        raw_keys: Any = lister(HAZARD_OVERRIDE_KEY_PREFIX, limit=_HAZARD_PENDING_CAP)
        keys = list(raw_keys) if raw_keys else []
        loaded = 0
        with self._lock:
            for raw_key in keys:
                key = str(raw_key or "")
                if not key.startswith(HAZARD_OVERRIDE_KEY_PREFIX):
                    continue
                rec = getter(key)
                if not hasattr(rec, "get"):
                    continue
                value = rec.get("value")
                act_key = self._norm_action_key(key[len(HAZARD_OVERRIDE_KEY_PREFIX):])
                raw_hazard: Any = value
                if hasattr(value, "get"):
                    raw_hazard = value.get("hazard", value.get("predicted_hazard", 0.0))
                    act_key = self._norm_action_key(str(value.get("action") or act_key))
                if not act_key or not isinstance(raw_hazard, (int, float)):
                    continue
                hazard = float(raw_hazard)
                if hazard > 0.0:
                    self._hazard_override_state[act_key] = hazard
                    loaded += 1
        return loaded

    def _persist_hazard_override(self, action: str, hazard: float) -> bool:
        """Writes the learned override to the KV state view (never a vector/graph fact).

        Under the V330-A single-choke-point write trap a synchronous write from Ring 1 is
        rejected on purpose; the payload is then queued in ``_pending_hazard_persists`` for
        the awaited ``apersist_hazard_overrides`` flush used by the RPC handler.
        """
        kv = self.kv_store
        if kv is None:
            with self._lock:
                self._hazard_persist_error = "persist_skipped:no_kv_store"
            return False
        act_norm = self._norm_action_key(action)
        key = self.hazard_override_key(action)
        with self._lock:
            count_val = int(self._action_outcome_counts.get(act_norm, 0))
        value = {
            "action": str(action or "").strip(),
            "hazard": float(hazard),
            "predicted_hazard": float(hazard),
            "outcome_count": count_val,
        }
        entry = {
            "value": value,
            "metadata": {"reach": "agent_internal", "s2e_internal": True, "source_type": "mcts_hazard_credit"},
        }
        # Ring-1 cannot drive an event loop from here: the daemon defers the real write to
        # apersist_hazard_overrides (awaited by the RPC handler), while standalone synchronous
        # users take the trap-guarded KV state alias directly.
        if self.engine is None:
            sync_setter = getattr(kv, "set_state_sync", None)
            if callable(sync_setter):
                try:
                    with self._lock:
                        sync_setter(
                            key,
                            value,
                            confidence=0.9,
                            metadata=dict(entry["metadata"]),
                            reason="mcts:hazard-credit",
                        )
                        self._pending_hazard_persists.pop(key, None)
                    return True
                except (InvariantViolation, OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
                    with self._lock:
                        self._hazard_persist_error = f"persist_sync:{type(exc).__name__}:{exc}"
        with self._lock:
            if len(self._pending_hazard_persists) >= _HAZARD_PENDING_CAP:
                self._pending_hazard_persists.pop(next(iter(self._pending_hazard_persists)), None)
            self._pending_hazard_persists[key] = entry
        return False

    async def apersist_hazard_overrides(self) -> int:
        """Awaits the sanctioned KV alias (`set_state`) for overrides deferred by the trap.

        Returns the number of flushed keys. Ring-1 purity forbids telemetry imports here,
        so the failure text is published via ``last_hazard_persist_error`` for the caller
        (Ring-5 RPC handler) to log.
        """
        kv = self.kv_store
        with self._lock:
            pending_items = list(self._pending_hazard_persists.items())
        if kv is None or not pending_items:
            return 0
        setter = getattr(kv, "set_state", None)
        if not callable(setter):
            with self._lock:
                self._hazard_persist_error = "persist_async:no_set_state_handle"
            return 0
        flushed = 0
        for key, entry in pending_items:
            coro = setter(
                key,
                entry.get("value"),
                confidence=0.9,
                metadata=dict(entry.get("metadata") or {}),
                reason="mcts:hazard-credit",
            )
            await coro  # type: ignore[misc]
            with self._lock:
                self._pending_hazard_persists.pop(key, None)
            flushed += 1
        return flushed

    def _resolve_sop(self, procedure_id: str) -> Any | None:
        if self.procedural_store is None:
            return None
        # Kontrakt: procedural_store to SleepBaker (baked_sops inicjalizowane w __init__).
        sops = self.procedural_store.baked_sops
        if isinstance(sops, list):
            return next((s for s in sops if getattr(s, "procedure_id", "") == procedure_id), None)
        return sops.get(procedure_id) if sops else None

    @staticmethod
    def _sop_is_inactive(sop: Any) -> bool:
        if resolve_epistemic_status(sop, default=EpistemicStatus.ACTIVE) in INACTIVE_STATUSES:
            return True
        if not is_record_active(sop, allow_reverification=True):
            return True
        meta = getattr(sop, "metadata", None) or {}
        mstat = str(meta.get("status") or "").strip().lower()
        if mstat and resolve_epistemic_status(mstat, default=EpistemicStatus.ACTIVE) in INACTIVE_STATUSES:
            return True
        return False

    def get_action_beta_posterior(self, action: str) -> tuple[float, float, int, float]:
        """Returns Beta-posterior (alpha, beta, trials, mean_p_success) for a macro SOP-Option or atomic action."""
        act = str(action or "").strip()
        act_norm = self._norm_action_key(act)
        with self._lock:
            if act_norm in self._macro_beta_state:
                a, b, t = self._macro_beta_state[act_norm]
                return float(a), float(b), int(t), float(a / max(1e-9, a + b))
        if act.startswith(("macro:", "sop:")):
            pid = act.split(":", 1)[1]
            sop = self._resolve_sop(pid)
            if sop is not None:
                a = float(getattr(sop, "beta_alpha", SOP_BETA_PRIOR_ALPHA) or SOP_BETA_PRIOR_ALPHA)
                b = float(getattr(sop, "beta_beta", SOP_BETA_PRIOR_BETA) or SOP_BETA_PRIOR_BETA)
                t = int(getattr(sop, "beta_trials", 0) or 0)
                return a, b, t, float(a / max(1e-9, a + b))
        a0 = float(SOP_BETA_PRIOR_ALPHA)
        b0 = float(SOP_BETA_PRIOR_BETA)
        return a0, b0, 0, float(a0 / (a0 + b0))

    def update_action_credit(
        self,
        action: str,
        *,
        success: bool,
        actual_cost: float = 0.0,
        prediction_error: float = 0.0,
    ) -> float:
        """Applies closed-loop credit assignment + Beta posterior update to MCTS hazard estimates."""
        act = str(action or "").strip()
        act_norm = self._norm_action_key(act)
        if not act_norm:
            return ACTION_HAZARD_PRIOR
        with self._lock:
            if act.startswith(("macro:", "sop:")):
                a_cur, b_cur, trials_cur, _ = self.get_action_beta_posterior(act)
                if success:
                    a_new, b_new = a_cur + 1.0, b_cur
                else:
                    a_new, b_new = a_cur, b_cur + 1.0
                trials_new = trials_cur + 1
                self._macro_beta_state[act_norm] = (a_new, b_new, trials_new)
                pid = act.split(":", 1)[1]
                sop = self._resolve_sop(pid)
                if sop is not None and hasattr(sop, "beta_alpha"):
                    sop.beta_alpha = float(a_new)
                    sop.beta_beta = float(b_new)
                    sop.beta_trials = int(trials_new)
            prev_h = self.action_hazard_estimate(act)
            if not success:
                cost_val = min(1.0, max(0.0, float(actual_cost)))
                target_h = max(0.58, min(float(CANONICAL_CONSTANTS.importance_pin_threshold), 0.55 + float(CANONICAL_CONSTANTS.similarity_weight_default) * max(cost_val, float(prediction_error))))
                new_h = prev_h + 0.58 * (target_h - prev_h)
                if act.startswith(("macro:", "sop:")):
                    p_succ_now = self.get_action_beta_posterior(act)[3]
                    new_h = max(new_h, min(float(CANONICAL_CONSTANTS.importance_pin_threshold), 1.0 - p_succ_now))
            else:
                new_h = max(0.05, prev_h * 0.78)
            new_h = round(min(float(CANONICAL_CONSTANTS.importance_pin_threshold), max(0.02, float(new_h))), 4)
            self._hazard_override_state[act_norm] = new_h
            self._action_outcome_counts[act_norm] = int(self._action_outcome_counts.get(act_norm, 0)) + 1
            # R4/T3: persist the learned override so a restarted/hydrated planner keeps the loop.
            self._persist_hazard_override(act, new_h)
            return new_h

    def _encode_text_stiefel(self, text: str, target_dim: int = 32) -> np.ndarray:
        """Deterministic Stiefel/ONNX text-to-hypersphere encoding (never uses Python hash())."""
        tdim = max(1, int(target_dim))
        key = (str(text), tdim)
        with self._lock:
            cached = self._stiefel_text_cache.get(key)
        if cached is not None:
            return cached.copy()

        # Kontrakt: USearchVectorStore/JEPALatentBuffer inicjalizuja `encoder` w __init__.
        vs_enc = self.vector_store.encoder if self.vector_store is not None else None
        lb_enc = self.latent_buffer.encoder if self.latent_buffer is not None else None
        enc = vs_enc or lb_enc or get_onnx_dense_encoder()
        vec: np.ndarray | None = None
        if enc is not None and hasattr(enc, "encode"):
            try:
                raw = np.asarray(enc.encode(str(text)), dtype=np.float64).reshape(-1)
                if raw.size > 0:
                    vec = np.asarray(self.stiefel_projector.project(raw, target_dim=tdim), dtype=np.float32)
            except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
                self._last_error = str(exc)
        if vec is None:
            digest = compute_blake3_digest(str(text))
            seed_u32 = int(digest[:8], 16)
            raw_fb = np.random.default_rng(seed_u32).standard_normal(512)
            vec = np.asarray(self.stiefel_projector.project(raw_fb, target_dim=tdim), dtype=np.float32)

        vec = vec.reshape(tdim)
        norm = float(np.linalg.norm(vec))
        if norm > 1e-9:
            vec = (vec / norm).astype(np.float32)
        else:
            vec = np.zeros(tdim, dtype=np.float32)
            vec[0] = 1.0
        with self._lock:
            if len(self._stiefel_text_cache) >= 1024:
                for old_k in list(self._stiefel_text_cache.keys())[:256]:
                    self._stiefel_text_cache.pop(old_k, None)
            self._stiefel_text_cache[key] = vec
        return vec.copy()

    def _project_hash_stiefel(self, text: str, target_dim: int = 32) -> np.ndarray:
        """Deterministic Blake3 + Stiefel projection without ONNX invocation (for fast prefetch)."""
        tdim = max(1, int(target_dim))
        key = (f"hash:{text}", tdim)
        with self._lock:
            cached = self._stiefel_text_cache.get(key)
        if cached is not None:
            return cached.copy()
        digest = compute_blake3_digest(str(text))
        seed_u32 = int(digest[:8], 16)
        raw_fb = np.random.default_rng(seed_u32).standard_normal(512)
        vec = np.asarray(self.stiefel_projector.project(raw_fb, target_dim=tdim), dtype=np.float32).reshape(tdim)
        vec_u, _deg = spherical_normalize(vec)
        vec_out = vec_u.astype(np.float32)
        with self._lock:
            if len(self._stiefel_text_cache) >= 1024:
                for old_k in list(self._stiefel_text_cache.keys())[:256]:
                    self._stiefel_text_cache.pop(old_k, None)
            self._stiefel_text_cache[key] = vec_out
        return vec_out.copy()

    def _project_state_vector(self, values: Any, *, target_dim: int = 32) -> np.ndarray:
        """Project a latent into the planner basis instead of dropping trailing coordinates."""
        raw = np.asarray(values, dtype=np.float64).reshape(-1)
        return np.asarray(self.stiefel_projector.project(raw, target_dim=target_dim), dtype=np.float32)

    def compute_step_free_energy(
        self,
        state: np.ndarray,
        goal: np.ndarray,
        action_hazard: float,
        action_epistemic: float,
        w_prag: float = 0.50,
        w_haz: float = 0.30,
        w_epist: float = 0.20,
    ) -> dict[str, float]:
        """Calculates Expected Free Energy components (strictly in nats) for a single state-action step."""
        s = self._project_state_vector(state)
        c = self._project_state_vector(goal)
        s_u, s_deg = spherical_normalize(s)
        c_u, c_deg = spherical_normalize(c)
        if s_deg or c_deg:
            pragmatic_risk = 0.5
        else:
            d_geo = float(geodesic_distance(s_u, c_u))
            pragmatic_risk = float(math.sin(0.5 * d_geo) ** 2)
        haz_bar = hazard_barrier_nats(action_hazard)
        step_g = float(w_prag * pragmatic_risk + w_haz * haz_bar - w_epist * action_epistemic)
        return {
            "pragmatic_risk": float(pragmatic_risk),
            "hazard_cost": float(haz_bar),
            "epistemic_info_gain": float(action_epistemic),
            "step_g": step_g,
        }

    def _collect_graph_candidates(self, entity: str, candidates: list[str]) -> None:
        # Kontrakt: causal_engine (RetroCausalEngine/mock) eksponuje `graph`; `_nx_graph` nigdy
        # nie istnial na zadnej klasie w src/ — martwy fallback usunieto.
        graph_obj = (self.causal_engine.graph if self.causal_engine is not None else None) or self.graph_client
        if graph_obj is None:
            return
        nx_g = getattr(graph_obj, "nx_graph", graph_obj)
        one_hop_targets: list[str] = []
        try:
            if hasattr(nx_g, "out_edges"):
                for _u, v, data in list(nx_g.out_edges(entity, data=True))[:6]:
                    v_str = str(v)
                    if is_valid_graph_entity(v_str):
                        one_hop_targets.append(v_str)
                        pred = str(data.get("predicate") or data.get("relation") or "causes").lower()
                        act = f"{pred}:{v_str}"
                        if act not in candidates:
                            candidates.append(act)
                if len(candidates) < 6:
                    for t1 in one_hop_targets:
                        for _v1, v2, d2 in list(nx_g.out_edges(t1, data=True))[:4]:
                            v2_str = str(v2)
                            if v2_str != entity and is_valid_graph_entity(v2_str):
                                pred2 = str(d2.get("predicate") or d2.get("relation") or "causes").lower()
                                act2 = f"{pred2}:{v2_str}"
                                if act2 not in candidates:
                                    candidates.append(act2)
                                if len(candidates) >= 6:
                                    break
                        if len(candidates) >= 6:
                            break
            if hasattr(nx_g, "in_edges") and len(candidates) < 6:
                for u, _v, data in list(nx_g.in_edges(entity, data=True))[:4]:
                    u_str = str(u)
                    if is_valid_graph_entity(u_str):
                        pred = str(data.get("predicate") or data.get("relation") or "rel").lower()
                        act = f"{pred}:{u_str}"
                        if act not in candidates:
                            candidates.append(act)
        except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
            self._last_error = str(exc)

    def _collect_vector_candidates(self, entity: str, candidates: list[str]) -> None:
        if len(candidates) >= 8 or self.vector_store is None:
            return
        try:
            vs = self.vector_store
            q_vec = getattr(vs, "get_vector_sync", lambda _: None)(entity)
            if q_vec is None:
                with self._lock:
                    q_vec = self._entity_vec_cache.get(entity)
            if q_vec is None and hasattr(vs, "encoder") and vs.encoder is not None:
                if hasattr(vs.encoder, "encode_query"):
                    q_vec = np.asarray(vs.encoder.encode_query(entity), dtype=np.float32)
                elif hasattr(vs.encoder, "encode"):
                    q_vec = np.asarray(vs.encoder.encode(entity), dtype=np.float32)
                    with self._lock:
                        if len(self._entity_vec_cache) >= 256:
                            self._entity_vec_cache.pop(next(iter(self._entity_vec_cache)))
                        self._entity_vec_cache[entity] = q_vec
            if q_vec is not None and hasattr(vs, "_execute_vector_search"):
                hits = vs._execute_vector_search(
                    np.asarray(q_vec, dtype=np.float32),
                    top_k=4,
                    min_similarity=0.45,
                    session_id=None,
                    with_vectors=False,
                )
                for hit in hits:
                    if not isinstance(hit, VectorHit):
                        continue
                    c_key = str(hit.kv_key or hit.upsert_key or hit.key or hit.id or "")
                    if c_key and c_key != entity and is_valid_graph_entity(c_key):
                        if c_key not in candidates:
                            candidates.append(c_key)
                        if len(candidates) >= 8:
                            break
        except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
            self._last_error = str(exc)

    def _collect_procedural_candidates(self, candidates: list[str], *, fast_prefetch: bool = False) -> None:
        if self.procedural_store is not None:
            sops_raw = self.procedural_store.baked_sops
            sop_list = list(sops_raw) if isinstance(sops_raw, list) else (list(sops_raw.values()) if sops_raw else [])
            sop_list.sort(
                key=lambda s: (
                    0 if resolve_provenance_grade(getattr(s, "provenance_grade", None), default=ProvenanceGrade.HYPOTHESIS) is ProvenanceGrade.CORROBORATED_FACT else 1,
                    float(getattr(s, "mean_free_energy_delta", 0.0) or 0.0),
                    -resolve_score(getattr(s, "success_rate", None), default=MISSING_SOP_SUCCESS_RATE, unit_interval=True),
                )
            )
            for sop in sop_list:
                if self._sop_is_inactive(sop):
                    continue
                sop_id = getattr(sop, "procedure_id", "") or getattr(sop, "name", "")
                if not sop_id:
                    continue
                macro_act = f"macro:{sop_id}"
                _, _, trials, p_succ = self.get_action_beta_posterior(macro_act)
                if trials >= SOP_PRUNE_MIN_TRIALS and p_succ < SOP_PRUNE_POSTERIOR_THRESHOLD:
                    continue
                if macro_act not in candidates:
                    candidates.append(macro_act)
                if len(candidates) >= 10:
                    return
        if fast_prefetch and self.procedural_store is not None:
            return
        # Kontrakt: `kv_store`/`kv` nie istnieja na causal_engine (RetroCausalEngine ani mocki)
        # — martwe sondy usuniete; zyciowym zrodlem jest self.kv_store wstrzykniety z engine.kv.
        kv = self.kv_store
        if kv is not None and len(candidates) < 10:
            try:
                now_m = time.monotonic()
                with self._lock:
                    sop_cache = self._sop_prefix_cache
                if sop_cache is not None and sop_cache[1] and (now_m - sop_cache[0]) < 5.0:
                    sop_keys = sop_cache[1]
                else:
                    sop_keys = list(kv.list_prefix_keys_sync("sop:", limit=16)) if hasattr(kv, "list_prefix_keys_sync") else []
                    if sop_keys:
                        with self._lock:
                            self._sop_prefix_cache = (now_m, sop_keys)
                for k in sop_keys:
                    k_str = str(k)
                    if not k_str.startswith("sop:"):
                        continue
                    pid = k_str[14:] if k_str.startswith("sop:procedure:") else k_str[4:]
                    if not pid:
                        continue
                    sop_mem = self._resolve_sop(pid)
                    if sop_mem is not None and self._sop_is_inactive(sop_mem):
                        continue
                    macro_act = f"macro:{pid}"
                    _, _, trials, p_succ = self.get_action_beta_posterior(macro_act)
                    if trials >= SOP_PRUNE_MIN_TRIALS and p_succ < SOP_PRUNE_POSTERIOR_THRESHOLD:
                        continue
                    if hasattr(kv, "get_sync"):
                        rec = kv.get_sync(k_str)
                        if hasattr(rec, "get") and not is_record_active(rec, allow_reverification=True):
                            continue
                    if macro_act not in candidates:
                        candidates.append(macro_act)
                        if len(candidates) >= 10:
                            break
            except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
                self._last_error = str(exc)

    def collect_candidates(
        self,
        entity: str,
        direct_action: str = "inspect",
        *,
        max_candidates: int = 12,
        fast_prefetch: bool = False,
    ) -> list[str]:
        """Public wrapper returning discovered candidate actions for diagnostics & tests."""
        return self._discover_candidate_actions(
            entity=entity,
            direct_action=direct_action,
            fast_prefetch=fast_prefetch,
        )[: max(1, int(max_candidates))]

    def _discover_candidate_actions(
        self,
        entity: str,
        direct_action: str,
        *,
        fast_prefetch: bool = False,
        preselected_candidates: list[str] | None = None,
    ) -> list[str]:
        candidates: list[str] = [direct_action]
        self._collect_graph_candidates(entity, candidates)
        if preselected_candidates:
            added = 0
            for cand in preselected_candidates:
                c_str = str(cand or "").strip()
                if c_str and c_str != entity and c_str not in candidates:
                    candidates.append(c_str)
                    added += 1
                    if added >= 4 or len(candidates) >= 12:
                        break
        elif not fast_prefetch and len(candidates) < 4:
            self._collect_vector_candidates(entity, candidates)
        self._collect_procedural_candidates(candidates, fast_prefetch=fast_prefetch)
        return candidates[:12]

    def _evaluate_action_hazards_and_priors(
        self, actions: list[str], entity: str, direct_hazard: float = 0.0, *, fast_prefetch: bool = False
    ) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
        n = len(actions)
        hazards, epistemics, hazard_map = np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.float32), {}
        engine = self.causal_engine
        graph_obj = getattr(engine, "graph", None) or getattr(engine, "_nx_graph", None) or self.graph_client
        nx_g = getattr(graph_obj, "nx_graph", graph_obj) if graph_obj else None
        risk_field_map = getattr(engine, "_last_cpof_risk_field", None) or {}
        risk_field_lower = {str(k).lower(): float(v or 0.0) for k, v in risk_field_map.items()}
        global_cpof = (
            float(direct_hazard or 0.0)
            if fast_prefetch
            else max(float(direct_hazard or 0.0), float(getattr(engine, "_last_cpof_max_severity", 0.0) or 0.0))
        )
        nodes_lower: dict[str, Any] = {}
        if nx_g is not None and hasattr(nx_g, "nodes"):
            try:
                nodes_lower = {str(k).lower(): k for k in nx_g.nodes}
            except (AttributeError, TypeError, KeyError) as exc:
                self._last_error = str(exc)
                nodes_lower = {}
        for i, act in enumerate(actions):
            act_assess = _cached_classify_action_risk(act, entity, fast_prefetch) if (i == 0 and direct_hazard > 0.0) else None
            if (
                i == 0
                and direct_hazard > 0.0
                and act_assess is not None
                and (act_assess.risk_class is not ActionRiskClass.LOW or not getattr(act_assess, "verb_head", ""))
            ):
                haz = (
                    max(float(direct_hazard), float(act_assess.base_cost))
                    if act_assess.risk_class is ActionRiskClass.CRITICAL
                    else float(direct_hazard)
                )
            elif act.startswith(("macro:", "sop:")) and self.procedural_store is not None:
                pid = act.split(":", 1)[1]
                sop = self._resolve_sop(pid)
                mean_df = float(getattr(sop, "mean_free_energy_delta", 0.0) if sop is not None else 0.0)
                _, _, trials, p_succ = self.get_action_beta_posterior(act)
                if trials == 0 and sop is not None:
                    sr = resolve_score(getattr(sop, "success_rate", None), default=MISSING_SOP_SUCCESS_RATE, unit_interval=True)
                    p_succ = min(float(CANONICAL_CONSTANTS.importance_pin_threshold), max(0.05, sr))
                n_steps = len(getattr(sop, "steps", ()) or ()) if sop is not None else 1
                sig_len = len(str(getattr(sop, "signature", "") or "")) if sop is not None else 0
                pid_jit = int(compute_blake3_digest(pid)[:4], 16) / 65535.0
                mdl_cost = 0.004 * min(n_steps, 12) + 0.0004 * min(sig_len, 80) + 0.0005 * pid_jit
                raw_haz = 0.16 + (1.0 - p_succ) * 0.42 + float(CANONICAL_CONSTANTS.quarter_weight) * mean_df + mdl_cost
                if trials >= SOP_PRUNE_MIN_TRIALS and p_succ < SOP_PRUNE_POSTERIOR_THRESHOLD:
                    raw_haz = max(raw_haz, self.HAZARD_SAFETY_CAP + 0.05)
                haz = float(np.clip(raw_haz, 0.02, 0.90))
                if sop is not None and mean_df < 0.0:
                    epistemics[i] = float(np.clip(abs(mean_df) * 0.55 + p_succ * 0.15, 0.05, 0.90))
            else:
                tgt = act.split(":", 1)[1] if ":" in act else act
                tgt_low = tgt.lower()
                cpof_s, d_v = 0.0, 1
                if tgt in risk_field_map:
                    cpof_s = max(cpof_s, float(risk_field_map.get(tgt, 0.0) or 0.0))
                elif tgt_low in risk_field_lower:
                    cpof_s = max(cpof_s, float(risk_field_lower.get(tgt_low, 0.0) or 0.0))
                resolved_tgt = tgt if (nx_g and hasattr(nx_g, "nodes") and tgt in nx_g) else nodes_lower.get(tgt_low)
                if nx_g and resolved_tgt is not None and resolved_tgt in nx_g:
                    node_attrs = nx_g.nodes[resolved_tgt] if hasattr(nx_g.nodes, "__getitem__") else {}
                    cpof_s = max(
                        cpof_s,
                        float(node_attrs.get("cpof_severity", 0.0) or 0.0),
                        float(node_attrs.get("cpof_risk_field", 0.0) or 0.0),
                    )
                    d_v = int(nx_g.degree(resolved_tgt)) if hasattr(nx_g, "degree") else 1
                assessment = _cached_classify_action_risk(act, entity, fast_prefetch)
                is_safe_bypass = act.startswith(("verify:", "inspect:", "probe:"))
                if global_cpof > 0.0:
                    cpof_mult = 0.50 if is_safe_bypass else 0.70
                    cpof_s = max(cpof_s, cpof_mult * global_cpof)
                if assessment.risk_class is ActionRiskClass.CRITICAL:
                    haz = 0.90
                elif assessment.risk_class is ActionRiskClass.MODERATE:
                    haz = float(np.clip(0.45 + 0.30 * cpof_s + 0.02 * min(d_v, 5), 0.35, 0.90))
                elif not is_safe_bypass:
                    haz = float(np.clip(0.12 + 0.55 * cpof_s + 0.02 * min(d_v, 5), 0.05, 0.85))
                else:
                    haz = float(np.clip(0.12 + 0.35 * cpof_s + 0.02 * min(d_v, 5), 0.05, 0.85))
            hazards[i] = haz
            hazard_map[act] = float(haz)
        return hazards, epistemics, hazard_map

    def _encode_actions_matrix(
        self,
        actions: list[str],
        action_dim: int = 32,
        *,
        fast_prefetch: bool = False,
    ) -> np.ndarray:
        n = len(actions)
        dim = max(1, int(action_dim))
        mat = np.zeros((n, dim), dtype=np.float32)
        buf = self.latent_buffer
        buf_dim = int(getattr(buf, "action_dim", dim) or dim) if buf is not None else dim
        if not fast_prefetch and buf is not None and dim == buf_dim and hasattr(buf, "_action_vec_cache"):
            uncached = [
                a for a in actions
                if not a.startswith("macro:") and a not in buf._action_vec_cache
            ]
            if len(uncached) > 1:
                enc = getattr(buf, "encoder", None) or get_onnx_dense_encoder()
                if enc is not None and hasattr(enc, "encode_batch"):
                    try:
                        raw_vecs = enc.encode_batch(uncached)
                        for act_str, rvec in zip(uncached, raw_vecs, strict=True):
                            proj = np.asarray(rvec, dtype=np.float64).reshape(-1)
                            if proj.size != dim:
                                proj = self.stiefel_projector.project(proj, target_dim=dim)
                            u_vec, _deg = spherical_normalize(proj)
                            buf._action_vec_cache[act_str] = u_vec.astype(np.float64)
                    except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
                        self._last_error = str(exc)
        for i, act_name in enumerate(actions):
            if act_name.startswith("macro:") and self.procedural_store is not None:
                pid = act_name[6:]
                raw_vec = None
                if hasattr(self.procedural_store, "get_option_delta_vector"):
                    raw_vec = self.procedural_store.get_option_delta_vector(pid)
                if raw_vec is None:
                    sop = self._resolve_sop(pid)
                    if sop is not None and getattr(sop, "latent_action_vector", None):
                        raw_vec = np.asarray(sop.latent_action_vector, dtype=np.float32).ravel()
                if raw_vec is not None and np.linalg.norm(raw_vec) > 1e-6:
                    arr_v = np.asarray(raw_vec, dtype=np.float32).ravel()
                    proj = np.asarray(
                        self.stiefel_projector.project(arr_v, target_dim=dim), dtype=np.float32
                    )
                    if proj.size < dim:
                        proj = np.pad(proj, (0, dim - proj.size))
                    mat[i] = spherical_normalize(proj)[0]  # V324 (P1-7)
                    continue
            if fast_prefetch:
                if buf is not None and dim == buf_dim and hasattr(buf, "_action_vec_cache"):
                    cached_vec = buf._action_vec_cache.get(act_name)
                    if cached_vec is not None:
                        vec = self._project_state_vector(cached_vec, target_dim=dim)
                        if vec.size < dim:
                            vec = np.pad(vec, (0, dim - vec.size))
                        mat[i] = spherical_normalize(vec)[0]
                        continue
                mat[i] = self._project_hash_stiefel(act_name, target_dim=dim)
                continue
            if buf is not None and hasattr(buf, "encode_action") and dim == buf_dim:
                try:
                    vec = self._project_state_vector(
                        buf.encode_action(ActionPlan(name=act_name)), target_dim=dim
                    )
                    if vec.size < dim:
                        vec = np.pad(vec, (0, dim - vec.size))
                    mat[i] = spherical_normalize(vec)[0]  # V324 (P1-7)
                    continue
                except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
                    self._last_error = str(exc)
            mat[i] = self._encode_text_stiefel(act_name, target_dim=dim)
        return mat

    def plan(
        self,
        entity: str,
        action: str,
        depth: int = 4,
        goal: Any | None = None,
        n_sims: int = 128,
        direct_hazard: float = 0.0,
        engine: Any | None = None,
        early_stop: bool = False,
        fast_prefetch: bool = False,
        preselected_candidates: list[str] | None = None,
        emit_pulse: bool = True,
    ) -> MCTSPlanResult:
        """Executes Latent MCTS search on S^31 Hopfield manifold over real JEPA world transitions."""
        candidates = self._discover_candidate_actions(
            entity,
            action,
            fast_prefetch=fast_prefetch,
            preselected_candidates=preselected_candidates,
        )
        overrides_snap = self._action_hazard_overrides
        hazards, epistemics, hazard_map = self._evaluate_action_hazards_and_priors(
            candidates, entity, direct_hazard, fast_prefetch=fast_prefetch
        )
        for i, act_c in enumerate(candidates):
            act_k = self._norm_action_key(act_c)
            if act_k in overrides_snap:
                hazards[i] = max(float(hazards[i]), float(overrides_snap[act_k]))
                hazard_map[act_c] = float(hazards[i])
        # V321-OMEGA §4: filtr bezpieczeństwa PRZED wyszukiwaniem — destrukcyjne akcje poza przestrzenią polityki
        _keep_idx = [i for i, _h in enumerate(hazards) if float(_h) < self.HAZARD_SAFETY_CAP]
        if not _keep_idx:
            _keep_idx = [int(np.argmin(np.asarray(hazards, dtype=np.float32)))]
        if len(_keep_idx) < len(candidates):
            candidates = [candidates[i] for i in _keep_idx]
            hazards = np.asarray(hazards, dtype=np.float32)[_keep_idx]
            epistemics = np.asarray(epistemics, dtype=np.float32)[_keep_idx]
            hazard_map = {candidates[i]: float(hazards[i]) for i in range(len(candidates))}
        buf = self.latent_buffer
        use_jepa = buf is not None and hasattr(buf, "predict_transition")
        if use_jepa:
            a_dim = int(getattr(buf, "action_dim", 16) or 16)
            a_vecs = self._encode_actions_matrix(candidates, action_dim=a_dim, fast_prefetch=fast_prefetch)
            k_embed = min(a_dim, 32)
            actions_mat = np.zeros((len(candidates), 32), dtype=np.float32)
            actions_mat[:, :k_embed] = a_vecs[:, :k_embed]
        else:
            a_vecs = self._encode_actions_matrix(candidates, action_dim=32, fast_prefetch=fast_prefetch)
            actions_mat = a_vecs

        t0 = time.perf_counter()
        s0 = np.zeros(32, dtype=np.float32)
        if buf is not None and hasattr(buf, "current_state") and buf.current_state is not None:
            raw_s0 = getattr(buf.current_state, "s0", None) or getattr(buf.current_state, "vector", None)
            if raw_s0 is not None:
                s0 = self._project_state_vector(raw_s0)
        if np.linalg.norm(s0) < 1e-6:
            s0 = self._encode_text_stiefel(entity, target_dim=32).astype(np.float32)
        s0, _s0_deg = spherical_normalize(s0)  # V324 (P1-7): norma 0 nigdy nie wchodzi na sfere

        c_star = np.zeros(32, dtype=np.float32)
        if goal is not None and isinstance(goal, np.ndarray) and goal.size:
            c_star = self._project_state_vector(goal)
        elif buf is not None and getattr(buf, "_s2_state", None) is not None and getattr(buf._s2_state, "vector", None) is not None:
            c_star = self._project_state_vector(buf._s2_state.vector)
        else:
            c_star = s0.copy()
        c_star /= (float(np.linalg.norm(c_star)) + 1e-12)

        if buf is not None and hasattr(buf, "_get_hopfield_memory_matrix"):
            x_mem_all = buf._get_hopfield_memory_matrix()
            x_mem = (
                np.ascontiguousarray(x_mem_all[-32:], dtype=np.float32)
                if x_mem_all.ndim == 2 and x_mem_all.shape[0] >= 2
                else actions_mat.copy()
            )
        else:
            x_mem_list = []
            if buf is not None and hasattr(buf, "history") and buf.history:
                for s in buf.history[-32:]:
                    vec = getattr(s, "vector", None)
                    if vec is not None:
                        v_arr = self._project_state_vector(vec)
                        v_n = float(np.linalg.norm(v_arr))
                        if v_n > 1e-6:
                            x_mem_list.append(v_arr / v_n)
            x_mem = np.stack(x_mem_list, axis=0) if len(x_mem_list) >= 2 else actions_mat.copy()
        k_mem = x_mem.shape[0]

        w_s_mcts: np.ndarray | None = None
        w_a_mcts: np.ndarray | None = None
        bias_mcts: np.ndarray | None = None
        cur_latent_state: LatentState | None = None
        if use_jepa:
            cur_step = int(getattr(getattr(buf, "current_state", None), "step_index", 0) or 0)
            cur_latent_state = LatentState(
                vector=as_float32_vector(s0), dimension=32, step_index=cur_step,
                timestamp=time.time(), energy_score=0.0, context_tags=[],
            )
            w_s_mcts = np.asarray(buf.w_s, dtype=np.float32)
            bias_mcts = np.asarray(buf.bias, dtype=np.float32).reshape(-1)
            if bias_mcts.size != 32:
                # A JEPA bias is a map parameter, not a point on St(32, k): a wider
                # buffer cannot be repaired by a Stiefel projection, so the dimension
                # contract fails loudly instead of silently truncating the map.
                raise InvariantViolation(
                    module="math.mcts",
                    name="jepa_bias_width",
                    observed=int(bias_mcts.size),
                    expected=32,
                    hint="JEPALatentBuffer.state_dim must equal the 32-D planner basis",
                )
            w_a_raw = np.asarray(buf.w_a, dtype=np.float32)
            w_a_mcts = np.zeros((32, 32), dtype=np.float32)
            rk = min(int(w_a_raw.shape[0]), 32)
            ck = min(int(w_a_raw.shape[1]), 32)
            w_a_mcts[:rk, :ck] = w_a_raw[:rk, :ck]

        n_cands = len(candidates)
        s_hats = np.zeros((n_cands, 32), dtype=np.float32)
        pred_uncs = np.zeros(n_cands, dtype=np.float64)
        tau_half = geodesic_leaky_step(0.5)
        lie_horizon = 1 if fast_prefetch else max(1, min(int(depth), 4))
        lie_rollout_used = False
        s0_f64_2d = np.ascontiguousarray(s0, dtype=np.float64).reshape(1, 32)
        for i in range(n_cands):
            if fast_prefetch and buf is not None and hasattr(buf, "w_s"):
                a_f64_2d = np.ascontiguousarray(a_vecs[i], dtype=np.float64).reshape(1, -1)
                ns_i, _sr_i, unc_i = numba_jepa_step(s0_f64_2d, a_f64_2d, buf.w_s, buf.w_a, buf.bias, buf.w_val)
                s_hat_i = self._project_state_vector(ns_i)
                pred_uncs[i] = float(unc_i)
            elif cur_latent_state is not None and buf is not None:
                pred_tr = buf.predict_transition(
                    cur_latent_state,
                    ActionPlan(name=candidates[i], parameters={}),
                    action_latent=a_vecs[i],
                    speculative=True,
                )
                pred_uncs[i] = float(getattr(pred_tr, "uncertainty", 0.0) or 0.0)
                if hasattr(buf, "rollout_states") and lie_horizon >= 1:
                    lie_seq = buf.rollout_states(s0, [a_vecs[i]] * lie_horizon)
                    s_hat_i = self._project_state_vector(lie_seq[-1])
                    lie_rollout_used = True
                else:
                    s_hat_i = self._project_state_vector(pred_tr.predicted_state.vector)
            else:
                s_hat_i = riemannian_exp_map(s0, np.tanh(actions_mat[i]), step_scale=tau_half).astype(np.float32)
            s_hat_i, hat_deg = spherical_normalize(s_hat_i)
            s_hats[i] = s0 if hat_deg else s_hat_i

        beta = hopfield_effective_beta(dim=32, k_mem=k_mem)
        log_k = float(np.log(max(k_mem, 2)))
        dots_mat = (s_hats @ x_mem.T).astype(np.float64)
        logits_mat = beta * dots_mat
        max_l = np.max(logits_mat, axis=1, keepdims=True)
        exp_l = np.exp(logits_mat - max_l)
        sum_e = np.sum(exp_l, axis=1, keepdims=True)
        lse_vec = (max_l[:, 0] + np.log(np.maximum(sum_e[:, 0] / float(k_mem), 1e-12))) / beta
        e_hop_vec = np.clip(0.5 * (1.0 - lse_vec), 0.0, 1.0)
        p_attn_mat = exp_l / np.maximum(sum_e, 1e-30)
        shannon_h_vec = np.maximum(0.0, -np.sum(p_attn_mat * np.log(np.maximum(p_attn_mat, 1e-30)), axis=1))
        s_hop_raw = p_attn_mat @ x_mem.astype(np.float64)
        s_hop_norms = np.linalg.norm(s_hop_raw, axis=1, keepdims=True)
        s_hop_mat = np.where(s_hop_norms > 1e-12, s_hop_raw / np.maximum(s_hop_norms, 1e-12), s_hats.astype(np.float64))
        half_chord = np.clip(0.5 * np.linalg.norm(s_hats.astype(np.float64) - s_hop_mat, axis=1), 0.0, 1.0)
        d_ens_vec = 2.0 * np.arcsin(half_chord)

        with self._lock:
            for i in range(n_cands):
                c_name = candidates[i]
                c_norm = self._norm_action_key(c_name)
                base_h = float(hazards[i])
                if c_norm in overrides_snap:
                    base_h = max(base_h, float(overrides_snap[c_norm]))
                else:
                    base_h = max(base_h, 0.0)
                hazards[i] = float(np.clip(base_h + 0.10 * float(e_hop_vec[i]), 0.02, 0.98))
                hazard_map[c_name] = float(hazards[i])
                self._action_predicted_hazards[c_norm] = float(hazards[i])
                epi_mi_nats = float(shannon_h_vec[i] * math.tanh(float(d_ens_vec[i])))
                pred_nats = float(pred_uncs[i]) * log_k
                epistemics[i] = float(np.clip(max(float(epistemics[i]), epi_mi_nats, 0.5 * epi_mi_nats + 0.5 * pred_nats), 0.05, max(0.98, log_k)))

        # Kontrakt: wsteczne polaczenie tylko przez RetroCausalEngine.engine
        # (mocki nie maja tego pola — dawniej sonda zwracala zawsze None).
        eng = engine or self.engine
        if eng is None and isinstance(self.causal_engine, RetroCausalEngine):
            eng = self.causal_engine.engine
        if eng is not None and hasattr(eng, "free_energy_nats"):
            fe_val = float(eng.free_energy_nats)
            self.last_fe_source = "engine"
        elif eng is not None and hasattr(eng, "current_free_energy"):
            fe_val = float(eng.current_free_energy)
            self.last_fe_source = "engine"
        else:
            # V324 (open-loop): brak FE = JAWNA neutralna skala (próg _epistemic_weight),
            # nie magiczny 0.005 wyciszajacy epistemike; zrodło instrumentowane.
            fe_val = 0.10
            self.last_fe_source = "missing:neutral"
        w_epist = _epistemic_weight(fe_val)
        self.last_w_epist = w_epist  # V324: jawna instrumentacja otwartej petli

        requested_sims = max(16, int(n_sims))
        eff_sims = requested_sims
        pol_indices = []
        r_probs: Any = []
        total_g = p_risk = h_cost = e_gain = 0.0
        early_stopped = False
        if early_stop and requested_sims >= 64:
            probe_sims = min(32, max(16, requested_sims // 3))
            p_idx, p_probs, p_g, p_r, p_h, p_e = cpp23_latent_mcts_search(
                s0=s0,
                c_star=c_star,
                actions=actions_mat,
                action_hazards=hazards,
                action_epistemic_priors=epistemics,
                w_s=w_s_mcts,
                w_a=w_a_mcts,
                bias=bias_mcts,
                n_sims=probe_sims,
                max_depth=max(1, int(depth)),
                w_prag=0.50,
                w_haz=0.30,
                w_epist=w_epist,
            )
            top_share = max((float(x) for x in p_probs), default=0.0) if p_probs is not None else 0.0
            if top_share >= 0.85:
                pol_indices, r_probs, total_g, p_risk, h_cost, e_gain = p_idx, p_probs, p_g, p_r, p_h, p_e
                eff_sims = probe_sims
                early_stopped = True
        if not early_stopped:
            pol_indices, r_probs, total_g, p_risk, h_cost, e_gain = cpp23_latent_mcts_search(
                s0=s0,
                c_star=c_star,
                actions=actions_mat,
                action_hazards=hazards,
                action_epistemic_priors=epistemics,
                w_s=w_s_mcts,
                w_a=w_a_mcts,
                bias=bias_mcts,
                n_sims=requested_sims,
                max_depth=max(1, int(depth)),
                w_prag=0.50,
                w_haz=0.30,
                w_epist=w_epist,
            )
        dt_us = (time.perf_counter() - t0) * 1_000_000.0
        policy_actions = [candidates[idx] for idx in pol_indices if idx < len(candidates)] or [candidates[0]]
        # V321-OMEGA §4: druga warstwa — po Hopfield-updacie hazard może wzrosnąć; polityka NIE zawiera akcji >= CAP
        _post_cap = self.HAZARD_SAFETY_CAP
        _post_hazards = [float(hazard_map.get(_a, 0.0)) for _a in policy_actions]
        _safe = [_a for _a, _h in zip(policy_actions, _post_hazards, strict=True) if _h < _post_cap]
        if _safe:
            policy_actions = _safe
        else:
            _min_idx = int(np.argmin(np.asarray(_post_hazards, dtype=np.float32)))
            policy_actions = [policy_actions[_min_idx]]
        epistemic_target: str | None = None
        if e_gain > 0.35 and fe_val > 0.15 and len(policy_actions) > 0:
            epistemic_target = f"hypothesis_verification:{entity}:{policy_actions[0]}"

        if emit_pulse:
            with self._lock:
                self.last_pulse_metrics = {
                    "mcts_latency_us": float(dt_us),
                    "mcts_simulations": float(eff_sims),
                    "mcts_max_depth": float(max(1, int(depth))),
                    "expected_free_energy_G": float(total_g),
                }
        return MCTSPlanResult(
            optimal_policy_actions=policy_actions,
            expected_free_energy_G=float(total_g),
            pragmatic_risk=float(p_risk),
            hazard_cost=float(h_cost),
            epistemic_info_gain=float(e_gain),
            root_action_distribution=[float(p) for p in r_probs],
            tree_simulations=int(eff_sims),
            tree_max_depth=max(1, int(depth)),
            mcts_latency_us=float(dt_us),
            epistemic_foraging_target=epistemic_target,
            action_hazard_map=hazard_map,
            lie_rollout_used=lie_rollout_used,
        )

    def verify_macro_execution(
        self,
        procedure_id: str,
        delta_f: float,
        observed_postconditions: list[str] | None = None,
        tau_fail: float = 0.5,
    ) -> bool:
        """Verifies macro execution against postcondition predicates and surprise jump delta_F."""
        if self.procedural_store is None:
            return True
        # Kontrakt: procedural_store to SleepBaker (baked_sops inicjalizowane w __init__).
        sops = self.procedural_store.baked_sops
        sop = (
            next((s for s in (sops or []) if getattr(s, "procedure_id", "") == procedure_id), None)
            if isinstance(sops, list)
            else (sops.get(procedure_id) if sops else None)
        )
        if sop is None:
            return True
        is_falsified = delta_f > tau_fail
        post = getattr(sop, "postcondition_predicates", [])
        if post and observed_postconditions is not None and not any(p in observed_postconditions for p in post):
            is_falsified = True
        if is_falsified:
            if hasattr(self.procedural_store, "falsify_procedure"):
                self.procedural_store.falsify_procedure(procedure_id)
            else:
                sop.popper_falsification_count += 1
                sop.epistemic_status = "FALSIFIED"
            return False
        return True
