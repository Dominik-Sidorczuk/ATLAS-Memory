"""Ring 3 (cognition): HybridMemoryEngine Facade Wiring Cognitive & Substrate Rings."""
from __future__ import annotations

import asyncio
import concurrent.futures
import hashlib
import math
import re
import sqlite3
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from atlas_memory.cognition.active_sensing import get_active_sensing_engine
from atlas_memory.cognition.arbiter import ConflictArbiter
from atlas_memory.cognition.sleep_pipeline import MemoryAuditor
from atlas_memory.cognition.sop_baker import SleepBaker
from atlas_memory.cognition.write_pipeline import (
    F_CLAMP_MAX,
    F_RAW_MAX,
    compare_surprise,
    idle_decay,
    select_regime_with_hysteresis,
    smooth_free_energy,
    ttt_loss_surprise,
)
from atlas_memory.math.causal import RetroCausalEngine
from atlas_memory.math.dynamics import JEPALatentBuffer
from atlas_memory.math.inference import BayesianPrecisionTensor
from atlas_memory.math.manifolds import (
    adapt_stiefel_windowed,
    get_stiefel_projector,
    project_vector_orthonormal,
    spherical_normalize,
)
from atlas_memory.math.mcts import LatentMCTSPlanner
from atlas_memory.math.optimization import SalienceDecayEngine
from atlas_memory.math.ttt import TTTLayer
from atlas_memory.spec import text as native_json
from atlas_memory.spec.bus import WriteCommand
from atlas_memory.spec.constants import (
    CANONICAL_CONSTANTS,
    INITIAL_FREE_ENERGY_NATS,
    REGIME_COLD_IDLE,
    REGIME_MIN_DWELL_SECONDS,
)
from atlas_memory.spec.contracts import EpistemicInquiryEnvelope, is_read_path_active
from atlas_memory.spec.errors import InvariantViolation
from atlas_memory.spec.models import (
    SHADOW_PROMOTION_PENDING,
    ActionPlan,
    EpistemicTelemetrySnapshot,
    MemoryRecord,
    PredictedTransition,
    state_variable_authority,
)
from atlas_memory.spec.paths import get_config
from atlas_memory.spec.protocols import emit_log_event as log_event
from atlas_memory.spec.protocols import get_telemetry_sink
from atlas_memory.spec.text import EntityCanonicalizer
from atlas_memory.substrate.checkpoints import (
    ArrowTrajectoryBuffer,
    CognitiveControlSnapshot,
    load_cognitive_control_state,
    save_cognitive_control_state,
)
from atlas_memory.substrate.graph_store import LADYBUG_BUFFER_POOL_BYTES, LadybugGraphStore
from atlas_memory.substrate.kv_wal import VerifiedKVStore
from atlas_memory.substrate.vector_index import USearchVectorStore, build_encoder, load_vector_backend
from atlas_memory.substrate.write_path import EpistemicWritePath

TTT_VECTOR_SOURCE: str = "real"
_SELF_ENTITY_PREFIX = "self:"


def _domain_frontier_entities_from_seq(entities: Sequence[str]) -> list[str]:
    """Zwraca wyłącznie domenowe encje OED; pingi `self:*` są efemeryczne."""
    return [
        str(entity).strip()
        for entity in entities
        if str(entity).strip() and not str(entity).strip().startswith(_SELF_ENTITY_PREFIX)
    ]


def _domain_frontier_entities(entry: EpistemicInquiryEnvelope) -> list[str]:
    """Zwraca wyłącznie domenowe encje OED; pingi `self:*` są efemeryczne."""
    return _domain_frontier_entities_from_seq(entry.missing_or_conflicting_entities)


def _is_domain_frontier_entry(entry: EpistemicInquiryEnvelope) -> bool:
    """True dla zapytania OED z co najmniej jedną encją domenową (self:* pingi są efemeryczne)."""
    return bool(_domain_frontier_entities(entry))


def _frontier_entry_without_self_entities(entry: EpistemicInquiryEnvelope) -> dict[str, str | float | list[str]]:
    """Kopiuje OED payload z wyłącznie domenowymi encjami, nie mutując aktywnego frontier."""
    return {
        "inquiry_id": entry.inquiry_id,
        "uncertainty_type": entry.uncertainty_type,
        "missing_or_conflicting_entities": _domain_frontier_entities(entry),
        "expected_info_gain_nats": float(entry.expected_info_gain_nats),
        "disambiguating_probe": entry.disambiguating_probe,
        "query": entry.query,
        "status": entry.status,
        "created_at": float(entry.created_at),
    }


def _frontier_envelope_from_dict(entry: dict[str, Any]) -> EpistemicInquiryEnvelope | None:
    """Odtwarza utrwalony domenowy envelope; None dla rekordu self:*/uszkodzonego (bez crasha)."""
    if not hasattr(entry, "get"):
        return None
    domain_entities = _domain_frontier_entities_from_seq(entry.get("missing_or_conflicting_entities") or ())
    if not domain_entities:
        return None
    try:
        return EpistemicInquiryEnvelope(
            inquiry_id=str(entry["inquiry_id"]),
            uncertainty_type=str(entry["uncertainty_type"]),
            missing_or_conflicting_entities=tuple(domain_entities),
            expected_info_gain_nats=float(entry["expected_info_gain_nats"]),
            disambiguating_probe=str(entry.get("disambiguating_probe") or ""),
            query=str(entry.get("query") or ""),
            status="OPEN",
            created_at=float(entry.get("created_at") or 0.0),
        )
    except (KeyError, TypeError, ValueError) as envelope_exc:
        log_event(
            "engine", "WARNING", "Skipping malformed persisted frontier inquiry %r: %s",
            entry.get("inquiry_id"), envelope_exc,
        )
        return None


class HybridMemoryEngine:
    """Hybrydowy silnik pamięci produkcyjnej dla Hermes Agent."""

    def __init__(
        self,
        vector_store: USearchVectorStore, graph_client: LadybugGraphStore, kv_store: VerifiedKVStore,
        ttt_layer: TTTLayer | None = None, latent_buffer: JEPALatentBuffer | None = None,
        trajectory_buffer: ArrowTrajectoryBuffer | None = None, auditor: MemoryAuditor | None = None,
        canonicalizer: EntityCanonicalizer | None = None,
        decay_engine: SalienceDecayEngine | None = None, active_sensing_engine: Any | None = None,
        write_path: EpistemicWritePath | None = None,
        conflict_arbiter: Any | None = None,
    ):
        cfg = get_config()
        self.vector_store = vector_store
        self.graph = graph_client
        self.kv = kv_store
        self.latent = latent_buffer or JEPALatentBuffer()
        self.ttt = ttt_layer or TTTLayer(
            input_dim=self.latent.state_dim, hidden_dim=self.latent.action_dim,
            learning_rate=cfg.ttt_lr, weight_decay=cfg.ttt_weight_decay,
        )
        self.ttt_vector_source: str = TTT_VECTOR_SOURCE
        self.trajectory_buffer = trajectory_buffer or ArrowTrajectoryBuffer(state_dim=self.latent.state_dim)
        self.canonicalizer = canonicalizer or EntityCanonicalizer()
        sensing = active_sensing_engine or get_active_sensing_engine()
        self.decay_engine = decay_engine or SalienceDecayEngine(active_sensing_engine=sensing)
        self.precision_tensor = BayesianPrecisionTensor(kv_store=self.kv)
        eff_arbiter = (
            conflict_arbiter
            if conflict_arbiter is not None
            else (
                getattr(write_path, "conflict_arbiter", None)
                if write_path is not None and getattr(write_path, "conflict_arbiter", None) is not None
                else ConflictArbiter(precision_tensor=self.precision_tensor)
            )
        )
        self.write_path = write_path or EpistemicWritePath(
            kv_store=self.kv, graph_store=self.graph, vector_store=self.vector_store,
            ttt_layer=self.ttt, jepa_buffer=self.latent, conflict_arbiter=eff_arbiter, engine=self,
        )
        if self.write_path.engine is None:
            self.write_path.engine = self
        if self.write_path.conflict_arbiter is None:
            self.write_path.conflict_arbiter = eff_arbiter
        self.conflict_arbiter = self.write_path.conflict_arbiter
        self.conflict_arbiter.precision_tensor = self.precision_tensor
        self.hot_buffer = self.write_path.hot_buffer
        self.auditor = auditor or MemoryAuditor(
            graph_store=self.graph, kv_store=self.kv, vector_store=self.vector_store,
            decay_engine=self.decay_engine, write_path=self.write_path,
        )
        self.auditor.engine = self
        self.auditor.trajectory_buffer = self.trajectory_buffer
        self.auditor.latent_buffer = self.latent
        self.active_sensing = sensing
        self.sleep_recommended: bool = False
        self.sleep_cycles_completed: int = 0
        self.last_sleep_ts: float = 0.0
        if self.active_sensing.precision_tensor is None:
            self.active_sensing.precision_tensor = self.precision_tensor
        if self.active_sensing.kv_store is None:
            self.active_sensing.kv_store = self.kv
        if self.decay_engine.precision_tensor is None:
            self.decay_engine.precision_tensor = self.precision_tensor
        if hasattr(self.auditor, "arbiter") and hasattr(self.auditor.arbiter, "precision_tensor"):
            self.auditor.arbiter.precision_tensor = self.precision_tensor

        self._fe_cache: tuple[tuple[Any, ...], float, float, str] | None = None
        self._last_uncertainty: dict[str, float] = {"u_alea_nats": 0.0, "u_epist_nats": 0.0, "u_contra_nats": 0.0}
        self.causal_engine: Any | None = RetroCausalEngine(
            graph_client=self.graph,
            latent_buffer=self.latent,
            write_path=self.write_path,
            engine=self,
            precision_tensor=self.precision_tensor,
            active_sensing=self.active_sensing,
        )
        if self.write_path.causal_engine is None:
            self.write_path.causal_engine = self.causal_engine
        self._free_energy: float = INITIAL_FREE_ENERGY_NATS
        self._last_surprise_delta: float = 0.0
        self._last_activity_ts: float = time.time()
        self._last_jepa_divergence: float = 0.0
        self._epistemic_regime: str = REGIME_COLD_IDLE
        self._epistemic_regime_dwell: int = 0
        self._epistemic_regime_switch_ts: float = 0.0
        self._evidence_support_count: int = 0
        # V365: adaptacyjne granice reżimu (GMM-BIC po śnie); None = domyślne z konfiguracji.
        self._regime_thresholds: tuple[float, float] | None = None
        self._l0_executor: concurrent.futures.ThreadPoolExecutor | None = None
        self._l0_future: Any | None = None
        self._l0_schedule_lock = threading.RLock()
        self._l0_persist_dirty = False
        self._l0_persist_lock = threading.Lock()
        self._l0_heavy_persist_every_steps: int = 25
        self._l0_heavy_persist_interval_s: float = 10.0
        self._last_heavy_persist_step: int = int(self.ttt.step_count or 0)
        self._last_heavy_persist_mono: float = time.monotonic()
        self._worker_task: asyncio.Task[Any] | None = None
        self._last_micro_consolidation_t: float = 0.0
        self.stiefel_milestone_steps: int = 250
        self._last_stiefel_milestone_step: int = int(self.ttt.lifetime_step_count or 0)
        # V365: referencje attachowanych podsystemów + odtworzony snapshot sterowania (zero amnezji).
        self._prefetch_engine: Any | None = None
        self._active_sensing_engine: Any | None = None
        self._loaded_control_snapshot: CognitiveControlSnapshot | None = None
        self.base_dir: Path | None = Path(self.kv.db_path).parent if (self.kv.db_path and str(self.kv.db_path).strip()) else None
        if self.base_dir:
            ttt_hyd = False
            lat_hyd = False
            if self.ttt is not None and not self.ttt._state_hydrated:
                ttt_hyd = bool(self.ttt.hydrate_state(self.base_dir))
            if self.latent is not None and not self.latent._state_hydrated:
                lat_hyd = bool(self.latent.hydrate_state(self.base_dir))
            if (ttt_hyd or lat_hyd) and self.latent is not None and hasattr(self.latent, "anchor_l0_to_l1"):
                self.latent.anchor_l0_to_l1(self.ttt, gamma_boot=CANONICAL_CONSTANTS.quarter_weight)
            self._last_stiefel_milestone_step = int(self.ttt.lifetime_step_count or 0)
            self._hydrate_cognitive_control_state()
        self._hydrate_l0_step_counter()
        # V272 T1 (F-103): singleton procedural store na silniku. Ten sam obiekt
        # SleepBaker konsumuje planner MCTS (macro:* akcje) i faza REM2 snu —
        # hydratacja SOP z KV (`sop:procedure:*`) przy konstrukcji engine.
        self.procedural_store = SleepBaker()
        self.procedural_store.write_path = self.write_path
        self.procedural_store.engine = self
        self.procedural_store._base_dir = self.base_dir
        self._mcts_planner: LatentMCTSPlanner | None = None
        if self.kv is not None:
            self.kv.write_path = self.write_path
            self.kv.engine = self
        if hasattr(self.procedural_store, "hydrate_from_kv"):
            try:
                self.procedural_store.hydrate_from_kv(self.kv)
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                log_event("engine", "DEBUG", "procedural_store hydration skipped: %s", exc)
        if self.latent is not None:
            cs_latch = self.latent.current_state
            if float(self.latent.last_divergence or 0.0) > 0.0 or float(getattr(cs_latch, "energy_score", 0.0) or 0.0) > 0.0:
                self.compute_free_energy()

    def get_mcts_planner(self) -> LatentMCTSPlanner:
        """Unified MCTS planner factory (Ekscyzja #3): injects procedural_store + empirical option deltas once."""
        if self._mcts_planner is None:
            self._mcts_planner = LatentMCTSPlanner(
                latent_buffer=self.latent,
                causal_engine=self.causal_engine,
                vector_store=self.vector_store,
                procedural_store=self.procedural_store,
                kv_store=self.kv,
                engine=self,
            )
            self._mcts_planner.graph_client = self.graph
        if self.procedural_store is not None:
            self.procedural_store.refresh_empirical_option_deltas(self.base_dir)
        return self._mcts_planner

    def note_predictive_activity(self, surprise: float | None = None) -> None:
        """Resets idle cooling clock and records the latest prediction error."""
        now = time.time()
        val = float(surprise) if surprise is not None else max(0.0, float(self._last_jepa_divergence))
        if surprise is None and self.latent is not None:
            cs = self.latent.current_state
            if cs is not None and getattr(cs, "energy_score", None) is not None:
                val = max(val, float(cs.energy_score))
        self._last_surprise_delta = max(0.0, val)
        self._last_activity_ts = now
        self._last_jepa_divergence = val
        self._evidence_support_count = int(self._evidence_support_count or 0) + 1
        if isinstance(self, HybridMemoryEngine):
            self.compute_free_energy()

    @property
    def l0_ttt(self) -> TTTLayer:
        return self.ttt

    @property
    def ttt_layer(self) -> TTTLayer:
        return self.ttt

    def compute_free_energy(
        self,
        beta_kl: float = 0.1,
        gamma_top: float = 0.5,
    ) -> tuple[float, str]:
        """V250: Wariacyjny funkcjonał F_ATLAS z Exponential Idle Cooling + reżim epistemiczny.

        F_t = delta_eff(t) + beta_KL * L_TTT-iso(t) + gamma_top * CPoF_sev * (1 - rho_mat) * decay,
        delta_eff(t) = delta_last * exp(-dt_idle/60); clamp [0,1]; EWMA z prev.
        """
        # 1. L_JEPA: Surprise / Prediction Error
        l_jepa = 0.0
        if self.latent is not None:
            l_jepa = float(self.latent.last_divergence or 0.0)
            if l_jepa <= 0.0:
                cs = self.latent.current_state
                if cs is not None and getattr(cs, "energy_score", None) is not None:
                    l_jepa = float(cs.energy_score)

        # 2. L_TTT-iso: Complexity / Manifold Drift — V250 (OPEN-1): WYŁĄCZNIE świeży
        # błąd rekonstrukcji; norma istniejących wag = floor stały (1.092 drift) — Zakaz.
        l_ttt = 0.0
        if self.ttt is not None:
            last_loss = self.ttt._last_loss
            if last_loss > 0.0:
                l_ttt = ttt_loss_surprise(last_loss, self.ttt.input_dim)

        # 3. CPoF_sev * (1 - rho_mat): Topological Vulnerability
        cpof_s = 0.0
        if self.graph is not None and hasattr(self.graph, "get_cpof_severity"):
            try:
                cpof_s = float(self.graph.get_cpof_severity())
            except (RuntimeError, OSError, ValueError, KeyError) as exc:
                log_event("engine", "DEBUG", "get_cpof_severity fallback: %s", exc)
                cpof_s = 0.0

        rho_mat = 1.0
        if self.graph is not None and hasattr(self.graph, "get_materialization_ratio"):
            try:
                rho_mat = float(self.graph.get_materialization_ratio())
            except (RuntimeError, OSError, ValueError, KeyError) as exc:
                log_event("engine", "DEBUG", "get_materialization_ratio fallback: %s", exc)
                rho_mat = 1.0

        now = time.time()
        ttt_step_sig = int(self.ttt.lifetime_step_count or 0) if self.ttt is not None else 0
        fe_sig = (ttt_step_sig, round(l_jepa, 8), round(l_ttt, 8), round(cpof_s, 8), round(rho_mat, 8), float(beta_kl), float(gamma_top), round(float(self._last_activity_ts), 3))
        cached_fe = self._fe_cache
        if cached_fe is not None and cached_fe[0] == fe_sig and (now - cached_fe[1]) < 0.1:
            return float(cached_fe[2]), str(cached_fe[3])
        prev_activity_ts = float(self._last_activity_ts)
        new_surprise, new_activity_ts, new_jepa_div = compare_surprise(
            float(self._last_surprise_delta),
            prev_activity_ts,
            float(self._last_jepa_divergence),
            l_jepa,
            t_now=now,
        )
        self._last_surprise_delta = new_surprise
        self._last_activity_ts = prev_activity_ts if is_read_path_active() else new_activity_ts
        self._last_jepa_divergence = new_jepa_div
        dt_idle = max(0.0, now - float(self._last_activity_ts))
        decay = idle_decay(dt_idle)
        delta_eff = max(float(self._last_surprise_delta), 0.50 * l_jepa if l_jepa > 0.0 else 0.0) * decay
        topological_vuln = cpof_s * max(0.0, 1.0 - rho_mat) * decay
        e_hop = 0.0
        if self.latent is not None:
            cs_hop = self.latent.current_state
            if cs_hop is not None and getattr(cs_hop, "vector", None) is not None:
                _, e_hop = self.latent.hopfield_retrieve(cs_hop.vector)

        f_t = delta_eff + beta_kl * (l_ttt + 0.5 * e_hop) * decay + gamma_top * topological_vuln
        f_raw = min(F_RAW_MAX, float(max(0.0, f_t)))
        prev_fe = float(self._free_energy)
        if abs(prev_fe - INITIAL_FREE_ENERGY_NATS) < 1e-9 and f_raw > INITIAL_FREE_ENERGY_NATS:
            f_t = round(min(F_CLAMP_MAX, f_raw), 6)
        else:
            f_t = round(min(F_CLAMP_MAX, smooth_free_energy(prev_fe, f_raw)), 6)
        self._free_energy = f_t

        has_support = bool(
            int(self._evidence_support_count or 0) > 0
            or l_jepa > 0.0
            or float(self._last_jepa_divergence) > 0.0
            or float(self._last_surprise_delta) > 0.0
        )
        regime = select_regime_with_hysteresis(
            f_t,
            state_holder=self,
            min_dwell_s=REGIME_MIN_DWELL_SECONDS,
            evidence_support=1 if has_support else 0,
            strict_time_dwell=True,
        )
        self._epistemic_regime = regime
        self._fe_cache = (fe_sig, now, float(f_t), str(regime))
        return f_t, regime

    @property
    def current_free_energy(self) -> float:
        """Pure side-effect-free read of the current variational free energy."""
        return float(self._free_energy)

    @property
    def free_energy_nats(self) -> float:
        """Canonical unit-named variational free energy property (units: nats)."""
        return float(self._free_energy)

    @property
    def current_epistemic_regime(self) -> str:
        """Single Source of Truth pure read of epistemic_regime across all subsystems."""
        return str(self._epistemic_regime)

    def get_epistemic_telemetry_snapshot(self, force_refresh: bool = False) -> EpistemicTelemetrySnapshot:
        """V197/V200/V317: Zatomizowany, spójny snapshot telemetrii metapoznawczej dla SQLite i UnifiedArrowRing."""
        if force_refresh:
            self.compute_free_energy()
        ttt_step = int(self.ttt.step_count) if self.ttt is not None else 0
        ttt_hash = str(self.ttt.ttt_step_hash or "") if self.ttt is not None else ""
        if not ttt_hash:
            ttt_hash = hashlib.sha256(f"engine:{ttt_step}".encode("ascii")).hexdigest()[:16]
        ttt_step_energy = round(float(self.ttt.step_energy_ewma or 0.0), 6) if self.ttt is not None else 0.0
        ttt_lifetime_energy = round(float(self.ttt.lifetime_energy or 0.0), 6) if self.ttt is not None else 0.0

        jepa_e = 0.0
        jepa_div = 0.0
        f_hier_nats = 0.0
        vicreg_loss = 0.0
        if self.latent is not None:
            cs = self.latent.current_state
            if cs is not None:
                e_cos = getattr(cs, "energy_cosine_dist", None)
                if e_cos is None:
                    e_cos = getattr(cs, "energy_score", None)
                if e_cos is not None:
                    jepa_e = min(max(float(e_cos), 0.0), 2.0)
                elif getattr(cs, "vector", None) is not None:
                    jepa_e = min(max(float(self.latent.compute_energy(cs.vector)), 0.0), 2.0)
                f_hier_nats = float(getattr(cs, "f_hier_nats", 0.0) or self.latent._last_f_hier or 0.0)
                vicreg_loss = float(
                    getattr(cs, "vicreg_loss", 0.0)
                    or self.latent._last_adapt_loss
                    or self.latent._last_vicreg_loss
                    or 0.0
                )
            jepa_div = float(self.latent.last_divergence or 0.0)
        is_measured = bool((jepa_e > 0.0 or jepa_div > 0.0 or f_hier_nats > 0.0) or ttt_step > 0)
        if not force_refresh and is_measured and abs(float(self._free_energy) - INITIAL_FREE_ENERGY_NATS) < 1e-9:
            self.compute_free_energy()
        prov = "measured" if is_measured else "uninitialized"

        # V219 (W2): jedno spójne źródło rangi spektralnej — trajektoria bufora JEPA;
        # `ttt.effective_rank` tylko jako fallback, gdy bufor L1 nie istnieje.
        eff_rank = None
        if self.latent is not None:
            try:
                eff_rank = float(self.latent.trajectory_effective_rank())
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                log_event("engine", "DEBUG", "trajectory_effective_rank fallback: %s", exc)
                eff_rank = None
        if eff_rank is None:
            t_rank = float(self.ttt.effective_rank) if self.ttt is not None else 1.0
            eff_rank = max(t_rank, 1.0)

        cpof_c = 0
        cpof_s = 0.0
        if self.graph is not None:
            if hasattr(self.graph, "count_critical_paths"):
                try:
                    cpof_c = int(self.graph.count_critical_paths())
                except (RuntimeError, OSError, ValueError, KeyError) as exc:
                    log_event("engine", "DEBUG", "count_critical_paths fallback: %s", exc)
                    cpof_c = 0
            if hasattr(self.graph, "get_cpof_severity"):
                try:
                    cpof_s = float(self.graph.get_cpof_severity())
                except (RuntimeError, OSError, ValueError, KeyError) as exc:
                    log_event("engine", "DEBUG", "get_cpof_severity snapshot fallback: %s", exc)
                    cpof_s = 0.0
        cpof_cycle = int(self.causal_engine._last_cpof_count or 0) if self.causal_engine is not None else 0
        hm = self.latent.get_hierarchy_metrics() if self.latent is not None else {}

        free_energy_f = self.current_free_energy
        epistemic_regime = self.current_epistemic_regime
        j_cos_rounded = round(jepa_e, 6)
        q_nov_rounded = round(
            min(2.0, max(0.0, float(self.latent.last_query_novelty or 0.0)))
            if self.latent is not None
            else 0.0,
            6,
        )
        cp_prob_rounded = round(max(0.0, min(1.0, cpof_s)), 4)
        return EpistemicTelemetrySnapshot(
            ttt_step=ttt_step,
            ttt_step_hash=ttt_hash,
            ttt_step_energy=ttt_step_energy,
            ttt_lifetime_energy=ttt_lifetime_energy,
            jepa_energy=j_cos_rounded,
            jepa_energy_cosine_dist=j_cos_rounded,
            jepa_divergence=round(jepa_div, 6),
            query_novelty_cosine_dist=q_nov_rounded,
            f_hier_nats=round(f_hier_nats, 6),
            vicreg_loss=round(vicreg_loss, 6),
            effective_rank=round(eff_rank, 4),
            cpof_count=cpof_c,
            cpof_total_cumulative=cpof_c,
            cpof_cycle_count=cpof_cycle,
            cpof_severity=cp_prob_rounded,
            cpof_severity_prob=cp_prob_rounded,
            hierarchy_coherence_l0_l1=float(hm.get("hierarchy_coherence_l0_l1", 0.0) or 0.0),
            hierarchy_coherence_l1_l2=float(hm.get("hierarchy_coherence_l1_l2", 0.0) or 0.0),
            tau0_delta=float(hm.get("tau0_delta", 0.0) or 0.0),
            tau1_delta=float(hm.get("tau1_delta", 0.0) or 0.0),
            tau2_delta=float(hm.get("tau2_delta", 0.0) or 0.0),
            tau0_norm=float(hm.get("tau0_norm", 0.0) or 0.0),
            tau1_norm=float(hm.get("tau1_norm", 0.0) or 0.0),
            tau2_norm=float(hm.get("tau2_norm", 0.0) or 0.0),
            tau0_sphere_norm=float(hm.get("tau0_sphere_norm", hm.get("tau0_norm", 0.0)) or 0.0),
            tau1_sphere_norm=float(hm.get("tau1_sphere_norm", hm.get("tau1_norm", 0.0)) or 0.0),
            tau2_sphere_norm=float(hm.get("tau2_sphere_norm", hm.get("tau2_norm", 0.0)) or 0.0),
            tau0_barycentric_chord_norm=float(hm.get("tau0_barycentric_chord_norm", 0.0) or 0.0),
            tau1_barycentric_chord_norm=float(hm.get("tau1_barycentric_chord_norm", 0.0) or 0.0),
            tau2_barycentric_chord_norm=float(hm.get("tau2_barycentric_chord_norm", 0.0) or 0.0),
            u_alea_nats=round(max(0.0, float(self._last_uncertainty.get("u_alea_nats", 0.0) or 0.0)), 6),
            u_epist_nats=round(max(0.0, float(self._last_uncertainty.get("u_epist_nats", 0.0) or 0.0)), 6),
            u_contra_nats=round(max(0.0, float(self._last_uncertainty.get("u_contra_nats", 0.0) or 0.0)), 6),
            telemetry_provenance=prov,
            free_energy_F=free_energy_f,
            free_energy_nats=free_energy_f,
            epistemic_regime=epistemic_regime,
        )

    def _hydrate_l0_step_counter(self) -> None:
        """Wczytuje licznik krokow L0-TTT z SQLite do warstwy TTT."""
        kv = self.kv
        if kv is None or not hasattr(kv, "load_l0_step_counter"):
            return
        try:
            stored = kv.load_l0_step_counter()
        except (RuntimeError, OSError, ValueError, KeyError) as hydrate_exc:
            log_event("engine","DEBUG","L0-TTT counter hydration failed: %s", hydrate_exc)
            return
        if not hasattr(stored, "get"):
            return
        steps = stored.get("step_count")
        if isinstance(steps, int) and steps > 0 and hasattr(self.ttt, "restore_counters"):
            energy = stored.get("total_energy")
            self.ttt.restore_counters(steps, float(energy) if isinstance(energy, (int, float)) else 0.0)
            log_event("engine", "INFO", "Restored L0-TTT step counter from persistent state: steps=%d", steps)

    def _hydrate_cognitive_control_state(self) -> None:
        """Odtwarza adaptacyjny stan sterowania z `<base_dir>/cognitive_control_state.zst` (regime/cykle/PID/frontier).

        Uszkodzone lub nieobsługiwane archiwum -> `load_cognitive_control_state` zwraca None
        (WARNING loguje Ring 2), więc start jest czysty — bez crasha i bez wyjątku.
        """
        if not self.base_dir:
            return
        snapshot = load_cognitive_control_state(self.base_dir)
        if snapshot is None:
            return
        if snapshot.regime_low is not None and snapshot.regime_high is not None:
            self._regime_thresholds = (float(snapshot.regime_low), float(snapshot.regime_high))
        self.sleep_cycles_completed = max(int(self.sleep_cycles_completed or 0), int(snapshot.sleep_cycles_completed or 0))
        self.last_sleep_ts = max(float(self.last_sleep_ts or 0.0), float(snapshot.last_sleep_ts or 0.0))
        self._loaded_control_snapshot = snapshot
        log_event(
            "engine",
            "INFO",
            "Restored cognitive control state: regime=(%s,%s) sleep_cycles=%d last_sleep_ts=%.3f frontier=%d",
            snapshot.regime_low,
            snapshot.regime_high,
            int(snapshot.sleep_cycles_completed or 0),
            float(snapshot.last_sleep_ts or 0.0),
            len(snapshot.open_frontier or ()),
        )

    def attach_prefetch_engine(self, prefetch_engine: Any) -> None:
        """Podpina PrefetchEngine i odtwarza w jego `ConformalPIDController` utrwalony stan adaptacyjny."""
        if prefetch_engine is None:
            return
        self._prefetch_engine = prefetch_engine
        snapshot = self._loaded_control_snapshot
        pid = prefetch_engine._conformal_pid
        if snapshot is None or snapshot.conformal_quantile is None or pid is None:
            return
        pid.quantile = float(snapshot.conformal_quantile)
        pid.steps = int(snapshot.conformal_steps or 0)
        pid._integral_err = float(snapshot.conformal_integral or 0.0)
        pid._prev_err = float(snapshot.conformal_prev_err or 0.0)
        prefetch_engine._last_conformal_quantile = float(pid.quantile)
        log_event(
            "engine", "INFO", "Restored conformal PID state into PrefetchEngine: quantile=%.4f steps=%d",
            pid.quantile, pid.steps,
        )

    def attach_active_sensing(self, active_sensing_engine: Any) -> None:
        """Podpina ActiveSensingEngine i odtwarza w nim utrwalone domenowe zapytania OED (self:* pomijane)."""
        if active_sensing_engine is None:
            return
        self._active_sensing_engine = active_sensing_engine
        snapshot = self._loaded_control_snapshot
        if snapshot is None or not snapshot.open_frontier:
            return
        restored = 0
        for entry in snapshot.open_frontier:
            envelope = _frontier_envelope_from_dict(entry)
            if envelope is None:
                continue
            if active_sensing_engine.open_inquiry(envelope) is not None:
                restored += 1
        if restored:
            log_event("engine", "INFO", "Restored %d domain epistemic inquiries into active-sensing frontier", restored)

    def _domain_frontier_payload(self) -> list[dict[str, Any]]:
        """Zbiera otwarte domenowe zapytania OED (pingi self:* są pomijane przy zapisie)."""
        sensing = self._active_sensing_engine or self.active_sensing
        if sensing is None:
            return []
        return [
            _frontier_entry_without_self_entities(entry)
            for entry in sensing.get_open_frontier()
            if _is_domain_frontier_entry(entry)
        ]

    def _build_cognitive_control_snapshot(self) -> CognitiveControlSnapshot:
        """Buduje wersjonowany snapshot sterowania z aktualnych pól (regime/cykle/PID z attachniętego prefetch/frontier)."""
        thresholds = self._regime_thresholds
        pe = self._prefetch_engine
        if pe is not None and callable(getattr(pe, "snapshot_conformal_pid", None)):
            c_q, c_steps, c_int, c_prev = pe.snapshot_conformal_pid()
        else:
            pid = pe._conformal_pid if pe is not None else None
            c_q = float(pid.quantile) if pid is not None else None
            c_steps = int(pid.steps or 0) if pid is not None else 0
            c_int = float(pid._integral_err or 0.0) if pid is not None else 0.0
            c_prev = float(pid._prev_err or 0.0) if pid is not None else 0.0
        return CognitiveControlSnapshot(
            regime_low=float(thresholds[0]) if thresholds is not None else None,
            regime_high=float(thresholds[1]) if thresholds is not None else None,
            sleep_cycles_completed=int(self.sleep_cycles_completed or 0),
            last_sleep_ts=float(self.last_sleep_ts or 0.0),
            conformal_quantile=c_q,
            conformal_steps=c_steps,
            conformal_integral=c_int,
            conformal_prev_err=c_prev,
            open_frontier=self._domain_frontier_payload(),
        )

    def persist_cognitive_control_state(self, base_dir: Path | str | None = None) -> bool:
        """Atomowy zapis `cognitive_control_state.zst` obok pozostałych checkpointów .zst (cieńka delegacja do Ring 2)."""
        target_dir = Path(base_dir) if base_dir is not None else self.base_dir
        if not target_dir:
            return False
        try:
            return bool(save_cognitive_control_state(target_dir, self._build_cognitive_control_snapshot()))
        except (OSError, ValueError, KeyError, TypeError) as persist_exc:
            log_event("engine", "WARNING", "cognitive control state persist failed: %s", persist_exc)
            return False

    def _schedule_l0_persist(self) -> None:
        """Asynchroniczny zrzut write-behind licznika L0-TTT do SQLite z koalescencją ciężkich checkpointów .zst."""
        kv = self.kv
        if kv is None or not hasattr(kv, "save_l0_step_counter"):
            return
        with self._l0_schedule_lock:
            if self._l0_future is not None and not self._l0_future.done():
                # R5-2 D2: zrzut w locie nie anuluje delta — po nim wymagany jest follow-up.
                self._l0_persist_dirty = True
                return
            if self._l0_executor is None:
                self._l0_executor = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="atlas-l0-persist")
            try:
                fut = self._l0_executor.submit(self._persist_l0_step_counter, True)

                def _on_l0_done(f: Any) -> None:
                    fail: str | None = None
                    try:
                        f.result()
                    except (RuntimeError, OSError, ValueError, KeyError) as err:
                        fail = f"{type(err).__name__}: {err}"
                        log_event("engine", "ERROR", "L0-TTT background persist failed: %s", fail)
                    with self._l0_schedule_lock:
                        follow_up = self._l0_persist_dirty
                        self._l0_persist_dirty = False
                    if fail is not None:
                        log_event("engine", "ERROR", "L0-TTT background persist failed: %s", fail)
                    if follow_up:
                        self._schedule_l0_persist()

                fut.add_done_callback(_on_l0_done)
                self._l0_future = fut
            except (RuntimeError, OSError, ValueError, KeyError) as sched_err:
                log_event("engine", "DEBUG", "L0-TTT persist scheduling error: %s", sched_err)

    def _persist_l0_step_counter(self, _from_bg: bool = False, _target_dir: Path | None = None) -> bool:
        """Zapisuje trwały licznik kroków oraz (periodycznie / na żądanie) pełny stan synaptyczny L0/L1 .zst + parquet."""
        kv = self.kv
        b_dir = Path(_target_dir) if _target_dir is not None else self.base_dir
        if not _from_bg:
            pending = self._l0_future
            if pending is not None and not pending.done():
                try:
                    pending.result(timeout=2.0)
                except (concurrent.futures.TimeoutError, RuntimeError, OSError, ValueError, KeyError) as drain_err:
                    log_event("engine", "DEBUG", "L0-TTT pending persist drain warning: %s", drain_err)
        ok = True
        with self._l0_persist_lock:
            try:
                steps = self.ttt.step_count
                energy = self.ttt.total_energy
                if kv is not None and hasattr(kv, "save_l0_step_counter"):
                    kv.save_l0_step_counter(int(steps), float(energy))
                    if not _from_bg:
                        with self._l0_schedule_lock:
                            self._l0_persist_dirty = False
                if b_dir and int(steps) - self._last_stiefel_milestone_step >= self.stiefel_milestone_steps:
                    adapt_stiefel_windowed(
                        self.vector_store,
                        target_dir=b_dir,
                        lr=0.015,
                        max_vectors=256,
                        latent_buffer=self.latent,
                    )
                    self._last_stiefel_milestone_step = int(steps)
                now_mono = time.monotonic()
                due_heavy = (
                    (not _from_bg)
                    or (int(steps) - self._last_heavy_persist_step >= self._l0_heavy_persist_every_steps)
                    or ((now_mono - self._last_heavy_persist_mono) >= self._l0_heavy_persist_interval_s)
                )
                if b_dir and due_heavy:
                    ok_ttt = self.ttt.persist_state(b_dir) if (self.ttt is not None and hasattr(self.ttt, "persist_state")) else True
                    ok_jepa = self.latent.persist_state(b_dir) if (self.latent is not None and hasattr(self.latent, "persist_state")) else True
                    if self.trajectory_buffer is not None and hasattr(self.trajectory_buffer, "sync_to_default_parquet"):
                        self.trajectory_buffer.sync_to_default_parquet(b_dir)
                    ok_stiefel = True
                    try:
                        ok_stiefel = get_stiefel_projector().save(Path(b_dir) / "stiefel_projector.zst")
                    except (OSError, RuntimeError, ValueError) as _st_err:
                        log_event("engine", "DEBUG", "Stiefel persist failed: %s", _st_err)
                        ok_stiefel = False
                    ok_cog = self.persist_cognitive_control_state(b_dir)
                    self._last_heavy_persist_step = int(steps)
                    self._last_heavy_persist_mono = now_mono
                    ok = bool(ok_ttt and ok_jepa and ok_stiefel and ok_cog)
            except (RuntimeError, OSError, ValueError, KeyError) as persist_exc:
                log_event("engine","DEBUG","L0-TTT counter persist failed: %s", persist_exc)
                ok = False
        return ok

    @classmethod
    def create_default(
        cls,
        db_path: str = ":memory:",
        vector_location: str = ":memory:",
        ladybug_path: str | None = None,
        ladybug_buffer_pool_size: int = LADYBUG_BUFFER_POOL_BYTES,
        vector_backend: Any = None,
        require_disk: bool = False,
    ) -> "HybridMemoryEngine":
        """Creates and wires the full HybridMemoryEngine cluster with storage, decay and write path."""
        if require_disk and (
            str(db_path) == ":memory:"
            or str(vector_location) == ":memory:"
            or (ladybug_path or ":memory:") == ":memory:"
        ):
            raise InvariantViolation(
                module="atlas_memory.cognition.engine",
                name="volatile_db_path_in_production",
                observed=1,
                expected=0,
                hint=(
                    'require_disk=True zabrania ulotnych ":memory:"; '
                    "przekaż ścieżkę dyskową (atlas_dir/atlas.db)"
                ),
            )
        if vector_backend is None:
            vb = load_vector_backend()
            try:
                enc = build_encoder(vb)
            except (RuntimeError, OSError, ValueError, KeyError) as exc:
                log_event("engine", "DEBUG", "build_encoder skipped in create_default: %s", exc)
                enc = None
            v_store = USearchVectorStore(
                collection_name=vb.collection,
                location=vector_location,
                dimension=vb.dimension,
                encoder=enc,
            )
        else:
            v_store = USearchVectorStore(
                collection_name=vector_backend.collection,
                location=vector_location,
                dimension=vector_backend.dimension,
                encoder=build_encoder(vector_backend),
            )

        cfg = get_config()
        g_store = LadybugGraphStore(db_path=ladybug_path or ":memory:", buffer_pool_size_bytes=ladybug_buffer_pool_size)
        k_store = VerifiedKVStore(db_path=db_path)
        latent = JEPALatentBuffer()
        ttt = TTTLayer(
            input_dim=latent.state_dim,
            learning_rate=cfg.ttt_lr,
            weight_decay=cfg.ttt_weight_decay,
        )
        traj_buf = ArrowTrajectoryBuffer(state_dim=latent.state_dim)
        canon = EntityCanonicalizer()
        decay = SalienceDecayEngine(active_sensing_engine=get_active_sensing_engine())
        auditor = MemoryAuditor(g_store, k_store, v_store, decay_engine=decay)

        return cls(
            vector_store=v_store,
            graph_client=g_store,
            kv_store=k_store,
            ttt_layer=ttt,
            latent_buffer=latent,
            trajectory_buffer=traj_buf,
            auditor=auditor,
            canonicalizer=canon,
            decay_engine=decay,
        )

    async def recall(self, query: str, active_entities: list[str]) -> dict[str, list[str] | float | dict[str, int | float | list[float]] | list[dict[str, str | float | int | bool | None]] | dict[str, str | float | int | bool | None]]:
        """Executes parallel multi-channel recall across vector, graph, and state variable layers."""
        start_t = time.perf_counter()
        canon_entities = self.canonicalizer.canonicalize_list(active_entities)

        async with asyncio.TaskGroup() as tg:
            t_vector = tg.create_task(self._fetch_vectors(query))
            t_graph = tg.create_task(self._fetch_graph_relations(canon_entities))
            t_state = tg.create_task(self._fetch_state_vars(canon_entities))

        latency_ms = (time.perf_counter() - start_t) * 1000.0

        cs = self.latent.current_state
        return {
            "semantic_context": t_vector.result(),
            "graph_topology": t_graph.result(),
            "verified_state": t_state.result(),
            "canonical_entities": canon_entities,
            "retrieval_latency_ms": latency_ms,
            "latent_state": {
                "step_index": int(cs.step_index),
                "dimension": int(cs.dimension),
                "vector": [float(x) for x in cs.vector],
                "energy_score": float(cs.energy_score),
                "f_hier_nats": float(cs.f_hier_nats),
            },
            "effective_rank": float(self.latent.effective_rank()),
        }

    async def commit_observation(self, record: MemoryRecord) -> None:
        """Asynchroniczny commit obserwacji przez EpistemicWritePath oraz kolejkę audytora."""
        if not record.canonical_entity_id:
            record.canonical_entity_id = self.canonicalizer.canonicalize(record.subject)

        if record.is_state_variable and not state_variable_authority(record):
            log_event(
                "engine",
                "INFO",
                "commit_observation: unpromoted shadow record demoted to plain fact: key=%s",
                record.canonical_entity_id or record.subject,
            )
            record.is_state_variable = False
            record.metadata = dict(record.metadata or {})
            record.metadata.setdefault("shadow_promotion", SHADOW_PROMOTION_PENDING)

        if self.ttt is not None:
            try:
                t_dim = self.ttt.input_dim
                ttt_vec = self._real_observation_vector(
                    record if record.vector is not None else f"{record.subject} {record.predicate} {record.object}",
                    dim=t_dim,
                )
                ttt_obj = self.ttt
                ttt_obj.adapt_step(ttt_vec)
                ttt_pulse = getattr(ttt_obj, "last_pulse_metrics", None)
                if ttt_pulse and (int(ttt_obj.step_count or 0) % 25 == 0):
                    get_telemetry_sink().log_cognitive_pulse("l0_dynamic.ttt", dict(ttt_pulse))
                self._schedule_l0_persist()
            except (RuntimeError, OSError, ValueError, KeyError, TypeError) as ttt_err:
                log_event("engine", "DEBUG", "Closed-loop TTT adapt_step on commit_observation error: %s", ttt_err)

        if self.latent is not None and hasattr(self.latent, "adapt_transition"):
            try:
                prev_st = self.latent.current_state
                obs_vec = self._real_observation_vector(
                    record if record.vector is not None else f"{record.subject} {record.predicate} {record.object}",
                    dim=self.latent.state_dim,
                )
                act_params = {"subject": str(record.subject), "object": str(record.object)}
                act = ActionPlan(name=str(record.predicate), parameters=act_params)
                self.latent.adapt_transition(prev_st, act, obs_vec)
                self.compute_free_energy()
            except (RuntimeError, OSError, ValueError, KeyError) as jepa_err:
                log_event("engine", "DEBUG", "Closed-loop JEPA adapt_transition on commit_observation error: %s", jepa_err)

        if self.write_path is not None:
            var_key = (
                record.effective_subject
                if record.is_state_variable
                else (record.triple_key if hasattr(record, "triple_key") else f"{record.effective_subject}:{record.predicate}")
            )
            metadata = dict(record.metadata or {})
            metadata.setdefault("confidence", record.confidence)
            metadata.setdefault("source_type", getattr(record.source_type, "value", str(record.source_type)))
            metadata.setdefault("predicate", record.predicate)
            metadata.setdefault("subject", record.effective_subject)
            metadata.setdefault("is_state_variable", record.is_state_variable)
            # C5-T2 (V353-C1): source_session_id must reach EVERY write channel.
            # Earlier it died here: metadata carried no session_id and write_async
            # received no session_id kwarg, so the fact leaked across sessions in
            # gather_candidates (KV/vector both resolve the session from metadata).
            src_session = str(getattr(record, "source_session_id", None) or "").strip() or None
            if src_session is not None:
                metadata.setdefault("session_id", src_session)
                if record.metadata is None:
                    record.metadata = {}
                record.metadata.setdefault("session_id", src_session)
            try:
                await self.write_path.write_command_async(
                    WriteCommand(
                        key=var_key,
                        value=record.object,
                        confidence=float(record.confidence if record.confidence is not None else 1.0),
                        metadata=metadata,
                        source_type=getattr(record.source_type, "value", str(record.source_type)),
                        reason="commit_observation",
                        session_id=str(src_session or ""),
                        vector_record=record,
                    )
                )
            except (RuntimeError, OSError, ValueError, KeyError) as exc:
                log_event("engine", "DEBUG", "WritePath commit_observation failed: %s", exc)

    def process_active_sensing(
        self,
        action: ActionPlan,
        observed_vector: Any,
        lr: float = 0.01,
    ) -> float:
        """Domyka pętlę uczenia modelu świata JEPA na zaobserwowanym stanie środowiska."""
        if self.latent is None or not hasattr(self.latent, "adapt_transition"):
            return 0.0
        prev_st = self.latent.current_state
        return self.latent.adapt_transition(prev_st, action, observed_vector, lr=lr)

    def record_mental_transition(self, action: ActionPlan, session_id: str = "default") -> PredictedTransition:
        """Wykonuje krok myślowy JEPA (Numba) i rejestruje go w buforze Arr"""
        h_action = None
        should_schedule_persist = False
        if self.ttt is not None:
            try:
                target_dim = self.ttt.input_dim
                vec = self._real_observation_vector(action, dim=target_dim)
                if len(vec) != target_dim:
                    # TTT input is a latent coordinate: project, never pad-decimate
                    # (a silent [:target_dim] cut would fabricate coordinates).
                    if len(vec) < target_dim:
                        vec = list(vec) + [0.0] * (target_dim - len(vec))
                    else:
                        vec = [float(x) for x in project_vector_orthonormal(vec, target_dim=target_dim)]
                if hasattr(self.ttt, "adapt_step"):
                    if self._epistemic_regime == "CRITICAL_PLASTICITY":
                        self.trigger_micro_consolidation()
                    ttt_obj = self.ttt
                    ttt_obj.adapt_step(vec)
                    ttt_pulse = getattr(ttt_obj, "last_pulse_metrics", None)
                    if ttt_pulse and (int(ttt_obj.step_count or 0) % 25 == 0):
                        get_telemetry_sink().log_cognitive_pulse("l0_dynamic.ttt", dict(ttt_pulse))
                    should_schedule_persist = True
                if hasattr(self.ttt, "forward"):
                    h_action = self.ttt.forward(vec)
            except (RuntimeError, OSError, ValueError, KeyError) as exc:
                log_event("engine","DEBUG","TTT online adaptation error in record_mental_transition: %s", exc)

        lat_obj = self.latent
        prev_st = lat_obj.current_state
        transition = lat_obj.step(action, action_latent=h_action)
        jepa_pulse = getattr(lat_obj, "last_pulse_metrics", None)
        if jepa_pulse:
            get_telemetry_sink().log_cognitive_pulse("l1_working.jepa", dict(jepa_pulse))
        obs_proj = getattr(action, "latent_projection", None)
        if obs_proj is not None and len(obs_proj) >= int(self.latent.state_dim or 32):
            s_dim = int(self.latent.state_dim or 32)
            obs_u, obs_deg = spherical_normalize(project_vector_orthonormal(obs_proj, target_dim=s_dim), strict=False)
            if not obs_deg and float(np.linalg.norm(obs_u)) > 1e-6:
                self.latent.adapt_transition(prev_st, action, obs_u, action_latent=h_action)
        self.trajectory_buffer.append_transition(transition, session_id=session_id)
        if should_schedule_persist:
            self._schedule_l0_persist()
        self.compute_free_energy()
        return transition

    def trigger_micro_consolidation(self) -> dict[str, str | bool | int]:
        """V200 (Stage 3): Automatyczne wyzwalanie mikro-konsolidacji snu i wyżarzania MALA w stanie CRITICAL_PLASTICITY."""
        result: dict[str, Any] = {"status": "skipped", "regime": "CRITICAL_PLASTICITY"}
        now = time.monotonic()
        if now - self._last_micro_consolidation_t < 5.0:
            return result
        self._last_micro_consolidation_t = now
        # C3-T1: brak odwołań do nieistniejących metod auditora; uczciwie sygnalizujemy asynchroniczny sen.
        self.sleep_recommended = True
        log_event("engine", "INFO", "Micro-consolidation: CRITICAL_PLASTICITY -> recommended_async_sleep")
        result = {
            "status": "recommended_async_sleep",
            "regime": "CRITICAL_PLASTICITY",
            "sleep_recommended": True,
            "sleep_cycles_completed": int(self.sleep_cycles_completed),
        }
        return result

    def _real_observation_vector(self, action: Any, dim: int | None = None) -> list[float]:
        """V84 & V183 & V225 (O3): semantyczny wektor cech akcji (projekcja leksykalno-ortonormalna <0.05ms bez redundancji ONNX)."""
        out_dim = int(dim or self.latent.state_dim or 32)
        is_action_plan = False

        # 0. C3-T1: realny embedding rekordu (ONNX/USearch) ma pierwszeństwo nad protezą tekstową.
        rec_vec = getattr(action, "vector", None)
        if rec_vec is not None:
            try:
                if len(rec_vec) >= out_dim:
                    arr = project_vector_orthonormal(rec_vec, target_dim=out_dim)
                    return [float(v) for v in arr]
            except (TypeError, ValueError, RuntimeError) as vec_err:
                log_event("engine", "DEBUG", "record.vector projection rejected: %s", vec_err)

        # 1. Sprawdzenie, czy wektor rekordu został już wcześniej policzony i przekazany w akcji (O3)
        if hasattr(action, "latent_projection") and action.latent_projection is not None:
            if len(action.latent_projection) >= out_dim:
                arr = project_vector_orthonormal(action.latent_projection, target_dim=out_dim)
                return [float(v) for v in arr]

        if hasattr(action, "parameters") and action.parameters:
            lp = action.parameters.get("latent_projection")
            if lp is not None and len(lp) >= out_dim:
                arr = project_vector_orthonormal(lp, target_dim=out_dim)
                return [float(v) for v in arr]

        if isinstance(action, str):
            action_text = action
        elif hasattr(action, "name"):
            action_text = f"action: {action.name} parameters: {native_json.dumps_sorted_str(getattr(action, 'parameters', {}) or {}, default=str)}"
            is_action_plan = True
        elif hasattr(action, "items"):
            action_text = native_json.dumps_sorted_str(action, default=str)
        else:
            action_text = str(action)

        # 2. V315: Continuous multi-frequency Fourier basis dispersion on S^{d-1} (eliminates discrete bucket lattice)
        if is_action_plan and getattr(action, "action_encoding", None) is None:
            action.action_encoding = "term_projection"
        vec = np.zeros(out_dim, dtype=np.float64)
        coords = np.arange(out_dim, dtype=np.float64)
        tokens = re.findall(r"\w+", action_text.lower())
        two_pi_over_d = (2.0 * math.pi) / float(max(1, out_dim))
        for idx, token in enumerate(tokens):
            t_bytes = token.encode("utf-8")
            h1 = int.from_bytes(hashlib.sha256(t_bytes).digest()[:8], "little")
            freq = CANONICAL_CONSTANTS.quarter_weight + float(h1 % 10000) / 2500.0
            phase = float((h1 >> 16) % 628318) / 100000.0
            weight = 1.0 / (1.0 + 0.05 * float(idx))
            vec += weight * np.cos(coords * freq * two_pi_over_d + phase)

        norm = float(np.linalg.norm(vec))
        if norm > 1e-9:
            vec /= norm
        else:
            vec.fill(1.0 / np.sqrt(out_dim))
        return [float(v) for v in vec]

    async def _fetch_vectors(self, query: str) -> list[dict[str, Any]]:
        return await self.vector_store.search(query, top_k=5)

    async def _fetch_graph_relations(self, entities: list[str]) -> dict[str, Any]:
        return await self.graph.get_subgraph_relations(entities, max_depth=2)

    async def _fetch_state_vars(self, entities: list[str]) -> dict[str, Any]:
        return await self.kv.get_states(entities)

    def start_worker(self) -> asyncio.Task:
        """Kompatybilność wsteczna: w V153 zapis jest bezpośredni przez EpistemicWritePath."""
        async def _noop_worker():
            try:
                while True:
                    await asyncio.sleep(3600)
            except asyncio.CancelledError as exc:
                # V159 [REPORTED SWALLOW][hot-path] CancelledError on compatibility noop worker =
                # deliberate asyncio teardown, not an error (normal shutdown decision).
                log_event("engine", "DEBUG",
                          "[SWALLOW:noop-worker-cancelled] %r", exc,
                          fields={"subsystem": "engine", "phase": "worker_teardown",
                                  "error_type": type(exc).__name__, "error_repr": repr(exc)[:200],
                                  "swallow_decision": "recoverable_deliberate_cancellation"})

        if self._worker_task is None or self._worker_task.done():
            self._worker_task = asyncio.create_task(_noop_worker())
        return self._worker_task

    async def stop_worker(self) -> None:
        """Kompatybilność wsteczna: zatrzymanie workera."""
        if self._worker_task is not None and not self._worker_task.done():
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError as exc:
                # V159 [REPORTED SWALLOW][hot-path] cancel + await = deliberate stop path.
                log_event("engine", "DEBUG",
                          "[SWALLOW:worker-task-cancelled-on-stop] %r", exc,
                          fields={"subsystem": "engine", "phase": "worker_stop",
                                  "error_type": type(exc).__name__, "error_repr": repr(exc)[:200],
                                  "swallow_decision": "recoverable_deliberate_cancellation"})
            self._worker_task = None
        self._persist_l0_step_counter()

    async def process_all_pending(self) -> None:
        """Kompatybilność wsteczna: utrwala stan L0 i zaległe operacje."""
        self._persist_l0_step_counter()

    def checkpoint(self, base_dir: Path | str | None = None) -> bool:
        """Utrwala monotoniczny stan licznika kroków L0-TTT w SQLite oraz pełny stan synaptyczny L0/L1."""
        fut = self._l0_future
        if fut is not None and not fut.done():
            try:
                fut.result(timeout=1.0)
            except (RuntimeError, OSError, ValueError, KeyError) as exc:
                log_event("engine", "DEBUG", "checkpoint l0 future drain note: %s", exc)
        target_dir = Path(base_dir) if base_dir else self.base_dir
        # C3-T1: jedna ścieżka zapisu — _persist_l0_step_counter zapisuje ttt/latent/stiefel dokładnie raz.
        return bool(self._persist_l0_step_counter(_target_dir=target_dir))

    def __del__(self) -> None:
        ex = vars(self).get("_l0_executor")
        if ex is not None:
            try:
                ex.shutdown(wait=False)
            except (RuntimeError, OSError, ValueError, KeyError) as exc:
                log_event("engine", "DEBUG", "__del__ l0_executor shutdown note: %s", exc)

