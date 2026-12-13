"""Ring 0 (spec): Single Source of Truth for Canonical ATLAS Substrate Constants.

Centralizes all mathematical thresholds, temperatures, damping weights, time units,
operational caps, key protection prefixes, and closed-loop telemetry signal ownership.
Must remain 1:1 synchronized with `src/atlas_memory/math/cpp23/atlas_constants.hpp`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Final


@dataclass(frozen=True, slots=True)
class _CanonicalMathConstants:
    """Immutable canonical registry with explicit physical units and valid domain bounds."""

    ttt_spectral_radius_cap: float = 0.95       # dimensionless spectral operator norm bound in (0, 1)
    tau_lex: float = 0.25                       # BM25 temperature scale
    tau_dense: float = 0.08                     # dense cosine temperature scale
    tau_graph: float = 0.15                     # PPR graph diffusion temperature scale
    resonance_floor: float = 0.12               # minimum dense resonance gate
    winner_resonance_cosine: float = 0.15       # top-winner cosine promotion threshold in [-1, 1]
    platt_mu: float = 0.14                      # Platt sigmoid midpoint (cosine units)
    platt_beta: float = 14.0                    # Platt sigmoid slope (dimensionless)
    platt_zero_floor: float = 0.06              # dead-zone cosine floor
    platt_hinge: float = 0.12                   # Hermite smoothstep hinge cosine
    salience_decay_per_day: float = 0.035       # 1 / day Exponential salience decay rate
    seconds_per_day: float = 86400.0            # seconds per day
    salience_decay_per_second: float = 0.035 / 86400.0  # 1 / second
    structural_default_threshold: float = 0.50  # gate probability in [0, 1]
    homeo_band_min: float = 0.36                # homeostasis threshold floor in [0, 1]
    homeo_band_max: float = 0.45                # homeostasis threshold ceiling in [0, 1]
    initial_free_energy_nats: float = 0.005     # initial variational free energy in nats (>= 0)
    cpof_damping_floor: float = 0.15            # minimum CPoF multiplicative damping weight in (0, 1]
    cpof_damping_slope: float = 0.75            # linear CPoF risk slope in [0, 1]
    fptas_eps: float = 0.05                     # Ibarra-Kim knapsack approximation epsilon in (0, 1)
    unit_sphere_norm_tol: float = 1e-6          # L2 norm tolerance on S^{d-1}
    numerical_eps: float = 1e-12                # floating-point division / log guard on manifolds
    vicreg_eps: float = 1e-4                    # variance smoothing floor in VICReg covariance/std
    quarter_weight: float = 0.25                # barycentric / uniform 4-channel weight (1/4)
    epistemic_gain_trigger: float = 0.35        # epistemic info-gain / lemma-rescue floor
    similarity_weight_default: float = 0.40     # default similarity rank weight in [0, 1]
    importance_pin_threshold: float = 0.95      # high-importance salience retention floor
    lemma_coverage_floor: float = 0.25          # retrieval pool / gate lemma coverage floor


CANONICAL_CONSTANTS: Final[_CanonicalMathConstants] = _CanonicalMathConstants()

# ==============================================================================
# Thresholds & Mathematical Boundaries (actively imported across hot paths)
# ==============================================================================
TTT_SPECTRAL_RADIUS_CAP: Final[float] = CANONICAL_CONSTANTS.ttt_spectral_radius_cap

TAU_LEX: Final[float] = CANONICAL_CONSTANTS.tau_lex
TAU_DENSE: Final[float] = CANONICAL_CONSTANTS.tau_dense
TAU_GRAPH: Final[float] = CANONICAL_CONSTANTS.tau_graph
RESONANCE_FLOOR: Final[float] = CANONICAL_CONSTANTS.resonance_floor
PLATT_MU: Final[float] = CANONICAL_CONSTANTS.platt_mu
PLATT_BETA: Final[float] = CANONICAL_CONSTANTS.platt_beta
PLATT_ZERO_FLOOR: Final[float] = CANONICAL_CONSTANTS.platt_zero_floor
PLATT_HINGE: Final[float] = CANONICAL_CONSTANTS.platt_hinge

STRUCTURAL_DEFAULT_THRESHOLD: Final[float] = CANONICAL_CONSTANTS.structural_default_threshold
HOMEO_BAND_MIN: Final[float] = CANONICAL_CONSTANTS.homeo_band_min
HOMEO_BAND_MAX: Final[float] = CANONICAL_CONSTANTS.homeo_band_max
INITIAL_FREE_ENERGY_NATS: Final[float] = CANONICAL_CONSTANTS.initial_free_energy_nats

UNIT_SPHERE_NORM_TOL: Final[float] = CANONICAL_CONSTANTS.unit_sphere_norm_tol

SOP_PRUNE_POSTERIOR_THRESHOLD: Final[float] = CANONICAL_CONSTANTS.epistemic_gain_trigger
SOP_PRUNE_MIN_TRIALS: Final[int] = 3
SOP_BETA_PRIOR_ALPHA: Final[float] = 2.0
SOP_BETA_PRIOR_BETA: Final[float] = 1.0

MAX_EDGES_PER_WRITE: Final[int] = 12

# Single source of truth for internal/control-plane key blocklist across retrieval & write gates
INTERNAL_KEY_BLOCKLIST: Final[tuple[str, ...]] = (
    "atlas:",
    "module:",
    "control:",
    "system:",
    "test:",
    "bench:",
    "probe:",
    "saga:",
    "sense:temp:",
    "_",
)

# Canonical single source of truth for persistent working-buffer & deletion-protected prefixes
PERSISTENT_KEY_PREFIXES: tuple[str, ...] = (
    "fact:",
    "rule:",
    "preference:",
    "constraint:",
    "config:",
    "system:",
    "user:",
    "hermes:",
    "prompt-",
    "mnemosyne:",
)

DELETE_PROTECTED_PREFIXES: tuple[str, ...] = (
    "hermes:",
    "fact:",
    "prompt-",
    "mnemosyne:",
    "rule:",
    "preference:",
    "constraint:",
    "config:",
    "sop:",
    "axiom:",
    "concept:",
)

TEST_BYPASS_PREFIXES: tuple[str, ...] = (
    "config:test_",
    "fact:test_",
    "rule:test_",
    "probe:",
    "session_tmp:",
)

# ==============================================================================
# Closed-Loop Signal Ownership (enforced by telemetry.ring._validate_telemetry_schema_ownership)
# ==============================================================================
CONTROL_SIGNAL_CONSUMERS: Final[dict[str, tuple[str, ...]]] = {
    "ttt_step": ("substrate.kv_wal.batch_flag_stale_derivations", "cognition.sleep_pipeline"),
    "ttt_step_energy": ("math.dynamics.TTTLayer", "cognition.engine.HybridMemoryEngine"),
    "jepa_energy": ("cognition.engine.HybridMemoryEngine", "cognition.read_pipeline"),
    "jepa_energy_cosine_dist": ("cognition.engine.HybridMemoryEngine", "cognition.read_pipeline"),
    "jepa_divergence": ("cognition.read_pipeline.evaluate_gate", "math.optimization.fuse_soa"),
    "f_hier_nats": ("math.dynamics.JEPALatentBuffer", "cognition.engine.HybridMemoryEngine"),
    "vicreg_loss": ("math.dynamics.JEPALatentBuffer.adapt_step",),
    "effective_rank": ("math.dynamics.JEPALatentBuffer.compute_effective_rank",),
    "free_energy_F": ("cognition.read_pipeline", "runtime.rpc_handlers", "math.inference.LatentMCTSPlanner"),
    "free_energy_nats": ("cognition.read_pipeline", "runtime.rpc_handlers", "math.inference.LatentMCTSPlanner"),
    "cpof_count": ("runtime.rpc_handlers", "substrate.write_path"),
    "cpof_severity": ("math.optimization", "cognition.render", "math.inference.LatentMCTSPlanner"),
    "cpof_severity_prob": ("math.optimization", "cognition.render", "math.inference.LatentMCTSPlanner"),
    "stiefel_ortho_err": ("math.manifolds.StiefelManifoldProjector",),
    "hierarchy_coherence_l0_l1": ("math.dynamics.JEPALatentBuffer.anchor_l0_to_l1",),
    "hierarchy_coherence_l1_l2": ("math.dynamics.JEPALatentBuffer.sleep_anchor",),
    "u_alea_nats": ("cognition.read_pipeline", "math.inference.LatentMCTSPlanner"),
    "u_epist_nats": ("cognition.read_pipeline", "math.inference.LatentMCTSPlanner", "runtime.daemon"),
    "u_contra_nats": ("cognition.read_pipeline", "math.inference.LatentMCTSPlanner", "runtime.daemon"),
}

OBSERVATIONAL_TELEMETRY_FIELDS: Final[frozenset[str]] = frozenset({
    "ttt_lifetime_energy",
    "hopfield_energy",
    "query_novelty_cosine_dist",
    "cpof_total_cumulative",
    "cpof_cycle_count",
    "stiefel_evr_gain",
    "tau0_delta",
    "tau1_delta",
    "tau2_delta",
    "tau0_norm",
    "tau1_norm",
    "tau2_norm",
    "tau0_sphere_norm",
    "tau1_sphere_norm",
    "tau2_sphere_norm",
    "tau0_barycentric_chord_norm",
    "tau1_barycentric_chord_norm",
    "tau2_barycentric_chord_norm",
})

# ==============================================================================
# Timeouts, TTL & Budgets
# ==============================================================================
SECONDS_PER_DAY: Final[float] = CANONICAL_CONSTANTS.seconds_per_day
SALIENCE_DECAY_PER_DAY: Final[float] = CANONICAL_CONSTANTS.salience_decay_per_day
GRAPH_STATS_CACHE_TTL_SECONDS: Final[float] = 2.0

# ==============================================================================
# Frame & Payload Boundaries
# ==============================================================================
MAX_QUERY_CHARS: Final[int] = 8192  # 8 KB character limit for query text
MAX_QUERY_PAYLOAD_BYTES: Final[int] = 64 * 1024  # 64 KB max query payload
MAX_UDS_FRAME_CEILING_BYTES: Final[int] = 16 * 1024 * 1024  # 16 MB protocol ceiling
MAX_RPC_FRAME_BYTES: Final[int] = MAX_UDS_FRAME_CEILING_BYTES
MAX_RPC_PAYLOAD_BYTES: Final[int] = MAX_UDS_FRAME_CEILING_BYTES

# ==============================================================================
# V346: Epistemic Provenance & Beta-Conjugate Source Trust Constants
# ==============================================================================
SOURCE_TRUST_PRIOR_ALPHA: Final[float] = 2.0
SOURCE_TRUST_PRIOR_BETA: Final[float] = 2.0
SOURCE_TRUST_CORROB_WEIGHT: Final[float] = 1.0
SOURCE_TRUST_FALSIFY_WEIGHT: Final[float] = 2.0
SOURCE_TRUST_LOGIT_EPS: Final[float] = 1e-6
PROVENANCE_STATUSES: Final[tuple[str, ...]] = (
    "SOURCE_CLAIM",
    "CORROBORATED_FACT",
    "DISPUTED_CLAIM",
    "FALSIFIED",
)
CONTROL_PLANE_PREFIXES: Final[tuple[str, ...]] = (
    "atlas:",
    "watermark:",
    "checkpoint:",
    "txn:",
    "l0_step:",
    "jepa:",
    "sense:temp:",
    "sense:hazard:",
)

# ==============================================================================
# V350-PACK2: Epistemic Regime Dwell, VoC Scaling & L4 Hallucination Guard Constants
# ==============================================================================
REGIME_COLD_IDLE: Final[str] = "COLD_IDLE"
REGIME_MIN_DWELL_SECONDS: Final[float] = 1.0
EPISTEMIC_REGIME_IDS: Final[dict[str, int]] = {
    "CRYSTALLIZED": 0,
    "EXPLORING": 1,
    "CRITICAL_PLASTICITY": 2,
    "COLD_IDLE": 3,
}

VOC_U_MIN_NATS: Final[float] = 0.85
VOC_CONTRA_WEIGHT: Final[float] = 1.50
VOC_SIMS_FLOOR: Final[int] = 16
VOC_SIMS_CEIL: Final[int] = 256

NREM_MAX_CANDIDATES_PER_CYCLE: Final[int] = 256
NOTEARS_MAX_SAMPLES_WINDOW: Final[int] = 256

EPISTEMIC_ABSTAIN_THRESHOLD_NATS: Final[float] = 1.20
CONTRADICTION_ESCALATE_FLOOR_NATS: Final[float] = 1e-6

ADWIN_TTT_LR_BOOST: Final[float] = 1.5
ADWIN_TTT_BOOST_STEPS: Final[int] = 12
