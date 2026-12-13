"""Fala 2 M2: latent vectors go through the Stiefel projector, never through ``[:32]``.

Owned surface under test: ``math/mcts.py`` and ``substrate/vector_index.py``.
Zero mocks: real ``JEPALatentBuffer``, real ``USearchVectorStore``, real
``StiefelManifoldProjector``; the Qdrant client is a hand-built typed stub because
the wire boundary is the object of the test.
"""
from __future__ import annotations

import asyncio
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from atlas_memory.math.dynamics import JEPALatentBuffer
from atlas_memory.math.manifolds import DeterministicFallbackEncoder, project_vector_orthonormal
from atlas_memory.math.mcts import LatentMCTSPlanner
from atlas_memory.spec.models import LatentState, PredictedTransition
from atlas_memory.substrate.vector_index import USearchVectorStore

_REPO_ROOT = Path(__file__).resolve().parents[1]
_MCTS_SRC = _REPO_ROOT / "src" / "atlas_memory" / "math" / "mcts.py"
_VECTOR_SRC = _REPO_ROOT / "src" / "atlas_memory" / "substrate" / "vector_index.py"

WIDE_DIM = 512
#: A vector that lives entirely OUTSIDE the first 32 coordinates. A truncating
#: implementation sees the zero vector; the Stiefel projector sees the signal.
TAIL_ONLY_SEED = 20261213


def _tail_only_vector(dim: int = WIDE_DIM, *, seed: int = TAIL_ONLY_SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vec = np.zeros(dim, dtype=np.float64)
    vec[32:] = rng.standard_normal(dim - 32)
    return vec


def _fallback_planner() -> LatentMCTSPlanner:
    """Planner over a real JEPA buffer with a deterministic (offline) encoder."""
    buf = JEPALatentBuffer(state_dim=32, action_dim=16, seed=99)
    buf.encoder = DeterministicFallbackEncoder(dimension=WIDE_DIM)
    return LatentMCTSPlanner(latent_buffer=buf)


# --------------------------------------------------------------------------
# T1 -- compute_step_free_energy must be dimension-safe, not truncation-safe
# --------------------------------------------------------------------------


def test_m2_t1_step_free_energy_projects_instead_of_truncating() -> None:
    planner = _fallback_planner()
    state = _tail_only_vector()
    goal = _tail_only_vector(seed=4242)

    truncated = planner.compute_step_free_energy(state, goal, action_hazard=0.10, action_epistemic=0.05)
    projected = planner.compute_step_free_energy(
        project_vector_orthonormal(state, target_dim=32),
        project_vector_orthonormal(goal, target_dim=32),
        action_hazard=0.10,
        action_epistemic=0.05,
    )

    # A first-32-coordinates cut erases the whole state: the degenerate sentinel
    # (pragmatic_risk = 0.5) is what the caller silently gets today.
    assert truncated["pragmatic_risk"] != pytest.approx(0.5, abs=1e-9), (
        "wide latent state collapsed to the degenerate 0.5 sentinel: dimensions past "
        "coordinate 32 were dropped instead of projected onto the Stiefel frame"
    )
    assert truncated == pytest.approx(projected, rel=1e-6, abs=1e-9), (
        f"free energy of a wide state must equal the free energy of its Stiefel projection; "
        f"got {truncated} vs {projected}"
    )


def test_m2_t1b_native_32d_state_is_unchanged_by_the_projection() -> None:
    """Regression guard: the projector is the identity direction on St(32, 32)."""
    planner = _fallback_planner()
    rng = np.random.default_rng(7)
    state = rng.standard_normal(32)
    goal = rng.standard_normal(32)
    direct = planner.compute_step_free_energy(state, goal, action_hazard=0.05, action_epistemic=0.02)
    wide = planner.compute_step_free_energy(
        project_vector_orthonormal(state, target_dim=32),
        project_vector_orthonormal(goal, target_dim=32),
        action_hazard=0.05,
        action_epistemic=0.02,
    )
    assert direct == pytest.approx(wide, rel=1e-6, abs=1e-9)


# --------------------------------------------------------------------------
# T2 -- plan(): the s0 / c_star seams project, they do not decimate
# --------------------------------------------------------------------------


@dataclass
class _SeamState:
    vector: np.ndarray
    step_index: int = 0


class _SeamProbeBuffer:
    """Hand-built JEPA-shaped probe: exposes the surface plan() consumes and records it.

    Not a mock framework: it is a real object with real float64 matrices (copied from a
    real ``JEPALatentBuffer``) so the C++23 search runs on genuine numbers; the only
    extra behaviour is capturing the vectors the planner hands across the seam.
    """

    def __init__(self, wide_s0: np.ndarray, wide_history: list[np.ndarray]) -> None:
        real = JEPALatentBuffer(state_dim=32, action_dim=16, seed=99)
        self.state_dim = 32
        self.action_dim = 16
        self.encoder = DeterministicFallbackEncoder(dimension=WIDE_DIM)
        self.w_s = real.w_s.copy()
        self.w_a = real.w_a.copy()
        self.bias = real.bias.copy()
        self.w_val = real.w_val.copy()
        self.current_state = _SeamState(vector=np.asarray(wide_s0, dtype=np.float64))
        self._s2_state = _SeamState(vector=np.ones(32, dtype=np.float64) / np.sqrt(32.0))
        self.history = [_SeamState(vector=np.asarray(v, dtype=np.float64)) for v in wide_history]
        self.received_states: list[np.ndarray] = []
        self._real = real

    def encode_action(self, action: Any) -> np.ndarray:
        return self._real.encode_action(action)

    def predict_transition(self, current_state: LatentState, action: Any, action_latent: Any = None,
                           speculative: bool = False) -> Any:
        self.received_states.append(np.asarray(current_state.vector, dtype=np.float64).reshape(-1))
        unit = np.ones(32, dtype=np.float64) / np.sqrt(32.0)
        return PredictedTransition(
            previous_state=current_state,
            action=action,
            predicted_state=LatentState(vector=[float(x) for x in unit], dimension=32, step_index=0),
            uncertainty=0.0,
        )

    def rollout_states(self, z_0: Any = None, action_seq: Sequence[Any] = ()) -> list[np.ndarray]:
        base = np.asarray(z_0, dtype=np.float64).reshape(-1)
        return [base for _ in range(max(1, len(list(action_seq))))]


@pytest.mark.requires_encoder
def test_m2_t2_plan_projects_wide_state_and_goal_across_the_seam() -> None:
    wide_s0 = _tail_only_vector()
    wide_history = [_tail_only_vector(seed=11), _tail_only_vector(seed=22)]
    expected_s0 = project_vector_orthonormal(wide_s0, target_dim=32)

    buf = _SeamProbeBuffer(wide_s0, wide_history)
    planner = LatentMCTSPlanner(latent_buffer=buf)
    plan_wide = planner.plan(
        entity="ServiceA",
        action="inspect_logs",
        depth=2,
        n_sims=16,
        goal=None,
        preselected_candidates=["rollback_deploy", "inspect_logs", "restart_worker"],
        emit_pulse=False,
    )
    assert buf.received_states, "planner never crossed the JEPA transition seam"
    fed = buf.received_states[0]
    assert fed.size == 32
    assert fed == pytest.approx(expected_s0 / np.linalg.norm(expected_s0), rel=1e-6, abs=1e-6), (
        "plan() fed the world model a vector that is not the Stiefel projection of the wide "
        "latent state: coordinates past 32 were dropped"
    )
    assert np.isfinite(float(plan_wide.expected_free_energy_G))

    # The goal seam must behave the same way: a wide goal and its projection drive
    # an identical search.
    goal_wide = _tail_only_vector(seed=909)
    goal_proj = project_vector_orthonormal(goal_wide, target_dim=32)
    plan_a = planner.plan(
        entity="ServiceA",
        action="inspect_logs",
        depth=2,
        n_sims=16,
        goal=goal_wide,
        preselected_candidates=["rollback_deploy", "inspect_logs", "restart_worker"],
        emit_pulse=False,
    )
    plan_b = planner.plan(
        entity="ServiceA",
        action="inspect_logs",
        depth=2,
        n_sims=16,
        goal=goal_proj.astype(np.float32),
        preselected_candidates=["rollback_deploy", "inspect_logs", "restart_worker"],
        emit_pulse=False,
    )
    assert float(plan_a.expected_free_energy_G) == pytest.approx(
        float(plan_b.expected_free_energy_G), rel=1e-6, abs=1e-9
    ), "a 512-D goal and its 32-D Stiefel projection produced different plans"


# --------------------------------------------------------------------------
# T3 -- action encoding: SOP latent vectors are projected, not cut
# --------------------------------------------------------------------------


@dataclass
class _WideSop:
    pid: str
    latent_action_vector: np.ndarray
    success_rate: float = 0.9


@dataclass
class _WideProcStore:
    sop: _WideSop
    baked_sops: dict[str, Any] = field(default_factory=dict)

    def get_option_delta_vector(self, pid: str) -> np.ndarray | None:
        return self.sop.latent_action_vector if pid == self.sop.pid else None


def test_m2_t3_macro_action_latent_is_projected_not_sliced() -> None:
    wide = _tail_only_vector()
    planner = LatentMCTSPlanner(procedural_store=_WideProcStore(_WideSop(pid="opt_wide", latent_action_vector=wide)))
    mat = planner._encode_actions_matrix(["macro:opt_wide"], action_dim=32)

    assert mat.shape == (1, 32)
    assert float(np.linalg.norm(mat[0])) == pytest.approx(1.0, abs=1e-6), (
        "macro action encoded to a zero row: the SOP latent vector was truncated to [:32] "
        "instead of projected through the Stiefel manifold"
    )
    assert mat[0] == pytest.approx(
        project_vector_orthonormal(wide, target_dim=32) / np.linalg.norm(
            project_vector_orthonormal(wide, target_dim=32)
        ),
        rel=1e-6,
        abs=1e-6,
    )


# --------------------------------------------------------------------------
# T4 -- vector_index: typed float32 vector to the client, no duck-typed probe
# --------------------------------------------------------------------------


class _StubQueryPointsClient:
    """Hand-built Qdrant-shaped client: records the query payload it received."""

    def __init__(self) -> None:
        self.queries: list[Any] = []

    def query_points(self, **kwargs: Any):
        self.queries.append(kwargs)

        @dataclass
        class _Res:
            points: list[Any]

        return _Res(points=[])


def test_m2_t4_client_boundary_receives_typed_float_list() -> None:
    dim = 64
    store = USearchVectorStore(
        collection_name="m2_boundary",
        location=":memory:",
        dimension=dim,
        encoder=DeterministicFallbackEncoder(dimension=dim),
    )
    store.client = _StubQueryPointsClient()
    query_vector = [0.0] * 32 + [1.0] * (dim - 32)

    hits = asyncio.run(store.search(query="m2 probe", top_k=3, query_vector=query_vector, hybrid=False))
    assert hits == []
    assert store.client.queries, "client boundary never reached"
    sent = store.client.queries[-1]["query"]
    assert isinstance(sent, np.ndarray) and sent.dtype == np.float32 and len(sent) == dim
    assert sent == pytest.approx(np.asarray(query_vector, dtype=np.float32), rel=1e-6, abs=1e-6)


# --------------------------------------------------------------------------
# T5 -- structural census over the owned files (no truncation idioms left)
# --------------------------------------------------------------------------

_TRUNCATION_RE = re.compile(r"\.(?:ravel|reshape\(-1\))\(\)\s*\[\s*:\s*(?:32|tdim|dim)\s*\]")
_DUCK_QUERY_RE = re.compile(r"hasattr\(\s*q_vec\s*,")


def test_m2_t5_owned_sources_carry_no_latent_truncation_idiom() -> None:
    mcts_src = _MCTS_SRC.read_text(encoding="utf-8")
    vector_src = _VECTOR_SRC.read_text(encoding="utf-8")

    offenders = [
        f"mcts.py:{no}: {line.strip()}"
        for no, line in enumerate(mcts_src.splitlines(), start=1)
        if _TRUNCATION_RE.search(line)
    ]
    assert not offenders, f"latent truncation sites still present: {offenders}"
    assert not re.search(r"\[:\s*32\s*\]", mcts_src), "bare [:32] slice still present in mcts.py"

    duck = [
        f"vector_index.py:{no}: {line.strip()}"
        for no, line in enumerate(vector_src.splitlines(), start=1)
        if _DUCK_QUERY_RE.search(line)
    ]
    assert not duck, f"duck-typed query-vector boundary still present: {duck}"
