"""M2 contract: JEPA energy must honour the Stiefel contract on BOTH sides.

Invariant test (not a RED-GREEN bugfix): every public entry point
(record_state / _create_initial_state / hydrate_stationary_state) already projects
to state_dim, so no reachable path stores a wide anchor. This pins the defensive
projection added in compute_energy: if a wide state is ever injected into
_current_state (bypassing the entry points), the energy must still be a bounded
divergence rather than a shape ValueError.
"""
from __future__ import annotations

import numpy as np

from atlas_memory.math.dynamics import JEPALatentBuffer, LatentState
from atlas_memory.math.manifolds import project_vector_orthonormal


def test_wide_anchor_measures_divergence_instead_of_raising() -> None:
    """Discriminates the compute_energy anchor projection (RED without it)."""
    buf = JEPALatentBuffer(state_dim=32, action_dim=16, seed=7)
    wide = np.random.default_rng(11).standard_normal(512).astype(np.float64)
    # Bypass the entry points on purpose: this is the hostile-state contract, not a
    # reachable-flow regression (entry points already project).
    buf._current_state = LatentState(
        vector=list(wide),
        dimension=512,
        step_index=0,
        timestamp=0.0,
        energy_score=0.0,
        context_tags=["injected_wide"],
    )
    probe = np.random.default_rng(12).standard_normal(32).astype(np.float64)

    energy = buf.compute_energy(probe)

    assert isinstance(energy, float)
    assert 0.0 <= energy <= buf.JEPA_ENERGY_DIVERGENCE_CAP


def test_record_state_wide_input_never_raises() -> None:
    """Entry-point contract: a wide observation is projected, not rejected."""
    buf = JEPALatentBuffer(state_dim=32, action_dim=16, seed=7)
    wide = np.random.default_rng(31).standard_normal(512).astype(np.float64)

    state = buf.record_state(wide)

    assert len(state.vector) == buf.state_dim
    probe = np.random.default_rng(32).standard_normal(32).astype(np.float64)
    assert 0.0 <= buf.compute_energy(probe) <= buf.JEPA_ENERGY_DIVERGENCE_CAP


def test_wide_anchor_energy_equals_raw_stiefel_identity() -> None:
    """The projection must be the only transformation: no silent truncation.

    Independent oracle: project the wide anchor onto St(32) and take the cosine
    against the probe — compute_energy must return exactly that capped value.
    """
    buf = JEPALatentBuffer(state_dim=32, action_dim=16, seed=7)
    wide = np.random.default_rng(21).standard_normal(512).astype(np.float64)
    proj = np.asarray(project_vector_orthonormal(list(wide), target_dim=32), dtype=np.float64)
    buf.record_state(proj.copy())
    probe = np.random.default_rng(22).standard_normal(32).astype(np.float64)

    cos = float(np.dot(probe, proj) / (np.linalg.norm(probe) * np.linalg.norm(proj)))
    expected = round(min(max(1.0 - min(1.0, max(-1.0, cos)), 0.0), buf.JEPA_ENERGY_DIVERGENCE_CAP), 8)

    assert buf.compute_energy(probe) == expected
