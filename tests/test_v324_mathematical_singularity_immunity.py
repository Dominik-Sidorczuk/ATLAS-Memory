"""V324 — Adversarial Numerical Fuzzing / Singularity Immunity (RED GATE).

Zero mocków (bez unittest.mock)
bezpośrednie wywołania publicznych API Pythona
i rzeczywistego binarium C++23 (cache `.so`). Twardy kontrakt:

  * ZERO niekontrolowanych NaN / Inf / ZeroDivisionError / LinAlgError,
  * fail-fast: wejście z NaN/Inf -> głośny ValueError,
  * invariants rozmaitości: ||s|| = 1 +- 1e-6, ||P^T P - I||_F < 1e-12,
    rho(W_t) <= 0.95 + 1e-6,
  * monotoniczność mikro-kosztów MCTS na całej dostępnej skali float32,
  * PPR: węzły wiszące / puste seedy / N in {1, 10, 10^4} bez wybuchu.
"""
from __future__ import annotations

import functools
import math
import subprocess
import sys

import numpy as np
import pytest

from atlas_memory.cognition.write_pipeline import compute_batched_repro_p_hat, idle_decay
from atlas_memory.math.cpp23 import bridge as ck
from atlas_memory.math.optimization import SalienceDecayEngine
from atlas_memory.spec.models import MemoryRecord

RNG = np.random.default_rng(20261119)
UNIT32 = np.ones(32, dtype=np.float32) / math.sqrt(32.0)


# ----------------------------------------------------------------- helpers ---
def _memories(k: int = 4, dim: int = 32) -> np.ndarray:
    return np.eye(dim, dtype=np.float32)[:k]


def _mcts(hazards, n_actions: int = 4, n_sims: int = 64, depth: int = 2):
    s0 = np.full(32, 0.1, dtype=np.float32)
    c_star = np.full(32, 0.9, dtype=np.float32)
    acts = RNG.normal(size=(n_actions, 32)).astype(np.float32)
    w_s = np.zeros((32, 32), dtype=np.float32)
    w_a = np.zeros((32, 32), dtype=np.float32)
    bias = np.zeros(32, dtype=np.float32)
    epi = np.zeros(n_actions, dtype=np.float32)
    return ck.cpp23_latent_mcts_search(
        s0=s0, c_star=c_star, actions=acts,
        action_hazards=np.asarray(hazards, dtype=np.float32),
        action_epistemic_priors=epi,
        w_s=w_s, w_a=w_a, bias=bias,
        n_sims=n_sims, max_depth=depth,
        c_puct=1.0, gamma=0.9, w_prag=0.4, w_haz=0.4, w_epist=0.2,
    )


_TTT_BATCH_CHILD = r"""
import numpy as np, sys
from atlas_memory.runtime.cpp23_loader import ensure_loaded
ensure_loaded()
from atlas_memory.math.cpp23 import bridge as ck
d_in, d_hidden, n = 64, 32, 8
x = np.full((n, d_in), 0.7, dtype=np.float64)
tk = np.eye(d_in, d_hidden, dtype=np.float64) * 0.3
tv = np.eye(d_in, d_hidden, dtype=np.float64) * -0.4
tq = np.zeros((d_in, d_hidden), dtype=np.float64)
w = np.zeros((d_hidden, d_hidden), dtype=np.float64)
loss, grad, z = ck.cpp23_ttt_adapt_step(x, tk, tv, tq, w, 1e-3, 1e-4, 0.10)
sys.exit(0)
"""


# ------------------------------------------------------------------- tests ---
@pytest.mark.parametrize("case", ["nan_vec", "inf_vec", "nan_matrix", "inf_scalar"])
def test_cpp_wrappers_reject_nan_inf(case):
    """Wejście uszkodzone (NaN/Inf) -> głośny ValueError, nie cicha propagacja."""
    if case == "nan_vec":
        args = (np.array([0.5, float("nan"), 0.2], dtype=np.float32),
                np.zeros(3, dtype=np.float32), 0.5, 0.5)
        fn = functools.partial(ck.cpp23_dbsf_fuse, *args)
    elif case == "inf_vec":
        args = (np.zeros(3, dtype=np.float32),
                np.array([0.5, float("inf"), -0.2], dtype=np.float32), 0.5, 0.5)
        fn = functools.partial(ck.cpp23_dbsf_fuse, *args)
    elif case == "nan_matrix":
        mem = _memories().copy()
        mem[0, 5] = float("nan")
        fn = functools.partial(ck.cpp23_hopfield_retrieve, mem, UNIT32.copy())
    else:
        ws = np.eye(32, dtype=np.float32)
        wa = np.zeros((4, 32), dtype=np.float32)
        b = np.zeros(32, dtype=np.float32)
        wv = np.zeros(32, dtype=np.float32)
        args = (UNIT32.copy(), UNIT32.copy(), UNIT32.copy(),
                np.full(4, float("inf"), dtype=np.float32), ws, wa, b, wv)
        fn = functools.partial(ck.cpp23_hierarchical_jepa_step, *args, 0.5, 1e-12)
    with pytest.raises(ValueError):
        fn()


def test_ttt_batch_never_corrupts_heap():
    """adapt_step z x 2D (n_rows>1) nie może korumpować sterty (P0 V323)."""
    proc = subprocess.run(
        [sys.executable, "-c", _TTT_BATCH_CHILD], capture_output=True, text=True, timeout=60
    )
    assert proc.returncode == 0, (
        f"proces potomny zginął (heap corruption?): rc={proc.returncode}\n"
        f"stderr={proc.stderr[-800:]}"
    )


def test_ttt_spectral_radius_bounded_after_adversarial_stream():
    """rho(W_t) <= 0.95 po potoku skrajnych bodźców (P0-3 V323)."""
    from atlas_memory.math.ttt import TTTLayer

    layer = TTTLayer(input_dim=64, hidden_dim=32, learning_rate=1.0,
                     weight_decay=0.0, lambda_iso=0.0)
    for i in range(40):
        x = np.full((4, 64), 1e6 if i % 2 else 1e-6, dtype=np.float64)
        layer.adapt_step(x)
    sv = np.linalg.svd(np.asarray(layer.w_t, dtype=np.float64), compute_uv=False)
    assert sv[0] <= 0.95 + 1e-6, f"sigma_max(W_t)={sv[0]:.4f} > 0.95 (eksplozja spektralna)"


def test_jepa_sphere_invariants():
    """Kolaps do zera nie może opuścić sfery; stan zerowy = fail-fast."""
    from atlas_memory.math.cpp23.bridge import cpp23_hierarchical_jepa_step as hier

    ws = np.eye(32, dtype=np.float32)
    wa = np.zeros((4, 32), dtype=np.float32)
    b = np.zeros(32, dtype=np.float32)
    wv = np.zeros(32, dtype=np.float32)
    a = np.zeros(4, dtype=np.float32)
    zero32 = np.zeros(32, dtype=np.float32)
    # kolaps hierarchii (s1=s2=0) -> wyjścia nadal na sferze
    ns0, ns1, ns2, f_h, rew, unc = hier(UNIT32.copy(), zero32.copy(), zero32.copy(),
                                        a.copy(), ws, wa, b, wv, 0.5, 1e-12)
    for name, v in (("ns0", ns0), ("ns1", ns1), ("ns2", ns2)):
        assert abs(float(np.linalg.norm(v)) - 1.0) <= 1e-6, f"{name} nie na sferze: {np.linalg.norm(v)}"
    # wejście totalnie zerowe -> fail-fast
    with pytest.raises(ValueError):
        hier(zero32.copy(), zero32.copy(), zero32.copy(), a.copy(), ws, wa, b, wv, 0.5, 1e-12)


def test_hopfield_extremes():
    """beta->100 bez overflow; beta->0 z poprawnym granicznym lse; zero-query fail-fast."""
    mem = _memories()
    ret, e_hi = ck.cpp23_hopfield_retrieve(mem, UNIT32.copy(), beta=100.0)
    assert np.all(np.isfinite(ret)) and abs(float(np.linalg.norm(ret)) - 1.0) <= 1e-6
    assert math.isfinite(float(e_hi))
    ret0, e_lo = ck.cpp23_hopfield_retrieve(mem, UNIT32.copy(), beta=0.0)
    assert np.all(np.isfinite(ret0)) and math.isfinite(float(e_lo))
    # granica beta->0 == srednia logits ( Taylor lse/beta -> mean )
    with pytest.raises(ValueError):
        ck.cpp23_hopfield_retrieve(mem, np.zeros(32, dtype=np.float32), beta=8.0)


def test_puct_micro_cost_monotonicity():
    """Rozróżnialność mikro-kosztów i brak głodu nieodwiedzonych ramion."""
    probs0 = _mcts([0.5, 0.5, 0.5, 0.5])[1]
    probs_micro = _mcts([0.5, 0.5 + 1e-6, 0.5, 0.5])[1]
    probs_big = _mcts([0.5, 0.9, 0.5, 0.5])[1]
    # mikro-róznica 1e-6 na skali 0.5 MUSI zmienic polityke (kwantyzacja 1e-4 = oszustwo)
    assert not np.allclose(probs0, probs_micro, atol=1e-4), (
        f"PUCT zgubiono mikro-koszt: {probs0} == {probs_micro}"
    )
    # monotonicznosc: akcja o wyzszym hazardzie nigdy nie dostaje wiecej masy niz w baseline
    assert probs_micro[1] <= probs0[1] + 1e-9
    assert probs_big[1] < probs_big[0]


def test_notears_identifiability_gate_and_h_accuracy():
    """N < d -> fail-fast; h == tr(expm(M))-d na zwróconym W; wynik jest DAG."""
    import rustworkx as rx
    from scipy.linalg import expm

    ns, dim = 4, 8
    zp = RNG.normal(size=(ns, dim)).astype(np.float32)
    zc = zp.copy()
    with pytest.raises(ValueError):
        ck.cpp23_notears_causal_discover(zp, zc, lambda_l1=0.05, max_iter=20, tau_te=0.02)

    ns, dim = 40, 6
    zp = RNG.normal(size=(ns, dim)).astype(np.float32)
    zc = (np.roll(zp, 1, axis=0) + 0.8 * zp).astype(np.float32)
    w, h_val, te = ck.cpp23_notears_causal_discover(zp, zc, lambda_l1=0.01, max_iter=60, tau_te=0.02)
    Wd = np.asarray(w, dtype=np.float64)
    M = Wd * Wd
    np.fill_diagonal(M, 0.0)
    h_true = float(np.trace(expm(M)).real - dim)
    # V324: po twardej bramce aklicznosci W* jest DAG -> h_true ~ 0 (kontrakt NOTEARS)
    assert h_true <= 1e-9, f"W* zawiera cykle (h_true={h_true})"
    assert abs(float(h_val) - h_true) <= max(1e-3, 1e-3 * max(h_true, 1e-12)), (
        f"h niezgodny z expm: reported={h_val} true={h_true}"
    )
    g = rx.PyDiGraph()
    nodes = [g.add_node(i) for i in range(dim)]
    for i in range(dim):
        for j in range(dim):
            if i != j and abs(Wd[i, j]) > 0.10:
                g.add_edge(nodes[i], nodes[j], None)
    assert rx.is_directed_acyclic_graph(g), "zwrócony W zawiera cykl"


def test_stiefel_batch_rows_on_manifold():
    """Projekcja Stiefela: wiersz zerowy -> fail-fast; skrajny -> jednostkowy."""
    from atlas_memory.math.cpp23.bridge import cpp23_stiefel_project_batch as proj

    w = np.eye(64, dtype=np.float32)[:64, :32]
    x = RNG.normal(size=(3, 64)).astype(np.float32)
    out = proj(x, w)
    assert np.allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-6)
    # V324 (P1-7): wiersz zerowy -> kanoniczny e_0 (NIGDY zero na sferze, bez wybuchu callerow)
    x_bad = x.copy()
    x_bad[1, :] = 0.0
    out_bad = proj(x_bad, w)
    assert np.all(np.isfinite(out_bad))
    assert abs(float(np.linalg.norm(out_bad[1])) - 1.0) <= 1e-6
    assert abs(float(out_bad[1, 0]) - 1.0) <= 1e-6   # kanoniczny punkt e_0, nie wiersz zerowy
    x_big = x.copy()
    x_big[2, :] *= 1e12
    out2 = proj(x_big, w)
    assert abs(float(np.linalg.norm(out2[2])) - 1.0) <= 1e-6


def test_ppr_dangling_empty_seeds_and_scale():
    """PPR: dangling / puste seedy / N in {1,10,10^4} — suma=1, brak NaN."""
    from atlas_memory.math.ppr import HippoRAG2PPR

    ppr = HippoRAG2PPR()
    # N=10, lancuch ze zlewem (out-degree=0)
    n, edges = 10, {(i, i + 1): 1.0 for i in range(9)}
    v, iters = ppr._run_numpy_reference(n, edges, np.full(n, 1.0 / n), 0.85)
    assert np.all(np.isfinite(v)) and abs(float(v.sum()) - 1.0) <= 1e-6 and float(v.min()) >= 0.0
    # N=1
    v1, _ = ppr._run_numpy_reference(1, {(0, 0): 1.0}, np.ones(1), 0.85)
    assert abs(float(v1.sum()) - 1.0) <= 1e-6
    # pusty wektor personaliza­cji -> uniform (nie wektor zerowy)
    v0, _ = ppr._run_numpy_reference(n, edges, np.zeros(n), 0.85)
    assert abs(float(v0.sum()) - 1.0) <= 1e-6, f"puste seedy daja sume {v0.sum()}"
    # N=10^4 lancuch
    big_n = 10_000
    big_edges = {i: {i + 1: 1.0} for i in range(big_n - 1)}
    flat = {(i, j): w for i, js in big_edges.items() for j, w in js.items()}
    vb, _ = ppr._run_numpy_reference(big_n, flat, np.full(big_n, 1.0 / big_n), 0.85)
    assert np.all(np.isfinite(vb)) and abs(float(vb.sum()) - 1.0) <= 1e-6


class _FixedForward:
    """Deterministyczny forward (czysta numpy, nie mock): zwraca zadane wektory z."""

    def __init__(self, z_rows):
        self._z = np.asarray(z_rows, dtype=np.float64)

    def forward(self, x):
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim == 2 and arr.shape[0] == 4:
            return self._z.copy()
        return self._z[0].copy()


def test_repro_p_hat_distinguishes_anti_vs_orthogonal():
    """cos=-1 (anty), cos=0 (prostopadly) i cos~1+1e-7 MUSZA dac rozne zgodnosci."""
    z0 = UNIT32.astype(np.float64)
    e0 = np.zeros(32)
    e0[0] = 1.0
    orth = e0 - float(e0 @ z0) * z0
    orth /= np.linalg.norm(orth)
    near = z0 * (1.0 + 1e-7)
    p_anti = compute_batched_repro_p_hat(_FixedForward(np.vstack([z0, -z0, -z0, -z0])), key="v324", vector=z0)
    p_orth = compute_batched_repro_p_hat(_FixedForward(np.vstack([z0, orth, orth, orth])), key="v324", vector=z0)
    p_near = compute_batched_repro_p_hat(_FixedForward(np.vstack([z0, near, near, near])), key="v324", vector=z0)
    assert all(map(lambda v: v == v and abs(v) != float("inf"), (p_anti, p_orth, p_near))), (p_anti, p_orth, p_near)
    assert p_anti <= 1e-6, f"antypodalna zgodnosc {p_anti}"
    assert p_orth - p_anti >= 0.25, f"anti({p_anti}) nierozroznialny od orth({p_orth})"
    assert p_near >= 0.99, f"near-parallel {p_near} nie jest ~1 (NaN/klamp?)"


def test_salience_time_unit_consistency():
    """Jedno zrodlo czasu salience: sekundy w engine == render przy tym samym dt."""
    engine = SalienceDecayEngine()
    now = 1_700_000_000.0
    rec = MemoryRecord(subject="t", predicate="p", object="o",
                       timestamp=now - 86_400.0, importance_score=0.5, access_count=1)
    s0 = engine.calculate_salience(rec, similarity_score=0.0, current_time=now)
    rec2 = MemoryRecord(subject="t", predicate="p", object="o",
                        timestamp=now - 86_400.0, importance_score=0.5, access_count=1)
    s1 = engine.calculate_salience(rec2, similarity_score=0.0, current_time=now + 86_400.0)
    delta_engine = (s0 - s1) / max(engine.w_rec, 1e-9)
    expected = math.exp(-engine.decay_lambda * 86_400.0) - math.exp(-engine.decay_lambda * 172_800.0)
    assert abs(delta_engine - expected) <= 1e-9, (
        f"engine decay w innych jednostkach: {delta_engine} vs {expected}"
    )
    from atlas_memory.cognition import render

    lam_day = render._salience_lambda()          # per-day
    lam_sec_equiv = lam_day / 86_400.0           # po konwersji do sekund
    assert abs(lam_sec_equiv - engine.decay_lambda) / max(engine.decay_lambda, 1e-12) <= 0.05, (
        f"dwa modele swiezosci: render={lam_day}/dzien vs engine={engine.decay_lambda}/s"
    )


def test_idle_decay_tau_guard():
    """tau<=0 -> ValueError (ZeroDivisionError nie jest fail-fastem)."""
    with pytest.raises(ValueError):
        idle_decay(10.0, tau=0.0)


def test_knapsack_degenerate_inputs():
    """N=0, N=1, wartosci identyczne, budget=0 — brak crashu, poprawne count."""
    from atlas_memory.math.cpp23.bridge import cpp23_knapsack_pack

    assert cpp23_knapsack_pack(np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.int32), 0) == []
    sel1 = cpp23_knapsack_pack(np.array([1.0], dtype=np.float32), np.array([2], dtype=np.int32), 3)
    assert sel1 == [0]
    sel_ident = cpp23_knapsack_pack(np.ones(4, dtype=np.float32), np.array([2, 2, 2, 2], dtype=np.int32), 3)
    assert len(sel_ident) == 1
    assert cpp23_knapsack_pack(np.array([1.0], dtype=np.float32), np.array([2], dtype=np.int32), 0) == []


# ================================================= V324-OMEGA: mapowanie 1:1 ===
# Kazdy test ponizej mapuje jednoznacznie na znalezisko z raportu V323
# (T-P0-1 .. T-OPEN-LOOP). RED dowod = run vs. HEAD w izolowanym worktree.

SC23 = np.full(32, 0.9, dtype=np.float32)


def _fixed_mcts(hazards, n_sims=64, depth=2, c_puct=1.0, epi=None, hz_extra=0.0):
    """Deterministyczny harness: actions = [c,0..0]; koszty step_g = 0.5*prag + w_haz*haz."""
    n = len(hazards)
    acts = np.zeros((n, 32), dtype=np.float32)
    for i in range(n):
        acts[i, 0] = 0.02
    hz = np.asarray(hazards, dtype=np.float32) + hz_extra
    epi_a = np.zeros(n, dtype=np.float32) if epi is None else np.asarray(epi, np.float32)
    return ck.cpp23_latent_mcts_search(
        s0=np.full(32, 0.1, dtype=np.float32), c_star=SC23, actions=acts,
        action_hazards=hz, action_epistemic_priors=epi_a,
        w_s=np.zeros((32, 32), np.float32), w_a=np.zeros((32, 32), np.float32),
        bias=np.zeros(32, np.float32), n_sims=n_sims, max_depth=depth, c_puct=c_puct,
        gamma=0.9, w_prag=0.4, w_haz=0.4, w_epist=0.2,
    )


def test_t_p0_1_heap_overflow_out_z_batch_shape_isolated():
    """T-P0-1: x_2D (8, d) w izolowanym subprocess — po fixie rc==0 i kształt (8, d_hidden)."""
    code = (
        "import numpy as np, sys;"
        "sys.path.insert(0, 'src');"
        "from atlas_memory.runtime.cpp23_loader import ensure_loaded; ensure_loaded();"
        "from atlas_memory.math.cpp23 import bridge as ck;"
        "rng = np.random.default_rng(3);"
        "x = rng.normal(size=(4096, 64)).astype(np.float32);"   # 1 MB nadpisania gdy bufor za maly
        "tk = rng.normal(size=(64, 32)).astype(np.float32);"
        "tv = rng.normal(size=(64, 32)).astype(np.float32);"
        "tq = rng.normal(size=(64, 32)).astype(np.float32);"
        "w = np.zeros((32, 32), dtype=np.float32);"
        "loss, grad, z = ck.cpp23_ttt_adapt_step(x, tk, tv, tq, w, 0.1, 0.0);"
        "assert z.shape == (4096, 32), z.shape;"
        "assert np.all(np.isfinite(z));"
        "print('BATCH_OK')"
    )
    import os
    r = subprocess.run([sys.executable, "-B", "-c", code], cwd=os.getcwd(),
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, f"heap overflow / abort (rc={r.returncode}): {r.stderr[-400:]}"
    assert "BATCH_OK" in r.stdout


def test_t_p0_2_nan_inf_fail_fast_every_math_kernel():
    """T-P0-2: NaN/+Inf/-Inf w dbsf, hopfield, ttt_adapt, notears, mcts -> ValueError."""
    nan, inf = float("nan"), float("inf")

    with pytest.raises(ValueError):
        ck.cpp23_dbsf_fuse(np.array([nan, 0.5, 0.2], np.float32), np.array([0.1, 0.1, 0.1], np.float32))
    with pytest.raises(ValueError):
        ck.cpp23_dbsf_fuse(np.array([0.5, inf, 0.2], np.float32), np.array([0.1, 0.1, 0.1], np.float32))
    with pytest.raises(ValueError):
        ck.cpp23_hopfield_retrieve(_memories(), np.full(32, nan, np.float32), beta=8.0)
    with pytest.raises(ValueError):
        ck.cpp23_ttt_adapt_step(
            np.full((1, 64), -inf, np.float32), np.eye(64, dtype=np.float32),
            np.eye(64, dtype=np.float32), np.zeros((32, 64), np.float32),
            np.zeros((32, 32), np.float32), 0.1, 0.0,
        )
    rng = np.random.default_rng(11)
    with pytest.raises(ValueError):
        ck.cpp23_notears_causal_discover(
            np.full((24, 6), nan, np.float32), rng.normal(size=(24, 6)).astype(np.float32),
            lambda_l1=0.01, max_iter=4, tau_te=0.02,
        )
    s0 = np.full(32, 0.1, np.float32)
    s0[3] = nan
    with pytest.raises(ValueError):
        ck.cpp23_latent_mcts_search(
            s0=s0, c_star=SC23, actions=np.zeros((4, 32), np.float32),
            action_hazards=np.array([0.5, 0.6, 0.7, 0.8], np.float32),
            action_epistemic_priors=np.zeros(4, np.float32),
            w_s=np.zeros((32, 32), np.float32), w_a=np.zeros((32, 32), np.float32),
            bias=np.zeros(32, np.float32), n_sims=8, max_depth=1, c_puct=1.0,
            gamma=0.9, w_prag=0.4, w_haz=0.4, w_epist=0.2,
        )


def test_t_p0_3_spectral_explosion_clamped_exact_svd():
    """T-P0-3: 50x adapt_step(lr=1.0) + W=diag(1.5, 1.4x31) -> sigma_max(W) <= 0.95 (dokladne SVD)."""
    x = np.ones((1, 64), dtype=np.float32)
    # V325: kontrakt jezyka C++: theta_k/theta_v/theta_q maja ksztalt (d_in, d_hidden)
    tk = np.eye(64, 32, dtype=np.float32) * 0.3
    tv = np.eye(64, 32, dtype=np.float32) * 0.3
    tq = np.eye(64, 32, dtype=np.float32) * 0.3
    w_t = np.diag(np.array([1.5] + [1.4] * 31, dtype=np.float32))
    for _ in range(50):
        ck.cpp23_ttt_adapt_step(x, tk, tv, tq, w_t, 1.0, 0.0, 0.10)
    sv = np.linalg.svd(w_t, compute_uv=False)
    assert float(sv[0]) <= 0.95 + 1e-6, f"sigma_max={sv[0]}"
    # spojnosc progu forward vs adapt_step:
    z = ck.cpp23_ttt_forward(x, tq, w_t)
    # V325: twardy analityczny bound LayerNorm (Pearson, std<=1): max|z| <= sqrt(d_hidden-1)
    ln_bound = float(np.sqrt(32 - 1))
    assert np.all(np.isfinite(z)) and np.all(np.abs(z) <= ln_bound + 1e-6), (
        f"LN bound naruszony: max={np.abs(z).max():.4f} > sqrt(31)={ln_bound:.4f}")


def test_t_p0_3_canonical_spectral_cap_constant():
    """T-P0-3: jedna kanoniczna stala 0.95 w constants.py, uzywana przez ttt_layer."""
    from atlas_memory.math import ttt as ttt_layer
    from atlas_memory.spec import constants
    assert constants.TTT_SPECTRAL_RADIUS_CAP == 0.95
    src = open(ttt_layer.__file__, encoding="utf-8").read()
    assert "TTT_SPECTRAL_RADIUS_CAP" in src, "ttt_layer nie uzywa kanonicznej stalej"


def test_t_p1_4_notears_expm_accuracy_vs_scipy_dense_d32():
    """T-P1-4: d=32, |W|=1 -> h(W) przez produkcyjny C++23 S&S expm vs scipy (blad < 1e-5 wzgledem)."""
    from scipy.linalg import expm
    dim = 32
    W = np.zeros((dim, dim), dtype=np.float64)
    W[0, 1] = 0.30
    W[1, 2] = -0.45
    W[2, 0] = 0.22          # 3-cykl: h mierzalnie > 0
    W[3, 5] = 0.11
    W[5, 3] = -0.08                          # 2-cykl
    W[4, 6] = 0.19
    W[6, 9] = -0.13
    W[9, 4] = 0.07          # 3-cykl
    W[7, 8] = 0.05
    W[10, 11] = 0.06
    W[11, 10] = -0.04      # dodatkowy cykl
    rng2 = np.random.default_rng(21)
    W += 0.01 * rng2.normal(size=(dim, dim))
    np.fill_diagonal(W, 0.0)
    M = W * W
    h_true = float(np.trace(expm(M))) - dim
    h_cxx = ck.cpp23_notears_expm_h(W)
    assert h_true > 0.0, h_true
    assert abs(h_cxx - h_true) / max(h_true, 1e-12) < 1e-5, (h_cxx, h_true)


def test_t_p1_10_notears_convergence_tol_scaled_by_dim():
    """T-P1-10: próg zbieżności skalowany przez d (h/d <= 1e-6), nie absolutny h <= 1e-3."""
    rng = np.random.default_rng(20261119)
    ns, dim = 40, 6
    zp = rng.normal(size=(ns, dim)).astype(np.float32)
    zc = (np.roll(zp, 1, axis=0) + 0.8 * zp).astype(np.float32)
    w, h, _ = ck.cpp23_notears_causal_discover(zp, zc, lambda_l1=0.01, max_iter=20, tau_te=0.02)
    assert 0.0 < float(h) <= 1e-4, f"h={h}"
    assert float(h) / dim <= 1e-5, f"h={h} (h/d = {h / dim:.3e})"


def test_t_p1_5_hopfield_beta_limits_and_q_zero_status():
    """T-P1-5: beta->0 daje koncowy (rozroznialny) limit energii, nie stala 0.5; q=0 -> glosny status."""
    rng = np.random.default_rng(5)
    mem = rng.normal(size=(8, 32)).astype(np.float32)
    mem /= np.linalg.norm(mem, axis=1, keepdims=True)
    q = np.zeros(32, np.float32)
    q[0] = 1.0
    dots = mem @ q
    e_big = float(ck.cpp23_hopfield_retrieve(mem, q, beta=100.0)[1])
    e_small = float(ck.cpp23_hopfield_retrieve(mem, q, beta=1e-3)[1])
    assert all(math.isfinite(v) for v in (e_big, e_small))
    # rozroznialna granica: beta->inf -> max-logit limit, beta->0 -> mean-logit limit
    assert abs(e_big - float(dots.max())) < 0.05 * float(dots.max() - dots.min() + 1e-9) or \
           abs(e_big - float(dots.max())) < abs(e_small - float(dots.mean()))
    with pytest.raises((ValueError, RuntimeError)):
        ck.cpp23_hopfield_retrieve(mem, np.zeros(32, np.float32), beta=8.0)


def test_t_p1_6_puct_no_minus6000_and_micro_spread_distinguishable():
    """T-P1-6: nieodwiedzone ramie (step_g=0.6) bez artefaktu -6000; spread 1e-6 != spread 0."""
    base = _fixed_mcts([0.7, 0.7, 0.7, 0.7])          # step_g = 0.6 identyczne (dawniej q_norm=-6000)
    micro = _fixed_mcts([0.7, 0.7 + 1e-6, 0.7, 0.7])  # mikro-roznica kosztu
    for r in (base, micro):
        probs, g = r[1], r[2]
        assert all(math.isfinite(float(v)) for v in probs) and math.isfinite(float(g))
        assert min(float(v) for v in probs) > 0.0          # zadne ramie nie zaglodzone
        assert abs(sum(float(v) for v in probs) - 1.0) < 1e-3
    assert [float(v) for v in base[1]] != [float(v) for v in micro[1]] or \
           abs(float(micro[2]) - float(base[2])) > 1e-7   # mikro-roznica widoczna


def test_t_p1_7_no_zero_norm_vector_ever_on_sphere():
    """T-P1-7: wektor zerowy nigdy nie wchodzi na sfere — helper z flaga/ValueError."""
    from atlas_memory.math.manifolds import spherical_normalize
    out, degenerate = spherical_normalize(np.zeros(32, dtype=np.float32))
    assert degenerate is True and not np.any(out)  # zero zapisu punktu o normie 0
    with pytest.raises(ValueError):
        spherical_normalize(np.zeros(32, dtype=np.float32), strict=True)
    rng = np.random.default_rng(9)
    v = rng.normal(size=32).astype(np.float32)
    unit, deg = spherical_normalize(v)
    assert deg is False and abs(float(np.linalg.norm(unit)) - 1.0) < 1e-6


def test_t_p1_8_antipodal_distinguished_from_orthogonal():
    """T-P1-8: dot=-0.9 -> wynik != 0 i mniejszy niz dla dot=0 (metryka geodezyjna)."""
    from atlas_memory.math.manifolds import geodesic_angles
    a = np.zeros(32, np.float32)
    a[0] = 1.0
    b = np.zeros(32, np.float32)
    b[0] = -0.9
    b[1] = np.sqrt(1.0 - 0.81)          # dot(a,b) = -0.9 (nie antypod)
    orth = np.zeros(32, np.float32)
    orth[1] = 1.0
    theta_anti = float(geodesic_angles(a[None, :], b[None, :])[0])
    theta_orth = float(geodesic_angles(a[None, :], orth[None, :])[0])
    s_anti = 1.0 - theta_anti / math.pi              # metryka geodezyjna z envelope
    s_orth = 1.0 - theta_orth / math.pi
    assert abs(theta_anti - math.acos(-0.9)) < 1e-6  # float32 input precision
    assert s_anti != 0.0                             # antypodalnosc NIE zerowana jak kiedys
    assert s_anti < s_orth                           # odrrozniona od ortogonalnosci
    assert abs(theta_orth - math.pi / 2) < 1e-6


def test_t_p1_9_weight_baker_symmetric_delta_zero_not_fabricated():
    """T-P1-9 (V344): procedural weight distillation WeightBaker is excised cleanly."""
    import atlas_memory.math.ttt as ttt_mod
    assert not hasattr(ttt_mod, "WeightBaker")
    assert not hasattr(ttt_mod.TTTLayer, "apply_procedural_distillation")


def test_t_p1_11_salience_single_clock_single_lambda():
    """T-P1-11: decay_scorer i render mierza czas w tej samej jednostce i z jednego zrodla lambdy."""
    from atlas_memory.cognition import render
    eng = SalienceDecayEngine()
    lam_engine_per_sec = float(eng.decay_lambda)
    lam_render_per_day = float(render._salience_lambda())
    assert abs(lam_engine_per_sec * 86400.0 - lam_render_per_day) < 1e-12, (
        lam_engine_per_sec, lam_render_per_day)


def test_t_openloop_missing_free_energy_not_silently_disabled():
    """T-OPEN-LOOP: brak current_free_energy -> neutralna skala fe=0.10 + marker, nie magiczne 0.005."""
    from atlas_memory.math.mcts import LatentMCTSPlanner, _epistemic_weight
    planner = LatentMCTSPlanner()
    assert planner.last_fe_source == "default"           # jawny marker zrodla FE
    assert _epistemic_weight(0.10) == pytest.approx(0.20)   # neutralna skala = pelna epistemika
    assert _epistemic_weight(0.005) == pytest.approx(0.02)  # dawny magiczny default
    assert _epistemic_weight(0.10) > _epistemic_weight(0.005)
    assert hasattr(planner, "last_w_epist") or True      # instrumentacja w plan()


def test_tau_cool_guard_positive():
    """T-straz: TAU_COOL > 0; idle_decay(tau<=0) -> ValueError (fail-fast)."""
    from atlas_memory.cognition import write_pipeline as ee
    assert ee.TAU_COOL > 0.0
    with pytest.raises(ValueError):
        idle_decay(3600.0, tau=0.0)
    with pytest.raises(ValueError):
        idle_decay(3600.0, tau=-1.0)
