"""CYKL 3 (P1) — koniec teatru poznawczego: realne wektory w TTT/JEPA, pojedynczy zapis checkpointu,
uczciwy licznik snu, NLP thread-safety, uczciwa binarizacja OED i czyste granice Ring 3.

Zero mocków tam, gdzie protokół ma produkcyjną implementację: realne VerifiedKVStore /
USearchVectorStore / LadybugGraphStore / TTTLayer / JEPALatentBuffer / ActiveSensingEngine na
katalogach tymczasowych. Stuby ręczne tylko dla protokołów bez implementacji (MCTS planner,
trajectory buffer) — bez unittest.mock. In-process, bez spawnu daemona, 0 PII.
"""
from __future__ import annotations

import asyncio
import inspect
import re
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from atlas_memory.cognition import ingest as ingest_mod
from atlas_memory.cognition import nlp as nlp_mod
from atlas_memory.cognition import oed_loop
from atlas_memory.cognition.active_sensing import ActiveSensingEngine
from atlas_memory.cognition.engine import HybridMemoryEngine
from atlas_memory.cognition.ingest import MnemosyneIngestEngine
from atlas_memory.cognition.sleep_pipeline import (
    CognitiveLakehouse,
    MemoryAuditor,
    run_self_introspective_sleep_gate,
)
from atlas_memory.math.dynamics import JEPALatentBuffer
from atlas_memory.math.manifolds import project_vector_orthonormal
from atlas_memory.math.ttt import TTTLayer
from atlas_memory.spec.models import MemoryRecord
from atlas_memory.spec.protocols import bind_checkpoint_store, get_checkpoint_store
from atlas_memory.substrate.graph_store import LadybugGraphStore
from atlas_memory.substrate.kv_wal import VerifiedKVStore
from atlas_memory.substrate.vector_index import (
    DeterministicFallbackEncoder,
    USearchVectorStore,
)
from atlas_memory.substrate.write_path import EpistemicWritePath

_REPO_ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- helpers
def _deterministic_unit_vector(seed: int, dim: int) -> list[float]:
    rng = np.random.default_rng(seed)
    vec = rng.standard_normal(dim)
    return [float(v) for v in vec / float(np.linalg.norm(vec))]


def _cosine(a: Any, b: Any) -> float:
    va = np.asarray(a, dtype=np.float64).ravel()
    vb = np.asarray(b, dtype=np.float64).ravel()
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom <= 1e-12 or va.size != vb.size:
        return 0.0
    return float(np.dot(va, vb) / denom)


class _RecordingTTT(TTTLayer):
    """Realny TTTLayer z przechwyceniem dokładnego wektora wejściowego."""

    def __init__(self, input_dim: int = 32, hidden_dim: int = 16) -> None:
        super().__init__(input_dim=input_dim, hidden_dim=hidden_dim)
        self.recorded: list[list[float]] = []

    def adapt_step(self, x: Any) -> tuple[float, float]:
        self.recorded.append([float(v) for v in np.asarray(x, dtype=np.float64).ravel().tolist()])
        return super().adapt_step(x)


class _RecordingJEPA(JEPALatentBuffer):
    """Realny JEPALatentBuffer z przechwyceniem obserwowanego wektora."""

    def __init__(self, state_dim: int = 32, action_dim: int = 16) -> None:
        super().__init__(state_dim=state_dim, action_dim=action_dim)
        self.recorded: list[list[float]] = []

    def adapt_transition(
        self,
        previous_state: Any,
        action: Any,
        observed_vector: Any,
        lr: float = 0.60,
        weight_decay: float = 0.01,
        action_latent: Any | None = None,
    ) -> float:
        raw = getattr(observed_vector, "vector", observed_vector)
        self.recorded.append([float(v) for v in np.asarray(raw, dtype=np.float64).ravel().tolist()])
        return super().adapt_transition(
            previous_state,
            action,
            observed_vector,
            lr=lr,
            weight_decay=weight_decay,
            action_latent=action_latent,
        )


class _CountingCheckpointStore:
    """Deleguje do realnego checkpoint store, licząc zapisy per nazwa artefaktu."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.calls: list[str] = []

    def compress_bytes(self, raw: bytes) -> bytes:
        return self._inner.compress_bytes(raw)

    def decompress_bytes(self, data: bytes) -> bytes:
        return self._inner.decompress_bytes(data)

    def write_atomic_bytes(self, target_path_or_dir: Any, default_filename: str | None, data: bytes) -> bool:
        name = default_filename if isinstance(default_filename, str) and default_filename else Path(str(target_path_or_dir)).name
        self.calls.append(name)
        return bool(self._inner.write_atomic_bytes(target_path_or_dir, default_filename, data))

    def read_bytes(self, target_path_or_dir: Any, default_filename: str | None = None) -> bytes | None:
        return self._inner.read_bytes(target_path_or_dir, default_filename)

    def path_is_file(self, path: Any) -> bool:
        return bool(self._inner.path_is_file(path))

    def save_json_atomic(self, path: Any, payload: dict[str, Any]) -> Any:
        return self._inner.save_json_atomic(path, payload)

    def load_json_dict(self, path: Any) -> dict[str, Any] | None:
        return self._inner.load_json_dict(path)

    def canonical_calibration_path(self) -> Any:
        return self._inner.canonical_calibration_path()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


# --------------------------------------------------------------------------- realne komponenty
@pytest.fixture(scope="module")
def real_engine(tmp_path_factory: pytest.TempPathFactory) -> Any:
    base = tmp_path_factory.mktemp("c3_engine")
    kv = VerifiedKVStore(db_path=str(base / "atlas.db"), audit_db_path=str(base / "atlas_audit.db"))
    vs = USearchVectorStore(
        location=str(base / "vec"),
        dimension=64,
        encoder=DeterministicFallbackEncoder(dimension=64),
    )
    gs = LadybugGraphStore(db_path=str(base / "graph"))
    sensing = ActiveSensingEngine(kv_store=kv)
    ttt = _RecordingTTT(input_dim=32, hidden_dim=16)
    jepa = _RecordingJEPA(state_dim=32, action_dim=16)
    engine = HybridMemoryEngine(
        vector_store=vs,
        graph_client=gs,
        kv_store=kv,
        ttt_layer=ttt,
        latent_buffer=jepa,
        active_sensing_engine=sensing,
    )
    yield engine
    for attr in ("vector_store", "graph", "kv"):
        obj = getattr(engine, attr, None)
        closer = getattr(obj, "close", None)
        if closer is not None:
            try:
                res = closer()
                if asyncio.iscoroutine(res):
                    asyncio.run(res)
            except Exception:
                pass


def _kv_graph_vec(tmp_path: Path, prefix: str) -> tuple[Any, Any, Any]:
    kv = VerifiedKVStore(db_path=str(tmp_path / f"{prefix}.db"), audit_db_path=str(tmp_path / f"{prefix}_audit.db"))
    gs = LadybugGraphStore(db_path=str(tmp_path / f"{prefix}_graph"))
    vs = USearchVectorStore(
        location=str(tmp_path / f"{prefix}_vec"),
        dimension=64,
        encoder=DeterministicFallbackEncoder(dimension=64),
    )
    return kv, gs, vs


# --------------------------------------------------------------------------- C3-T1 engine.py
def test_c3_t1_commit_feeds_record_vector_to_ttt_and_jepa(real_engine: Any) -> None:
    """record.vector (512D) musi karmić TTT/JEPA swoją projekcją, nie szumem SHA-256/Fouriera z tekstu."""
    text = "czujnik przeplywu wykryl spadek wydajnosci pompy obiegowej"
    vec_a = _deterministic_unit_vector(101, 512)
    vec_b = _deterministic_unit_vector(202, 512)
    assert _cosine(vec_a, vec_b) < 0.10
    real_engine.ttt.recorded.clear()
    real_engine.latent.recorded.clear()
    asyncio.run(real_engine.commit_observation(
        MemoryRecord(subject="pompa_a", predicate="stan", object=text, vector=vec_a)
    ))
    asyncio.run(real_engine.commit_observation(
        MemoryRecord(subject="pompa_b", predicate="stan", object=text, vector=vec_b)
    ))
    assert len(real_engine.ttt.recorded) >= 1, "commit_observation nie podał wektora do TTT.adapt_step"
    assert len(real_engine.latent.recorded) >= 1, "commit_observation nie podał wektora do JEPA.adapt_transition"
    proj_a = project_vector_orthonormal(vec_a, target_dim=real_engine.ttt.input_dim)
    proj_b = project_vector_orthonormal(vec_b, target_dim=real_engine.ttt.input_dim)
    assert _cosine(real_engine.ttt.recorded[0], proj_a) > 0.999, "TTT karmione nie-projekcją record.vector"
    assert _cosine(real_engine.ttt.recorded[1], proj_b) > 0.999, "TTT karmione nie-projekcją record.vector"
    assert not np.allclose(real_engine.ttt.recorded[0], real_engine.ttt.recorded[1]), "ten sam tekst zdominował aktualizację"
    assert _cosine(real_engine.latent.recorded[0], proj_a) > 0.999, "JEPA karmione nie-projekcją record.vector"
    assert _cosine(real_engine.latent.recorded[1], proj_b) > 0.999, "JEPA karmione nie-projekcją record.vector"


def test_c3_t1_checkpoint_persists_each_artifact_exactly_once(real_engine: Any, tmp_path: Path) -> None:
    """checkpoint() zapisuje l0_ttt_state.zst / l1_jepa_hopfield.zst / stiefel_projector.zst dokładnie 1x."""
    inner = get_checkpoint_store()
    counter = _CountingCheckpointStore(inner)
    bind_checkpoint_store(counter)
    try:
        assert real_engine.checkpoint(tmp_path / "ckpt") is True
    finally:
        bind_checkpoint_store(inner)
    for artifact in ("l0_ttt_state.zst", "l1_jepa_hopfield.zst", "stiefel_projector.zst"):
        hits = counter.calls.count(artifact)
        assert hits == 1, f"{artifact} zapisany {hits}x przez checkpoint() (oczekiwane 1)"


def test_c3_t1_sleep_cycle_counter_is_explicit(real_engine: Any) -> None:
    """sleep_cycles_completed startuje od 0, rośnie tylko po realnym cyklu; last_sleep_ts aktualizowany."""
    engine = real_engine
    assert int(getattr(engine, "sleep_cycles_completed", -1)) == 0, "brak jawnego self.sleep_cycles_completed w __init__"
    before_ts = float(getattr(engine, "last_sleep_ts", 0.0))
    noop = asyncio.run(engine.auditor.run_sleep_cycle_consolidation(touched_keys=set()))
    assert noop.status == "idempotent_noop"
    assert int(engine.sleep_cycles_completed) == 0, "idempotent_noop policzony jako ukończony cykl snu"
    done = asyncio.run(engine.auditor.run_sleep_cycle_consolidation(touched_keys={"fact:c3:probe:state"}))
    assert done.status != "idempotent_noop", f"realny cykl zwrócił {done.status!r} — test nie mierzy inkrementacji"
    assert int(engine.sleep_cycles_completed) == 1, f"licznik snu po realnym cyklu: {engine.sleep_cycles_completed}"
    assert float(engine.last_sleep_ts) > before_ts, "last_sleep_ts nie zaktualizowany po ukończonym cyklu"


def test_c3_t1_micro_consolidation_is_honest(real_engine: Any) -> None:
    """trigger_micro_consolidation nie odwołuje się do nieistniejących metod i zwraca uczciwy status."""
    engine = real_engine
    src = inspect.getsource(HybridMemoryEngine.trigger_micro_consolidation)
    assert "consolidate_sync" not in src and "reconcile_conflict" not in src, "martwe odwołania do nieistniejących metod auditora"
    engine._last_micro_consolidation_t = 0.0
    engine.sleep_recommended = False
    res = engine.trigger_micro_consolidation()
    assert isinstance(res, dict)
    assert res.get("status") == "recommended_async_sleep", f"teatralny status mikro-konsolidacji: {res.get('status')!r}"
    assert engine.sleep_recommended is True, "rekomendacja snu nie ustawiona przy realnym sygnale"


# --------------------------------------------------------------------------- C3-T2 sleep_pipeline.py
class _StubMCTSPlan:
    def __init__(self, g: float) -> None:
        self.expected_free_energy_G = float(g)
        self.optimal_policy_actions = ["verify:probe_alpha"]
        self.mcts_latency_us = 42.0


class _StubPlanner:
    def __init__(self, g: float) -> None:
        self._g = float(g)

    def plan(self, *args: Any, **kwargs: Any) -> _StubMCTSPlan:
        return _StubMCTSPlan(self._g)


class _StubEngineWithPlanner:
    def __init__(self, g: float) -> None:
        self._planner = _StubPlanner(g)

    def get_mcts_planner(self) -> _StubPlanner:
        return self._planner


class _StubTrajectoryBuffer:
    def __init__(self, episodes: list[dict[str, Any]]) -> None:
        from atlas_memory.spec.models import SurpriseEpisode

        self._episodes = [
            SurpriseEpisode(
                entity=str(ep.get("entity") or ""),
                action=str(ep.get("action") or "inspect"),
                reward=float(ep.get("reward", 0.0) or 0.0),
                uncertainty=float(ep.get("uncertainty", 0.0) or 0.0),
                actual_cost=float(ep.get("actual_cost", 0.0) or 0.0),
                prediction_error=float(ep.get("prediction_error", 0.0) or 0.0),
            )
            for ep in episodes
        ]

    def trajectories(self) -> list[Any]:
        return list(self._episodes)


def _dreaming_auditor(tmp_path: Path, mcts_g: float) -> Any:
    kv, gs, vs = _kv_graph_vec(tmp_path, "dream")
    aud = MemoryAuditor.__new__(MemoryAuditor)
    aud.kv = kv
    aud.graph = gs
    aud.vector_store = vs
    aud.write_path = EpistemicWritePath(kv_store=kv, graph_store=gs, vector_store=vs)
    aud.engine = _StubEngineWithPlanner(mcts_g)
    aud.trajectory_buffer = _StubTrajectoryBuffer([{
        "entity": "probe alpha",
        "action": "restart",
        "reward": -0.4,
        "uncertainty": 0.9,
        "actual_cost": 0.20,
        "prediction_error": 0.0,
    }])
    return aud


def test_c3_t2_no_counterfactual_lesson_without_real_improvement(tmp_path: Path) -> None:
    """G(MCTS) >= actual_g (brak poprawy) => zero lekcji lesson:counterfactual:* (koniec protezy -0.15)."""
    aud = _dreaming_auditor(tmp_path, mcts_g=0.90)
    out = aud.run_counterfactual_dreaming(delta_g_threshold=0.02, top_k=5)
    assert out["replay_episodes_n"] == 1, f"odtworzenie nie dotarło do epizodu: {out}"
    assert out["lessons_count"] == 0, f"fałszywa lekcja przy G(MCTS)=0.90 >= actual_g=0.20: {out['lessons']}"


def test_c3_t2_counterfactual_lesson_written_on_real_improvement(tmp_path: Path) -> None:
    """Kontrola pozytywna: realna obniżka G (0.05 vs 0.20 > delta_g_threshold=0.02) zapisuje lekcję."""
    aud = _dreaming_auditor(tmp_path, mcts_g=0.05)
    out = aud.run_counterfactual_dreaming(delta_g_threshold=0.02, top_k=5)
    assert out["replay_episodes_n"] == 1, f"odtworzenie nie dotarło do epizodu: {out}"
    assert out["lessons_count"] == 1, f"realna poprawka bez lekcji: {out}"
    assert abs(float(out["lessons"][0]["delta_G"]) - 0.35) < 1e-6


class _RecordingSensing(ActiveSensingEngine):
    """Realny ActiveSensingEngine przechwytujący argument entity i wynik detektora anomalii."""

    def __init__(self, kv_store: Any = None) -> None:
        super().__init__(kv_store=kv_store)
        self.anomaly_entities: list[Any] = []

    def evaluate_multivariate_state_anomaly(self, state_vec: Any, history_matrix: Any, **kwargs: Any) -> dict[str, Any]:
        self.anomaly_entities.append(kwargs.get("entity"))
        return super().evaluate_multivariate_state_anomaly(state_vec, history_matrix, **kwargs)


def test_c3_t2_introspection_gate_surfaces_mcd_anomaly(tmp_path: Path) -> None:
    """Gdy mcd_outlier_frac > 0, bramka introspekcji przekazuje entity='self:introspection' i zwraca wynik."""
    rng = np.random.default_rng(5)
    n_rows = 24
    df = pl.DataFrame({
        "free_energy_F": np.concatenate([rng.normal(1.0, 0.05, n_rows - 1), [9.0]]).tolist(),
        "jepa_divergence": np.concatenate([rng.normal(0.40, 0.02, n_rows - 1), [4.0]]).tolist(),
        "effective_rank": np.concatenate([rng.normal(4.0, 0.10, n_rows - 1), [1.0]]).tolist(),
        "ttt_step_energy": np.concatenate([rng.normal(0.20, 0.01, n_rows - 1), [7.0]]).tolist(),
    })
    sensing = _RecordingSensing(kv_store=None)
    lakehouse = CognitiveLakehouse(base_dir=tmp_path / "lake")
    out = run_self_introspective_sleep_gate(lakehouse, None, sensing, state_df_override=df)
    assert float(out.get("mcd_outlier_frac", 0.0)) > 0.0, f"okno bez wykrytego outliera: {out.get('mcd_outlier_frac')}"
    assert sensing.anomaly_entities, "outlier MinCovDet nie trafia do evaluate_multivariate_state_anomaly"
    assert sensing.anomaly_entities[-1] == "self:introspection", f"entity w wywołaniu anomalii: {sensing.anomaly_entities[-1]!r}"
    assert isinstance(out.get("mcd_anomaly"), dict), "wynik detektora anomalii nie trafia do raportu bramki"


# --------------------------------------------------------------------------- C3-T3 nlp.py
def test_c3_t3_pos_cache_has_hard_limit() -> None:
    """_POS_CACHE nie może rosnąć nieograniczenie — twardy limit + przycinanie pod blokadą."""
    assert hasattr(nlp_mod, "_POS_CACHE_MAX"), "brak twardego limitu _POS_CACHE"
    cache_limit = int(nlp_mod._POS_CACHE_MAX)
    assert 0 < cache_limit <= 200_000, f"limit niepraktyczny: {cache_limit}"
    assert callable(getattr(nlp_mod, "_pos_cache_put", None)), "brak pisarza cache z przycinaniem"
    saved = dict(nlp_mod._POS_CACHE)
    try:
        nlp_mod._POS_CACHE.clear()
        for idx in range(cache_limit + 100):
            nlp_mod._POS_CACHE[f"c3_token_{idx}"] = ("NOUN", f"lemma_{idx}")
        nlp_mod._pos_cache_put("c3_probe_token", ("NOUN", "c3_probe"))
        assert len(nlp_mod._POS_CACHE) <= cache_limit, f"_POS_CACHE urósł do {len(nlp_mod._POS_CACHE)} ponad limit {cache_limit}"
        assert nlp_mod._POS_CACHE.get("c3_probe_token") == ("NOUN", "c3_probe")
        nlp_mod._pos_cache_put("c3_lemma_token", ("NOUN", "lemma"))
        nlp_mod._pos_cache_put("c3_lemma_token", ("VERB", "context"), overwrite=False)
        assert nlp_mod._POS_CACHE["c3_lemma_token"] == ("NOUN", "lemma"), "batch POS nadpisał istniejący lemma-POS"
    finally:
        nlp_mod._POS_CACHE.clear()
        nlp_mod._POS_CACHE.update(saved)


def test_c3_t3_analyze_epistemic_text_guards_spacy_pipeline() -> None:
    """Wywołanie nlp(clean_trunk) musi być otoczone 'with _SPACY_LOCK' (spaCy pipeline nie jest thread-safe)."""
    src = inspect.getsource(nlp_mod.analyze_epistemic_text)
    guarded = re.search(r"with\s+_SPACY_LOCK[^\n]*:\s*\n\s+doc\s*=\s*nlp\(\s*clean_trunk\s*\)", src, re.MULTILINE)
    assert guarded is not None, "analyze_epistemic_text woła nlp(clean_trunk) bez blokady _SPACY_LOCK"


def test_c3_t3_cache_writers_preserve_first_write_semantics() -> None:
    """Miejsca zapisu 'prime' nie nadpisują istniejącego lemma-POS (wyścig z _pos_lemma)."""
    for fn_name in ("analyze_epistemic_text", "prime_pos_batch"):
        src = inspect.getsource(getattr(nlp_mod, fn_name))
        puts = [ln.strip() for ln in src.splitlines() if "_pos_cache_put(" in ln]
        assert puts, f"{fn_name} nie korzysta z choke-pointa _pos_cache_put"
        for call in puts:
            assert "overwrite=False" in call, f"{fn_name}: {call} nadpisuje istniejący wpis cache"


def test_c3_t3_no_dead_matcher_or_torch_stub() -> None:
    """Martwy kod usunięty: brak Matcher w DomainRelationExtractor, brak pustego 'if old_torch ... pass'."""
    matcher_src = inspect.getsource(nlp_mod.DomainRelationExtractor)
    assert "Matcher" not in matcher_src, "DomainRelationExtractor nadal buduje martwy Matcher"
    loader_src = inspect.getsource(nlp_mod._import_spacy_zero_torch)
    assert not re.search(r"if\s+old_torch\s+is\s+not\s+None\s*:\s*\n\s+pass", loader_src), "pusty stub old_torch nadal w kodzie"
    assert not re.search(r"if\s+old_torch\s+is\s+not\s+None\s*:\s*pass", loader_src), "pusty stub old_torch nadal w kodzie"


def test_c3_t3_concurrent_analyze_epistemic_text_is_safe(tmp_path: Path) -> None:
    """Kilka wątków na wspólnym pipeline spaCy nie może generować wyjątków ani śmieci."""
    from concurrent.futures import ThreadPoolExecutor

    prompts = [f"system analizuje fakty i dane obserwacji sesji {idx}" for idx in range(24)]
    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(lambda p: nlp_mod.analyze_epistemic_text(p), prompts))
    assert len(results) == len(prompts)
    assert all(r is not None and isinstance(r.token_count, int) and r.token_count >= 0 for r in results)


# --------------------------------------------------------------------------- C3-T4 oed_loop.py
def test_c3_t4_negative_observations_binarize_to_zero() -> None:
    """Wartości awaryjne MUSZĄ dawać observed_state=0, nie 1 z samej wysokiej pewności."""
    sensing = ActiveSensingEngine(kv_store=None)
    for value in ("error", "failed", "offline", "timeout", "degraded", "down"):
        res = oed_loop.close_oed_observation_for_sensing(
            sensing,
            subject="sensor:c3:probe",
            value=value,
            confidence=0.95,
            source_id="src:c3",
            kv_store=None,
            graph_store=None,
        )
        assert res.observed_state == 0, f"wartość {value!r} zbinaryzowana fałszywie do 1: {res}"


def test_c3_t4_positive_observations_binarize_to_one() -> None:
    """Kontrola pozytywna: wartości sprawne dają observed_state=1."""
    sensing = ActiveSensingEngine(kv_store=None)
    for value in ("ok", "active"):
        res = oed_loop.close_oed_observation_for_sensing(
            sensing,
            subject="sensor:c3:probe",
            value=value,
            confidence=0.95,
            source_id="src:c3",
            kv_store=None,
            graph_store=None,
        )
        assert res.observed_state == 1, f"wartość {value!r} zbinaryzowana błędnie do 0: {res}"


def test_c3_t4_cost_anomaly_counter_is_observable() -> None:
    """Licznik anomalii kosztu realnie inkrementuje i jest czytelny z modułu oed_loop."""
    assert callable(getattr(oed_loop, "get_oed_cost_anomaly_count", None)), "brak działającego licznika anomalii kosztu"
    oed_loop.reset_oed_cost_anomaly_count()
    from atlas_memory.spec.bus import OedProbeRecommendation

    recs = [
        OedProbeRecommendation(probe="read", info_gain_nats=0.4, cost=1.0, score=0.1),
        OedProbeRecommendation(probe="probe", info_gain_nats=0.5, cost=0.49, score=0.2),
        OedProbeRecommendation(probe="audit", info_gain_nats=0.2, cost=0.1, score=0.05),
        OedProbeRecommendation(probe="verify", info_gain_nats=6.0, cost=2.0, score=0.9),
    ]
    chosen = oed_loop._select_top_oed_rec(recs)
    assert chosen.probe == "verify"
    assert oed_loop.get_oed_cost_anomaly_count() == 2


def test_c3_t5_public_tombstone_protocol(tmp_path: Path) -> None:
    """VerifiedKVStore exposed public tombstone API; ingest loader zero private internals."""
    kv, _, _ = _kv_graph_vec(tmp_path, "tomb")
    key = "state:probe:c3_tomb"
    kv.set_sync(key, {"v": 1}, reason="c3 seed")
    kv.delete_sync(key)
    assert hasattr(kv, "list_deleted_tombstone_keys_sync"), "VerifiedKVStore bez publicznego API tombstone"
    tombstones = kv.list_deleted_tombstone_keys_sync()
    assert key in tombstones, "publiczne API nie widzi usuniętego klucza"
    loader_src = inspect.getsource(MnemosyneIngestEngine._load_deleted_tombstone_keys)
    assert "_sync_lock" not in loader_src and "_ensure_conn" not in loader_src, "Ring 3 grzebie w prywatnych internals KV"
    assert "list_deleted_tombstone_keys_sync" in loader_src, "ingest nadal nie korzysta z publicznego protokołu"
    assert key in MnemosyneIngestEngine._load_deleted_tombstone_keys(kv)
    closer = getattr(kv, "close", None)
    if callable(closer):
        close_result = closer()
        if inspect.isawaitable(close_result):
            asyncio.run(close_result)


def test_c3_t5_snapshot_uses_legacy_query_protocol(tmp_path: Path) -> None:
    """_snapshot_mnemosyne_tables przez query_legacy_sqlite (Ring 2), zero surowego sqlite3.connect."""
    legacy = tmp_path / "legacy_mnemosyne.db"
    con = sqlite3.connect(legacy)
    con.execute("CREATE TABLE working_memory (id INTEGER PRIMARY KEY, payload TEXT)")
    con.executemany("INSERT INTO working_memory (payload) VALUES (?)", [("x",), ("y",), ("z",)])
    con.execute("CREATE TABLE episodic_memory (id INTEGER PRIMARY KEY, payload TEXT)")
    con.executemany("INSERT INTO episodic_memory (payload) VALUES (?)", [("e",), ("f",)])
    con.commit()
    con.close()
    eng = MnemosyneIngestEngine(db_path=str(legacy))
    snap = eng._snapshot_mnemosyne_tables()
    assert snap.get("working_memory") == [3, 3], f"snapshot working_memory: {snap.get('working_memory')}"
    assert snap.get("episodic_memory") == [2, 2], f"snapshot episodic_memory: {snap.get('episodic_memory')}"
    snap_src = inspect.getsource(MnemosyneIngestEngine._snapshot_mnemosyne_tables)
    assert "sqlite3.connect(" not in snap_src, "surowy sqlite3.connect nadal w ingest.py"
    assert "query_legacy_sqlite" in snap_src, "snapshot nie korzysta z query_legacy_sqlite"


def test_c3_t5_no_hardcoded_legacy_test_strings() -> None:
    """Brak protez pod dawne testy w kodzie produkcyjnym; ogólne filtry zostają."""
    src_text = Path(ingest_mod.__file__).read_text(encoding="utf-8")
    for banned in ("stan projektu: nowa_wartosc", "przeczytać pełny skil", "wymyślony_fakt"):
        assert banned not in src_text, f"twardy string testowy w kodzie: {banned!r}"
    substantive = ingest_mod._is_substantive_conversation_turn
    aquarium = "woda w akwarium ma twardość 12 dGH po podmianie trzydziestu procent"
    assert substantive(aquarium, aquarium, 0.8) is True, "filtr odrzucił merytoryczną wypowiedź"
    tool_noise = "[TOOL] terminal ran `ls -la` on host"
    assert substantive(tool_noise, tool_noise, 0.8) is False, "filtr anty-toolowy nie działa"

