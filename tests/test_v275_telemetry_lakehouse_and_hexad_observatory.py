"""V275-TELEMETRY-LAKEHOUSE: Unified Hexad Telemetry Schema, Zero-Null State Vectors & Fast Query Core."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from atlas_memory.cognition.nlp import warm_epistemic_pos_cache
from atlas_memory.cognition.read_pipeline import extract_semantic_query_core
from atlas_memory.math.dynamics import JEPALatentBuffer
from atlas_memory.math.ttt import TTTLayer
from atlas_memory.spec.bus import CausalEdge
from atlas_memory.spec.models import CognitiveStateSnapshot
from atlas_memory.telemetry.logging_sink import log_sleep
from atlas_memory.telemetry.pipeline import _emit_metrics_record, flush_metrics_ring


def test_v275_no_duplicate_spans_and_zero_null_state(tmp_path: Path, monkeypatch) -> None:
    """Verifies TelemetryEventEnvelope: spans_ms only at top-level, zero-null CognitiveStateSnapshot."""
    mpath = tmp_path / "metrics.jsonl"
    monkeypatch.setenv("ATLAS_METRICS_PATH", str(mpath))
    monkeypatch.setenv("ATLAS_METRICS", "1")

    for ev, sub in [
        ("remember", "cognitive.write"),
        ("recall", "cognitive.retrieval"),
        ("what_if", "causal.what_if"),
        ("trajectory_ingest", "l1_working.trajectory"),
    ]:
        _emit_metrics_record(
            event=ev,
            outcome="ok",
            subsystem=sub,
            latency_ms=4.2,
            fields={"spans_ms": {"query_core": 0.4, "onnx_q": 2.1}, "spans": "[query_core=0.4]", "custom_k": 1},
        )
    log_sleep(
        session_id="cycle",
        records_count=3,
        pruned_count=1,
        sops_count=1,
        duration_ms=12.5,
        spans="[nrem=2|rem1=5]",
        spans_ms={"nrem": 2.0, "rem1": 5.0},
        extra_fields={"notears_edges_discovered": 2, "notears_frobenius_norm": 0.85, "notears_acyclicity_h": 1e-6},
    )
    flush_metrics_ring()

    from tests.conftest import read_arrow_telemetry_rows
    lines = read_arrow_telemetry_rows(tmp_path / "telemetry")
    events = {rec["event"]: rec for rec in lines}
    for ev in ("remember", "recall", "what_if", "sleep", "trajectory_ingest"):
        assert ev in events, f"Missing structured event {ev}"
        rec = events[ev]
        flds = rec.get("fields") or {}
        assert "spans_ms" not in flds, f"Duplicate spans_ms in fields for {ev}"
        assert "spans" not in flds, f"Duplicate spans text in fields for {ev}"
        st = rec.get("state")
        assert isinstance(st, dict)
        snap = CognitiveStateSnapshot.model_validate(st)
        for k, v in snap.model_dump().items():
            assert v is not None, f"Null field {k} in state for {ev}"


def test_v275_single_hydration_with_real_effective_rank(tmp_path: Path) -> None:
    """Verifies L0-TTT & L1-JEPA hydrate only once and compute real effective_rank > 1.0."""
    ttt = TTTLayer(input_dim=64)
    rng = np.random.default_rng(42)
    for _ in range(5):
        v = rng.normal(size=64).astype(np.float32)
        ttt.compress_stream([v])
    ttt.persist_state(tmp_path)

    ttt2 = TTTLayer(input_dim=64)
    assert ttt2.hydrate_state(tmp_path) is True
    assert float(ttt2.effective_rank) > 1.0
    assert ttt2._state_hydrated is True
    # Second call is a fast idempotent no-op
    assert ttt2.hydrate_state(tmp_path) is True

    jepa = JEPALatentBuffer(state_dim=64)
    jepa.persist_state(tmp_path)
    jepa2 = JEPALatentBuffer(state_dim=64)
    assert jepa2.hydrate_state(tmp_path) is True
    assert jepa2._state_hydrated is True


def test_v275_query_core_sub_2ms_on_12kb_compressed_input() -> None:
    """Verifies query_core + warm_epistemic_pos_cache stays < 2.0 ms even on 12 KB input."""
    payload = ("[COG:PREFETCH:COMPRESSED] " + "atlas memory causal graph retrieval token_x " * 280)[:12288]
    # Warm once
    extract_semantic_query_core("warmup token")
    warm_epistemic_pos_cache(payload[:512])

    t0 = time.perf_counter()
    core, _ = extract_semantic_query_core(payload)
    warm_epistemic_pos_cache(core[:4101])
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert len(core) > 100
    assert elapsed_ms < 2.0, f"query_core too slow: {elapsed_ms:.3f} ms"


def test_episodic_mdl_compression_contract() -> None:
    """Port v360 (MDL): dwuczęściowa kompresja epizodyczna na syntetycznych faktach Alfa/Beta."""
    from atlas_memory.math.optimization import compute_two_part_mdl

    cluster = [
        "Alfa odwiedził sklep Alfa i kupił produkt Beta w cenie 12",
        "Alfa odwiedził sklep Gamma i kupił produkt Beta w cenie 14",
        "Alfa odwiedził sklep Delta i kupił produkt Beta w cenie 13",
        "Alfa odwiedził sklep Epsilon i kupił produkt Beta w cenie 15",
    ]
    res = compute_two_part_mdl(cluster, "Alfa regularnie kupuje produkt Beta w różnychh sklepach")
    for key in ("raw_bits", "model_bits", "residual_bits", "mdl_bits"):
        assert key in res, f"brak pola {key} w kontrakcie MDL"
    assert res["raw_bits"] > 0.0 and res["mdl_bits"] > 0.0, "MDL nie policzony"
    assert res["mdl_bits"] < res["raw_bits"], f"mdl >= raw ({res}): kompresja nie istnieje"

    tiny = compute_two_part_mdl(["samo", ], "streszczenie")
    assert tiny["raw_bits"] == 0.0 and tiny["mdl_bits"] == 0.0, "ponizej progu 2 elementow nie ma MDL"


def test_oed_ranking_contract() -> None:
    """Port v353 (OED): ranking badan optymalnych na kanonicznym BayesNet (pyAgrum)."""
    from atlas_memory.math.causal_bn import compile_causal_bayes_net, rank_oed_experiments

    edges = [
        CausalEdge(source="alpha", target="beta", weight=0.9),
        CausalEdge(source="beta", target="gamma", weight=0.8),
        CausalEdge(source="alpha", target="gamma", weight=0.4),
    ]
    bn = compile_causal_bayes_net(edges)
    ranked = rank_oed_experiments(bn, target="gamma", candidate_probes=["alpha", "beta"])
    assert len(ranked) == 2, f"liczba kandydatow probe: {ranked}"
    best = max(ranked, key=lambda item: float(item.score))
    assert best.probe == "beta", f"beta (bezposredni parent) powinna być najlepsza: {best}"
    assert all(float(item.info_gain_nats) >= -1e-9 for item in ranked), "ujemna informacja"
