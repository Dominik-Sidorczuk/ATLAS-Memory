"""Cykl 2 (Ring 3) — Sprzeczności -> System-2, uczciwa telemetria MCTS/S2E, Active Sensing.

Kontrakt RED→GREEN (V353-C2):
C2-T1: faktyczna sprzeczność (wspólny entity_root + identyczny predykat, różne znormalizowane
        wartości, BEZ słów-wytrychów) -> conflict_count >= 1, u_contra_nats > 0,
        decision_state == "CONFLICT_ESCALATE", mcts_simulations > 0, knapsack NIE kasuje
        sprzecznego faktu; kontrola negatywna (identyczne wartości) -> zero alarmu.
C2-T2: uczciwa telemetria MCTS przy system2_plan is None (0 symulacji), brak chłodzenia S2E
        przy CONFLICT_ESCALATE/skipped, tombstone dedup po kanonicznym `key`, _hermes_root
        deleguje do resolve_hermes_home().
C2-T3: detect_discrepancy bez fall-through, execute_sensing bez fałszywego CRITICAL na
        expected=None, realne stygnięcie temperatury, record_action_outcome dopasowuje
        najnowszy commitment dla akcji, ograniczona norma lat.w_s, brak PII w prompt.
Zero mocków: realne instancje (VerifiedKVStore na dysku w TMPDIR > 90 B, dane syntetyczne).
"""

from __future__ import annotations

import asyncio
import math
import os
import pathlib
import tempfile
import time
import types

import numpy as np
import pytest

from atlas_memory.cognition.active_sensing import (
    ActiveSensingEngine,
    OmniRouteShadowWorker,
    PredictionCheck,
    PredictiveCoder,
)
from atlas_memory.cognition.arbiter import ConflictArbiter
from atlas_memory.cognition.candidates import _kv_state_is_superseded
from atlas_memory.cognition.read_pipeline import PrefetchEngine, _hermes_root
from atlas_memory.cognition.render import (
    EpistemicCoherenceWitness,
    knapsack_semantic_dedup,
    pack_knapsack_01,
)
from atlas_memory.math.dynamics import JEPALatentBuffer
from atlas_memory.math.inference import allocate_compute_voc, decompose_retrieval_uncertainty
from atlas_memory.math.ppr import is_hipporag_enabled
from atlas_memory.spec.bus import RecallReceipt
from atlas_memory.spec.contracts import PredictionCommitment
from atlas_memory.spec.paths import resolve_hermes_home
from atlas_memory.substrate.kv_wal import VerifiedKVStore

_TMP_BASE = "/tmp/atlas_cognition_cycle2_tmpdir_path_exceeding_90_bytes_padding_pad_20261204"


def _new_tmpdir(prefix: str) -> pathlib.Path:
    os.makedirs(_TMP_BASE, exist_ok=True)
    return pathlib.Path(tempfile.mkdtemp(prefix=prefix, dir=_TMP_BASE))


def _rec(key: str, subject: str, value: str, *, predicate: str = "listens_on") -> dict:
    """Rekord kontekstowy o wspólnym entity_root (svc:gateway) i tym samym slocie — bez wytrychów."""
    return {
        "key": key,
        "subject": subject,
        "predicate": predicate,
        "object": value,
        "value": value,
        "confidence": 0.9,
        "score": 0.9,
        "metadata": {"source_type": "agent_inference"},
        "source_type": "agent_inference",
    }


def _rec_a() -> dict:
    return _rec("fact:svc:gateway:primary:port", "svc:gateway:primary", "8080")


def _rec_b(value: str = "9090") -> dict:
    return _rec("infra:svc:gateway:replica:port", "svc:gateway:replica", value)


# --------------------------------------------------------------------------- C2-T1


def test_c2t1_witness_flags_value_conflict_without_cue_words():
    """port=8080 vs port=9090, wspólny root + identyczny predykat, BEZ słów 'nie/tylko'."""
    _sel, _score, notes, suppressed = EpistemicCoherenceWitness.admit_coherent_winners(
        [_rec_a(), _rec_b()], arbiter=ConflictArbiter(),
    )
    assert len(suppressed) >= 1, f"witness przegapił realną sprzeczność: notes={notes}"
    decomp = decompose_retrieval_uncertainty(
        np.array([0.9, 0.85]), max_score=0.9, lemma_cov=1.0,
        conflict_count=len(suppressed), conflict_strength=1.0, gate_threshold=0.40,
    )
    assert decomp.u_contra_nats > 0.0
    assert decomp.decision_state == "CONFLICT_ESCALATE"
    voc = allocate_compute_voc(
        max_cpof_severity=0.0, is_causal_or_mod=False, decision_state=decomp.decision_state,
        u_epist_nats=decomp.u_epist_nats, u_contra_nats=decomp.u_contra_nats,
        u_alea_nats=decomp.u_alea_nats, base_token_budget=1500, configured_mcts_sims=128,
    )
    assert voc.mcts_simulations > 0, "CONFLICT_ESCALATE musi realnie planować MCTS"
    skip = PrefetchEngine._should_skip_compact_sys2(
        selected=[_rec_a()], has_direct_conflict=True, is_causal_voc=False, cpof_cnt=0,
        max_sev_voc=0.0, u_contra_nats=decomp.u_contra_nats, u_epist_nats=decomp.u_epist_nats,
        top1_score=0.95, regime_label="STANDARD",
    )
    assert skip is False, "przy konflikcie nie wolno pomijać System-2"


def test_c2t1_negative_control_identical_values_zero_alarm():
    """Kontrola negatywna (anti-inversion z A1): port=8080 i port=8080 -> zero alarmu."""
    _sel, _score, notes, suppressed = EpistemicCoherenceWitness.admit_coherent_winners(
        [_rec_a(), _rec_b("8080")], arbiter=ConflictArbiter(),
    )
    assert len(suppressed) == 0, f"fałszywa sprzeczność na identycznych wartościach: {suppressed} {notes}"
    decomp = decompose_retrieval_uncertainty(
        np.array([0.9, 0.9]), max_score=0.9, lemma_cov=1.0,
        conflict_count=len(suppressed), conflict_strength=1.0, gate_threshold=0.40,
    )
    assert decomp.u_contra_nats == 0.0
    assert decomp.decision_state != "CONFLICT_ESCALATE"


def test_c2t1_knapsack_keeps_both_conflicting_beliefs():
    """Dedup knapsacka nie łączy różnych wartości na tym samym slocie — oba przekonania zostają."""
    deduped = knapsack_semantic_dedup([_rec_a(), _rec_b()])
    assert len(deduped) == 2, "knapsack_semantic_dedup cicho kasuje sprzeczny fakt"
    packed = pack_knapsack_01([_rec_a(), _rec_b()], budget=1500, query="gateway port")
    vals = {str(r.get("object", r.get("value", ""))) for r in packed}
    assert {"8080", "9090"} <= vals, "pack_knapsack_01 gubi sprzeczne przekonanie"


def test_c2t1_knapsack_still_dedups_identical_values():
    """Kontrola: identyczne wartości na wspólnym slocie nadal się scalają."""
    assert len(knapsack_semantic_dedup([_rec_a(), _rec_b("8080")])) == 1


# --------------------------------------------------------------------------- C2-T2


def _gate_stub() -> types.SimpleNamespace:
    return types.SimpleNamespace(
        threshold=0.40, prior_threshold=0.40, top_score=0.9,
        threshold_selection_reason="prior", reason="accepted",
    )


def _voc_planned(mcts: int = 128):
    return allocate_compute_voc(
        max_cpof_severity=0.0, is_causal_or_mod=False, decision_state="CONFLICT_ESCALATE",
        u_epist_nats=0.2, u_contra_nats=2.0, u_alea_nats=0.1,
        base_token_budget=1500, configured_mcts_sims=mcts,
    )


def _unc_no_conflict():
    return decompose_retrieval_uncertainty(
        np.array([0.9]), max_score=0.9, lemma_cov=1.0, gate_threshold=0.40,
    )


def test_c2t2_emit_accepted_reports_zero_mcts_when_plan_none():
    """system2_plan is None => mcts_simulations == 0 (nigdy plan jako wykonanie)."""
    res = PrefetchEngine._emit_accepted(
        "gateway port", [_rec_a()], [], _gate_stub(), "soa", [], {}, 1500, 100,
        system2_plan=None, unc_decomp=_unc_no_conflict(), voc_budget=_voc_planned(128),
    )
    diag = res.pool_diagnostics
    assert diag["mcts_simulations"] == 0, "zaplanowany budżet MCTS raportowany jako wykonany"
    assert diag["mcts_max_depth"] == 0


def test_c2t2_emit_accepted_reports_plan_when_present():
    """Kontrola: realnie wykonany plan raportuje swoje symulacje (brak zaniżania prawdy)."""
    plan = types.SimpleNamespace(tree_simulations=7, max_depth=3)
    res = PrefetchEngine._emit_accepted(
        "gateway port", [_rec_a()], [], _gate_stub(), "soa", [], {}, 1500, 100,
        system2_plan=plan, unc_decomp=_unc_no_conflict(), voc_budget=_voc_planned(128),
    )
    assert res.pool_diagnostics["mcts_simulations"] == 7


def test_c2t2_s2e_does_not_cool_entities_under_conflict_escalate():
    engine = types.SimpleNamespace(active_sensing=ActiveSensingEngine())
    res = RecallReceipt(
        status="ok", query="q",
        records=(_rec_a(), _rec("fact:svc:alpha:port", "svc:alpha", "9090")),
        skipped=False, decision_state="CONFLICT_ESCALATE",
    )
    PrefetchEngine()._s2e_confirm(res, engine)
    as_eng = engine.active_sensing
    assert as_eng._entity_successes.get("svc:gateway:primary", 0) == 0
    assert as_eng._entity_coolings.get("svc:alpha", 1.0) == 1.0, "S2E chłodzi encje objęte konfliktem"


def test_c2t2_s2e_does_not_cool_on_skipped_response():
    engine = types.SimpleNamespace(active_sensing=ActiveSensingEngine())
    res = RecallReceipt(
        status="ok", query="q",
        records=(_rec("fact:svc:beta:port", "svc:beta", "8080"),), skipped=True, decision_state="ADMIT",
    )
    PrefetchEngine()._s2e_confirm(res, engine)
    assert engine.active_sensing._entity_successes.get("svc:beta", 0) == 0


def test_c2t2_s2e_cools_admitted_non_conflict_records():
    """Kontrola pozytywna: zwykły admitted recall wciąż chłodzi (producer S2E żyje)."""
    engine = types.SimpleNamespace(active_sensing=ActiveSensingEngine())
    res = RecallReceipt(
        status="ok", query="q",
        records=(_rec("fact:svc:gamma:port", "svc:gamma", "8080"),), skipped=False, decision_state="ADMIT",
    )
    PrefetchEngine()._s2e_confirm(res, engine)
    assert engine.active_sensing._entity_successes.get("svc:gamma", 0) >= 1


def test_c2t2_dedup_tombstone_checks_canonical_key():
    """subject != key: tombstone weryfikowany po kanonicznym kluczu rekordu."""
    tmp = _new_tmpdir("c2t2_dedup_")
    kv = VerifiedKVStore(str(tmp / "dedup.db"))
    kv.set_sync("user", "session-entity", 1.0, {}, reason="seed")
    kv.set_sync("fact:alpha:port", "8080", 1.0, {"epistemic_status": "superseded"}, reason="supersede")
    assert _kv_state_is_superseded(kv.get_sync("fact:alpha:port"))
    rec = {"subject": "user", "key": "fact:alpha:port", "object": "8080"}
    pre = PrefetchEngine()
    dedup_key = "edge port||c2_sess||5||1500||"
    pre._dedup_cache[dedup_key] = (
        time.monotonic() - 0.01,
        is_hipporag_enabled(),
        RecallReceipt(status="ok", query="edge port", records=(rec,)),
    )
    out = pre._check_dedup("edge port", "c2_sess", 5, 1500, False, eff_kv=kv)
    assert not (out and out.details.get("dedup_hit")), "dedup serwuje unieważniony fakt (probe po subject)"


def test_c2t2_hermes_root_delegates_to_resolve_hermes_home():
    override = _new_tmpdir("c2t2_hermeshome_")
    old = os.environ.get("HERMES_HOME")
    try:
        os.environ["HERMES_HOME"] = str(override)
        assert str(_hermes_root()) == str(resolve_hermes_home())
    finally:
        if old is None:
            os.environ.pop("HERMES_HOME", None)
        else:
            os.environ["HERMES_HOME"] = old


# --------------------------------------------------------------------------- C2-T3


def test_c2t3_numeric_range_no_fallthrough_to_critical():
    eng = ActiveSensingEngine()
    eng.register_expectation(PredictionCheck(
        check_id="c2r", target_entity="svc:alpha", expected_predicate="latency_ms",
        expected_value="10..20", check_type="numeric_range",
    ))
    assert eng.detect_discrepancy("svc:alpha", "latency_ms", "15") is None, (
        "in-range wpada w exact-match fall-through (fałszywy CRITICAL)"
    )
    err = eng.detect_discrepancy("svc:alpha", "latency_ms", "25")
    assert err is not None


def test_c2t3_tolerance_no_fallthrough_to_critical():
    eng = ActiveSensingEngine()
    eng.register_expectation(PredictionCheck(
        check_id="c2t", target_entity="svc:beta", expected_predicate="load",
        expected_value="10.0", tolerance=0.5,
    ))
    assert eng.detect_discrepancy("svc:beta", "load", "10.2") is None, (
        "w tolerancji wpada w exact-match fall-through (fałszywy CRITICAL)"
    )
    assert eng.detect_discrepancy("svc:beta", "load", "11.5") is not None


def test_c2t3_execute_sensing_none_expected_no_fake_critical():
    """expected_value=None bez zarejestrowanego oczekiwania: brak porównania ze stringiem 'None'."""
    pc = PredictiveCoder(active_sensing=ActiveSensingEngine())
    resp = asyncio.run(pc.execute_sensing(
        {"target_entity": "svc:delta", "observed_value": "42.0", "expected_value": None}
    ))
    assert not resp.get("has_error"), f"fałszywy CRITICAL na expected=None: {resp}"
    assert str(resp.get("severity") or "NONE").upper() == "NONE"


def test_c2t3_explicit_temperature_actually_cools():
    eng = ActiveSensingEngine()
    eng.set_entity_temperature("svc:alpha", 0.8, persist=False)
    assert eng.get_entity_temperature("svc:alpha") == pytest.approx(0.8, abs=1e-9)
    eng.record_success("svc:alpha", persist=False)
    after = eng.get_entity_temperature("svc:alpha")
    assert after < 0.8, f"record_success nie stygnie jawnej temperatury ({after})"
    eng.cool_entity("svc:alpha", 0.5, persist=False)
    after2 = eng.get_entity_temperature("svc:alpha")
    assert after2 < after, f"cool_entity nie stygnie jawnej temperatury ({after2})"


def test_c2t3_record_action_outcome_matches_latest_commitment_for_action():
    eng = ActiveSensingEngine()
    for pid, act, ts in (("plan-old", "restart", 1.0), ("plan-new", "restart", 2.0), ("plan-scale", "scale_up", 3.0)):
        eng.register_prediction_commitment(PredictionCommitment(
            plan_id=pid, entity="svc:alpha", chosen_action=act,
            predicted_G=-1.0, predicted_hazard=0.2, predicted_latent=(0.1,) * 32, timestamp=ts,
        ))
    out = eng.record_action_outcome("", "timeout", False, 1.0, action="restart")
    assert out.plan_id == "plan-new", f"brak dopasowania najnowszego commitment dla 'restart': {out.plan_id!r}"


def test_c2t3_jepa_w_s_norm_stays_bounded_over_repeated_failures():
    engine = types.SimpleNamespace(latent=JEPALatentBuffer(), active_sensing=ActiveSensingEngine())
    as_eng = engine.active_sensing
    as_eng.register_prediction_commitment(PredictionCommitment(
        plan_id="plan-loop", entity="svc:epsilon", chosen_action="restart",
        predicted_G=-1.0, predicted_hazard=0.2, predicted_latent=(0.1,) * 32, timestamp=1.0,
    ))
    for _ in range(200):
        as_eng.record_action_outcome("plan-loop", "timeout", False, 1.0, action="restart", engine=engine)
    norm = float(np.linalg.norm(np.asarray(engine.latent.w_s, dtype=np.float64)))
    cap = 1.5 * math.sqrt(engine.latent.state_dim)
    assert norm <= cap + 1e-3, f"norma lat.w_s eksploduje bez ograniczenia: {norm} > cap {cap}"


def test_c2t3_extraction_prompt_has_no_user_pii():
    prompt = str(OmniRouteShadowWorker.EXTRACTION_SYSTEM_PROMPT).lower()
    real_user = os.environ.get("USER", "").strip().lower()  # pii-gate: zero loginów w source
    needle = f"user:nickname:{real_user}" if real_user else ""
    assert not needle or needle not in prompt, "PII użytkownika w prompt ekstrakcji"
