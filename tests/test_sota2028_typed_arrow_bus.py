"""SOTA 2028 typed-bus contract tests (RED -> GREEN).

The bus contract (``atlas_memory.spec.bus``) is the single source of truth for every
cross-module boundary: PyArrow for bulk causal/KV traffic, ``np.float32`` vectors,
frozen msgspec envelopes and one canonical ``EpistemicStatus``. These tests fail on the
loose dict/tuple boundaries and lock them down after the migration.

Zero mocks of the subsystem under test: real ``VerifiedKVStore`` / ``USearchVectorStore``
/ ``EpistemicWritePath`` / ``ActiveSensingEngine`` instances rooted in ``tmp_path``.
"""
from __future__ import annotations

import asyncio
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

from atlas_memory.math.causal_bn import (
    compile_causal_bayes_net,
    evaluate_oed_observation,
    interventional_query_do,
)
from atlas_memory.math.symbolic import check_consistency_smt
from atlas_memory.runtime.hermes_bridge import supplement_prefetch_from_mnemosyne
from atlas_memory.spec.bus import (
    CausalEdge,
    CausalQueryResult,
    EpistemicStatus,
    OedObservationResult,
    RecallHit,
    SmtClaim,
)
from atlas_memory.substrate.arrow_causal import (
    CAUSAL_EDGE_ARROW_SCHEMA,
    KV_SNAPSHOT_ARROW_SCHEMA,
    causal_edges_to_arrow,
)
from atlas_memory.substrate.kv_wal import VerifiedKVStore
from atlas_memory.substrate.vector_index import USearchVectorStore
from atlas_memory.substrate.write_path import EpistemicWritePath


def _stores(tmp_path: Path) -> tuple[VerifiedKVStore, USearchVectorStore, EpistemicWritePath]:
    kv = VerifiedKVStore(
        db_path=str(tmp_path / "bus_kv.db"),
        audit_db_path=str(tmp_path / "bus_kv_audit.db"),
    )
    vec = USearchVectorStore(location=str(tmp_path / "bus_vec"), dimension=64)
    return kv, vec, EpistemicWritePath(kv_store=kv, vector_store=vec)


def _inhibit_edges() -> pa.Table:
    return causal_edges_to_arrow(
        [
            CausalEdge(source="x", target="y", weight=0.85, predicate="INHIBITS"),
            CausalEdge(source="z", target="x", weight=0.80, predicate="CAUSES"),
        ]
    )


def _causes_edges() -> pa.Table:
    return causal_edges_to_arrow(
        [
            CausalEdge(source="x", target="y", weight=0.85, predicate="CAUSES"),
            CausalEdge(source="z", target="x", weight=0.80, predicate="CAUSES"),
        ]
    )


# ---------------------------------------------------------------- contract 1
def test_bus_c1_pa_table_compiles_and_inhibits_flips_sign() -> None:
    """The bus accepts the canonical ``pa.Table`` and INHIBITS lowers P(target)."""
    table = _inhibit_edges()
    assert table.schema.names == CAUSAL_EDGE_ARROW_SCHEMA.names
    assert table.column("polarity").to_pylist() == [-1, 1]

    bn = compile_causal_bayes_net(table)
    res = interventional_query_do(bn, {"x": 1}, "y")
    assert isinstance(res, CausalQueryResult), f"loose dict escaped the bus: {type(res).__name__}"
    assert res.status == "ok"
    assert res.do_calculus_ate is not None and res.do_calculus_ate < 0.0, (
        f"INHIBITS must lower P(y=1|do(x=1)): ate={res.do_calculus_ate}"
    )
    p_x1 = float(res.p_do)

    res_zero = interventional_query_do(bn, {"x": 0}, "y")
    assert isinstance(res_zero, CausalQueryResult)
    assert res_zero.do_calculus_ate == pytest.approx(res.do_calculus_ate, abs=1e-9), (
        "ATE must not depend on which intervention value the caller supplied"
    )
    assert res_zero.p_do_zero is not None and res_zero.p_do is not None

    bn_pos = compile_causal_bayes_net(_causes_edges())
    res_pos = interventional_query_do(bn_pos, {"x": 1}, "y")
    assert isinstance(res_pos, CausalQueryResult)
    assert res_pos.status == "ok"
    assert res_pos.do_calculus_ate is not None and res_pos.do_calculus_ate > 0.0
    assert p_x1 < float(res_pos.p_do), "INHIBITS and CAUSES cannot share the CPT direction"


def test_bus_c1_missing_nodes_are_explicit_none_not_fabricated() -> None:
    bn = compile_causal_bayes_net(_inhibit_edges())
    missing_target = interventional_query_do(bn, {"x": 1}, "nope")
    assert isinstance(missing_target, CausalQueryResult)
    assert missing_target.status == "target_not_found"
    assert missing_target.p_do is None and missing_target.do_calculus_ate is None

    missing_probe = evaluate_oed_observation(bn, "y", "nope", 1)
    assert isinstance(missing_probe, OedObservationResult)
    assert missing_probe.status == "node_not_found"
    assert missing_probe.entropy_reduction_nats is None
    assert missing_probe.entropy_reduction_ratio is None


# ---------------------------------------------------------------- contract 2
def test_bus_c2_suspend_unseal_propagates_to_every_channel(tmp_path: Path) -> None:
    """A suspended fact disappears from KV and ANN recall at once, unseal restores it."""
    kv, vec, wp = _stores(tmp_path)
    key = "bus:fact:phosphate"
    wp.write(key, "fosforany w akwarium", 0.90, {"session_id": "s1"})

    def _hits() -> list[str]:
        return [str(h.key) for h in asyncio.run(vec.search("fosforany w akwarium", session_id="s1"))]

    assert key in _hits(), "sanity: record not searchable before suspension"

    wp.suspend(key, reason="epoche")
    rec = kv.get_sync(key) or {}
    meta = rec.get("metadata") or {}
    assert str(meta.get("epistemic_status")) == EpistemicStatus.SUSPENDED.value, rec
    assert key not in _hits(), "suspended record still surfaces from ANN search"

    wp.unseal(key, reason="re-grounded")
    rec = kv.get_sync(key) or {}
    meta = rec.get("metadata") or {}
    assert str(meta.get("epistemic_status")) == EpistemicStatus.ACTIVE.value, rec
    assert key in _hits(), "unsealed record must return to the ANN channel"


def test_bus_c2_suspended_record_never_blocks_smt(tmp_path: Path) -> None:
    kv, _vec, wp = _stores(tmp_path)
    key = "bus:rule:no2"
    wp.write(key, "== 20", 0.90, {"session_id": "s1"})
    wp.suspend(key, reason="epoche")
    rec = kv.get_sync(key) or {}
    from atlas_memory.spec.bus import record_epistemic_status

    existing = (
        SmtClaim(
            key=key,
            var_scope="test",
            kind="observation",
            raw_value=str(rec.get("value") or "== 20"),
            status=record_epistemic_status(rec),
            metadata=tuple(dict(rec.get("metadata") or {}).items()),
        ),
    )
    verdict = check_consistency_smt(
        existing,
        incoming=SmtClaim(
            key="bus:rule:no2:b",
            var_scope="test",
            kind="observation",
            raw_value="== 45",
            metadata=(("smt_var", "bus:no2"),),
        ),
    )
    assert verdict.status != "UNSAT", f"suspended record still participates in SMT: {verdict.status}"


# ---------------------------------------------------------------- contract 3
def test_bus_c3_two_measurement_series_are_sat() -> None:
    existing = (
        SmtClaim(
            key="akwarium:no2",
            var_scope="test",
            kind="observation",
            raw_value="== 0.1 mg/l",
            metadata=(("smt_var", "qty:mg_per_l"),),
        ),
    )
    verdict = check_consistency_smt(
        existing,
        incoming=SmtClaim(
            key="akwarium:no3",
            var_scope="test",
            kind="observation",
            raw_value="== 15 mg/l",
            metadata=(("smt_var", "qty:mg_per_l"),),
        ),
    )
    assert verdict.satisfiable, f"different series collapsed: {verdict.status} {verdict.details}"


def test_bus_c3_two_conflicting_rules_are_unsat() -> None:
    existing = (
        SmtClaim(
            key="lesson:akwarium:no2_limit",
            var_scope="test",
            kind="constraint",
            raw_value="<= 5 mg/l",
            metadata=(("smt_var", "akwarium:no2"),),
        ),
    )
    verdict = check_consistency_smt(
        existing,
        incoming=SmtClaim(
            key="lesson:akwarium:no2_limit_2",
            var_scope="test",
            kind="constraint",
            raw_value=">= 30 mg/l",
            metadata=(("smt_var", "akwarium:no2"),),
        ),
    )
    assert verdict.status == "UNSAT", f"conflicting rules must collide: {verdict.status}"


# ---------------------------------------------------------------- contract 4
def test_bus_c4_commit_observation_closes_frontier_exactly_once(tmp_path: Path) -> None:
    from atlas_memory.cognition.active_sensing import ActiveSensingEngine
    from atlas_memory.cognition.oed_loop import close_oed_observation_for_sensing
    from atlas_memory.spec.contracts import EpistemicInquiryEnvelope

    kv, _vec, wp = _stores(tmp_path)
    sensing = ActiveSensingEngine(write_path=wp, kv_store=kv)
    sensing.open_inquiry(
        EpistemicInquiryEnvelope(
            inquiry_id="inq_bus_no2",
            uncertainty_type="EPISTEMIC_GAP",
            missing_or_conflicting_entities=("no2",),
            expected_info_gain_nats=0.4,
            disambiguating_probe="podaj no2",
            query="ile jest no2",
            created_at=time.time(),
            status="OPEN",
        )
    )
    first = close_oed_observation_for_sensing(
        sensing,
        subject="akwarium:obserwacja:no2",
        value="no2 0.4",
        confidence=0.95,
        source_id="tool_output",
        kv_store=kv,
    )
    assert isinstance(first, OedObservationResult), f"loose dict escaped the bus: {type(first).__name__}"
    assert first.closed_inquiries >= 1, first
    assert first.entropy_reduction_ratio is not None and first.entropy_reduction_ratio > 0.0, first

    second = close_oed_observation_for_sensing(
        sensing,
        subject="akwarium:obserwacja:no2",
        value="no2 0.4",
        confidence=0.95,
        source_id="tool_output",
        kv_store=kv,
    )
    assert isinstance(second, OedObservationResult)
    assert second.closed_inquiries == 0, "frontier closed more than once for one inquiry"


# ---------------------------------------------------------------- contract 5
def test_bus_c5_feedback_boost_is_applied_once(tmp_path: Path) -> None:
    """The success delta must land once, not stacked by rpc + write path."""
    kv, _vec, wp = _stores(tmp_path)
    key = "bus:fact:feedback"
    wp.write(key, "wartosc", 0.50, {"session_id": "s1"})
    stored = wp.write(key, "wartosc", 0.50, {"task_feedback": "success", "session_id": "s1"})
    rec = kv.get_sync(key) or {}
    conf = float(rec.get("confidence") or -1.0)
    assert stored.persisted, stored
    assert conf == pytest.approx(0.55, abs=1e-9), (
        f"feedback delta stacked {conf - 0.50:.4f} instead of +0.05"
    )


def test_bus_c5_confidence_drop_is_a_real_write(tmp_path: Path) -> None:
    kv, vec, wp = _stores(tmp_path)
    key = "bus:fact:drop"
    wp.write(key, "ta sama tresc", 0.85, {"session_id": "s1"})
    res = wp.write(key, "ta sama tresc", 0.65, {"session_id": "s1"})
    assert res.persisted is True, f"confidence drop mis-classified: {res.action} {res.reason}"
    assert res.action != "idempotent_noop"
    rec = kv.get_sync(key) or {}
    assert float(rec.get("confidence") or -1.0) == pytest.approx(0.65, abs=1e-9)
    hits = asyncio.run(vec.search("ta sama tresc", session_id="s1", top_k=5, min_similarity=0.0))
    match = [h for h in hits if str(h.key) == key]
    assert match, "vector channel lost the record after a confidence drop"
    assert float(match[0].confidence) == pytest.approx(0.65, abs=1e-9), (
        f"vector channel drifted: {match[0].confidence} vs KV 0.65"
    )


# ---------------------------------------------------------------- contract 6
def test_bus_c6_mnemosyne_supplements_get_unique_keys() -> None:
    contents = [
        "W akwarium okrzemki pojawily sie na szybie po slabym swietle",
        "Podmiana wody w akwarium usunela okrzemki i glony z szyby",
        "Swiatlo w akwarium dwanascie godzin zatrzymalo glony i okrzemki",
    ]

    class _Mnemo:
        def recall_records(self, query, session_id=None, top_k=4):  # noqa: ANN001, ARG002
            return tuple(RecallHit(key="", value=c) for c in contents)

    class _Provider:
        _mnemosyne = _Mnemo()
        _worker = None

        def _ensure_mnemosyne_initialized(self, session_id=None):  # noqa: ANN001, ARG002
            return None

    captured: list[dict] = []

    def _render(records, max_object_chars=1200):  # noqa: ANN001, ARG002
        captured.extend(r for r in records if isinstance(r, dict))
        return "rendered"

    supplement_prefetch_from_mnemosyne(
        _Provider(),
        query="akwarium okrzemki glony swiatlo",
        session_id="sess_bus",
        uds_res={"reason": "atlas_low_relevance", "records": []},
        render_fn=_render,
    )
    keys = [str(r.get("key") or "") for r in captured]
    assert len(keys) == 3, f"expected 3 supplements, got {keys}"
    assert all(k.startswith("mnemosyne:sup:") for k in keys), keys
    assert len(set(keys)) == 3, f"distinct records share one key: {keys}"
    assert "mnemosyne:fact:supplement" not in keys
    assert SmtClaim(key="k", var_scope="s", kind="constraint").kind == "constraint"


# ---------------------------------------------------------------- contract 7
def test_bus_c7_vectors_stay_ndarray_and_delete_is_safe(tmp_path: Path) -> None:
    vec = USearchVectorStore(location=str(tmp_path / "bus_vec7"), dimension=64)
    encoded = vec.encode("fotometr wskazuje 0.4")
    assert isinstance(encoded, np.ndarray), f"encode returned {type(encoded).__name__}, not ndarray"
    assert encoded.dtype == np.float32
    assert encoded.flags["C_CONTIGUOUS"]
    vec.upsert_sync("bus:vec7:a", encoded, {"text": "fotometr wskazuje 0.4", "session_id": "s1"})
    vec.upsert_sync("bus:vec7:b", np.ones(64, dtype=np.float32), {"text": "inne", "session_id": "s1"})
    deleted = vec.delete_by_text_sync("fotometr wskazuje 0.4")
    assert deleted == 1
    assert KV_SNAPSHOT_ARROW_SCHEMA.field("confidence").type == pa.float32()
