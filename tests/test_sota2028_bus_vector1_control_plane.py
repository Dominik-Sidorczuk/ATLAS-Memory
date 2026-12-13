"""Vector 1/3 control-plane sovereignty & AST gate tests (real stores in tmp_path).

Verifies:
1. AST Purity Gate closures & Rules 11, 12, 16 reject intentional violations:
   - Rule 11 (``status_string_bypass``) in math/substrate/cognition
   - Rule 12 (``untyped_edge_tuple``) 4-tuple edge annotations across src/
   - Rule 16 (``dead_bus_symbol``) unreferenced exports in spec/bus.py or substrate/arrow_causal.py
   - Closing ``:566`` dict parameter-annotation exemption in ``analyze_sota2028_source``
2. Real ``tmp_path`` control-plane contracts:
   - ``WriteCommand -> WriteReceipt`` and wire conversion only via ``write_receipt_to_wire``
   - ``ConflictArbiter -> check_consistency_smt`` operating natively on ``tuple[SmtClaim, ...]``
   - ``ConfidenceUpdate`` single-owner mutation of ``confidence`` and ``source_trust``
   - ``EpistemicStatus`` vs ``ProvenanceGrade`` disjointness in ``StandardProcedure`` / ``sop_baker``
   - ``LatentMCTSPlanner`` blocking ``EpistemicStatus.SUSPENDED`` procedures
   - ``VerifiedKVStore.export_snapshot_arrow`` matching ``KV_SNAPSHOT_ARROW_SCHEMA``
   - ``CausalEdge`` + ``causal_edges_to_arrow`` / ``causal_edges_from_arrow`` preserving ``INHIBITS -> -1``
"""
from __future__ import annotations

import asyncio
import pathlib
import sys

import pyarrow as pa
import pytest

from atlas_memory.cognition.arbiter import ConflictArbiter
from atlas_memory.cognition.sop_baker import _distill_sop_payload
from atlas_memory.math.mcts import LatentMCTSPlanner
from atlas_memory.math.symbolic import check_consistency_smt
from atlas_memory.spec.bus import (
    BUS_TOPOLOGY,
    BusTopology,
    CausalEdge,
    ConfidenceUpdate,
    EpistemicStatus,
    ProvenanceGrade,
    SmtClaim,
    WriteCommand,
    WriteReceipt,
    write_receipt_to_wire,
)
from atlas_memory.spec.models import ProcedureStep, StandardProcedure
from atlas_memory.substrate.arrow_causal import (
    CAUSAL_EDGE_ARROW_SCHEMA,
    KV_SNAPSHOT_ARROW_SCHEMA,
    causal_edges_from_arrow,
    causal_edges_to_arrow,
)
from atlas_memory.substrate.kv_wal import VerifiedKVStore
from atlas_memory.substrate.vector_index import USearchVectorStore
from atlas_memory.substrate.write_path import EpistemicWritePath

_SCRIPTS_DIR = pathlib.Path(__file__).resolve().parents[1] / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import ast_purity  # noqa: E402


def _make_stores(tmp_path: pathlib.Path) -> tuple[VerifiedKVStore, USearchVectorStore, EpistemicWritePath]:
    kv = VerifiedKVStore(
        db_path=str(tmp_path / "vec1_kv.db"),
        audit_db_path=str(tmp_path / "vec1_audit.db"),
    )
    vec = USearchVectorStore(location=str(tmp_path / "vec1_vec"), dimension=BUS_TOPOLOGY.STIEFEL_DIM)
    return kv, vec, EpistemicWritePath(kv_store=kv, vector_store=vec)


# ---------------------------------------------------------------------------
# AST Purity Gate mutation tests (Rules 11, 12, 16, and :566 closure)
# ---------------------------------------------------------------------------
def test_ast_rule11_status_string_bypass_detects_raw_strings() -> None:
    bad_cmp = 'def check(rec):\n    return rec.get("epistemic_status") == "suspended"\n'
    hits = ast_purity.scan_status_string_bypass_source(bad_cmp, "cognition/sample.py")
    assert any("epistemic_status" in h or "suspended" in h for h in hits), hits

    bad_dict = 'def stamp():\n    return {"epistemic_status": "active"}\n'
    assert ast_purity.scan_status_string_bypass_source(bad_dict, "substrate/sample.py")

    # Wire / SQLite decoder boundaries stay outside Rule 11 domain rings
    assert ast_purity.scan_status_string_bypass_source(bad_cmp, "runtime/sample.py") == []
    assert ast_purity.scan_status_string_bypass_source(bad_cmp, "substrate/state_repo.py") == []


def test_ast_rule12_untyped_edge_tuple_detects_4tuple_only() -> None:
    bad = "def push(edges: list[tuple[str, str, str, float]]) -> None:\n    return None\n"
    hits = ast_purity.scan_untyped_edge_tuple_source(bad, "cognition/sample.py")
    assert len(hits) == 1

    good_3tuple = "def rank(scores: list[tuple[str, str, float]]) -> None:\n    return None\n"
    assert ast_purity.scan_untyped_edge_tuple_source(good_3tuple, "math/sample.py") == []


def test_ast_rule16_dead_bus_symbol_detects_unreferenced_export(tmp_path: pathlib.Path) -> None:
    src_root = tmp_path / "src" / "atlas_memory"
    (src_root / "spec").mkdir(parents=True)
    (src_root / "substrate").mkdir(parents=True)
    (src_root / "cognition").mkdir(parents=True)
    (src_root / "spec" / "bus.py").write_text(
        'LiveSym = 1\nDeadSym = 2\n__all__ = ["LiveSym", "DeadSym"]\n',
        encoding="utf-8",
    )
    (src_root / "cognition" / "consumer.py").write_text(
        "from atlas_memory.spec.bus import LiveSym\nX = LiveSym\n",
        encoding="utf-8",
    )
    hits = ast_purity.scan_dead_bus_symbols(src_root)
    assert len(hits) == 1 and "DeadSym" in hits[0], hits


def test_ast_closes_param_annotation_dict_shotgun_exemption() -> None:
    src = "def glue(payload: dict[str, str]) -> bool:\n    return isinstance(payload, dict)\n"
    hits = ast_purity.analyze_sota2028_source(src, "cognition/sample.py")
    assert any(h["rule"] == "dict_shotgun_parse" for h in hits), hits


# ---------------------------------------------------------------------------
# End-to-End Bus Spine behavior tests (real stores in tmp_path)
# ---------------------------------------------------------------------------
def test_write_command_returns_frozen_write_receipt_and_serializes_at_wire(tmp_path: pathlib.Path) -> None:
    kv, _vec, wp = _make_stores(tmp_path)
    try:
        topo: BusTopology = BUS_TOPOLOGY
        assert topo.EMBED_DIM == 512 and topo.STIEFEL_DIM == 64 and topo.LATENT_DIM == 32
        cmd = WriteCommand(
            key="fact:v1:typed_write",
            value="ferox dosing rule",
            confidence=0.86,
            source_type="user_explicit",
            reason="vector1_test",
        )
        receipt = wp.write_command(cmd)
        assert isinstance(receipt, WriteReceipt)
        assert not isinstance(receipt, dict)
        assert receipt.status == "ok" and receipt.persisted is True
        assert receipt.key == "fact:v1:typed_write"
        assert receipt.epistemic_status is EpistemicStatus.ACTIVE

        wire = write_receipt_to_wire(receipt)
        assert isinstance(wire, dict)
        assert wire["persisted"] is True
        assert wire["epistemic_status"] == EpistemicStatus.ACTIVE.value
        assert "resolved_inquiry_count" in wire and "revision_count" in wire
    finally:
        asyncio.run(kv.close())


def test_smt_claims_unsat_only_when_active_in_symbolic_and_arbiter(tmp_path: pathlib.Path) -> None:
    # Direct symbolic kernel test on tuple[SmtClaim, ...]
    active_claims = (
        SmtClaim(
            key="rule:tank:safe",
            var_scope="dose",
            kind="constraint",
            raw_value="dose <= 10 ml",
            status=EpistemicStatus.ACTIVE,
            confidence=0.95,
        ),
    )
    incoming = SmtClaim(
        key="obs:tank:unsafe",
        var_scope="dose",
        kind="observation",
        raw_value="dose = 20 ml",
        status=EpistemicStatus.ACTIVE,
        confidence=0.80,
    )
    res_unsat = check_consistency_smt(active_claims, incoming=incoming)
    assert res_unsat.satisfiable is False
    assert "rule:tank:safe" in res_unsat.unsat_core

    superseded_claims = (
        SmtClaim(
            key="rule:tank:safe",
            var_scope="dose",
            kind="constraint",
            raw_value="dose <= 10 ml",
            status=EpistemicStatus.SUPERSEDED,
            confidence=0.95,
        ),
    )
    res_sat = check_consistency_smt(superseded_claims, incoming=incoming)
    assert res_sat.satisfiable is True

    # Real ConflictArbiter against VerifiedKVStore
    kv, _vec, wp = _make_stores(tmp_path)
    try:
        wp.write_command(
            WriteCommand(
                key="fact:policy:water_mode",
                value="limit > 10",
                confidence=0.9,
                source_type="user_explicit",
                metadata={"epistemic_status": EpistemicStatus.ACTIVE.value},
            )
        )
        arbiter = ConflictArbiter()
        kv_items = kv.get_states_sync(["fact:policy:water_mode"])
        claims = arbiter._z3_active_items(kv_items)
        assert isinstance(claims, tuple) and claims and all(isinstance(c, SmtClaim) for c in claims)
        verdict = arbiter.arbitrate(
            "fact:policy:water_mode_obs",
            "limit = 2",
            confidence=0.6,
            metadata={"source_type": "agent_inference"},
            all_kv=kv_items,
        )
        assert verdict.action == "reject"
        assert verdict.reason == "smt_unsat_conflict"
    finally:
        asyncio.run(kv.close())


def test_confidence_update_mutates_confidence_and_source_trust_single_owner(tmp_path: pathlib.Path) -> None:
    kv, _vec, wp = _make_stores(tmp_path)
    try:
        wp.write_command(
            WriteCommand(
                key="fact:trust:target",
                value="check nitrates before dosing",
                confidence=0.70,
                source_type="agent_inference",
                reason="seed_claim",
            )
        )
        before_trust = kv.get_source_trust_sync("agent_inference")
        upd = ConfidenceUpdate(
            key="fact:trust:target",
            delta=0.12,
            source_id="agent_inference",
            source_trust_outcome="corroboration",
            reason="vector1_single_owner_feedback",
            session_id="sess_v1",
            task_success=True,
        )
        receipt = wp.apply_confidence_update(upd)
        assert isinstance(receipt, WriteReceipt)
        assert receipt.persisted is True
        stored = kv.get_sync("fact:trust:target")
        assert stored is not None
        assert float(stored["confidence"]) == pytest.approx(0.82, abs=0.06)
        after_trust = kv.get_source_trust_sync("agent_inference")
        assert after_trust.corroborations >= before_trust.corroborations + 1
        assert after_trust.mean_trust >= before_trust.mean_trust
    finally:
        asyncio.run(kv.close())


def test_epistemic_status_and_provenance_grade_are_disjoint_and_mcts_blocks_suspended() -> None:
    proc = StandardProcedure(
        procedure_id="proc_v1_disjoint",
        name="Dose conditioner",
        signature="measure -> dose",
        steps=[ProcedureStep(tool_name="atlas_get", parameters={"key": "k"}, expected_outcome="ok")],
        success_rate=0.92,
        invocations_count=5,
        epistemic_status=EpistemicStatus.ACTIVE,
        provenance_grade=ProvenanceGrade.CORROBORATED_FACT,
    )
    assert proc.epistemic_status is EpistemicStatus.ACTIVE
    assert proc.provenance_grade is ProvenanceGrade.CORROBORATED_FACT
    distilled = _distill_sop_payload(proc, "hash123")
    assert distilled["epistemic_status"] == EpistemicStatus.ACTIVE.value
    assert distilled["provenance_grade"] == ProvenanceGrade.CORROBORATED_FACT.value

    suspended_proc = StandardProcedure(
        procedure_id="proc_v1_suspended",
        name="Suspended procedure",
        signature="skip",
        steps=[ProcedureStep(tool_name="atlas_get", parameters={"key": "k"}, expected_outcome="ok")],
        epistemic_status=EpistemicStatus.SUSPENDED,
        provenance_grade=ProvenanceGrade.CORROBORATED_FACT,
    )
    assert LatentMCTSPlanner._sop_is_inactive(suspended_proc) is True
    assert LatentMCTSPlanner._sop_is_inactive(proc) is False


def test_kv_snapshot_arrow_and_causal_edge_polarity_roundtrip(tmp_path: pathlib.Path) -> None:
    kv, _vec, wp = _make_stores(tmp_path)
    try:
        wp.write_command(
            WriteCommand(
                key="fact:snap:1",
                value={"metric": "gh", "deg": 15},
                confidence=0.91,
                source_type="user_explicit",
                session_id="sess_snap",
            )
        )
        tbl = kv.export_snapshot_arrow()
        assert isinstance(tbl, pa.Table)
        assert tbl.schema.equals(KV_SNAPSHOT_ARROW_SCHEMA)
        assert tbl.num_rows == 1
        assert tbl.column("key")[0].as_py() == "fact:snap:1"
        assert tbl.column("epistemic_status")[0].as_py() == EpistemicStatus.ACTIVE.value
    finally:
        asyncio.run(kv.close())

    inhibit_edge = CausalEdge(source="fosfo", target="okrzemki", weight=0.9, predicate="INHIBITS")
    assert inhibit_edge.polarity == -1
    arrow_tbl = causal_edges_to_arrow([inhibit_edge])
    assert arrow_tbl.schema.equals(CAUSAL_EDGE_ARROW_SCHEMA)
    decoded = causal_edges_from_arrow(arrow_tbl)
    assert len(decoded) == 1
    assert decoded[0].polarity == -1
    assert decoded[0].predicate == "INHIBITS"
