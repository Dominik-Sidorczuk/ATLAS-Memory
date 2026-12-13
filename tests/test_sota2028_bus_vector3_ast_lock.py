"""Vector 3/3 AST Lock, Ledger Zero & Wire-Only Shell verification tests.

Verifies:
1. Mutation tests proving ALL 6 AST bus rules (Rules 11-16) catch synthetic violations:
   - Rule 11 (``status_string_bypass``)
   - Rule 12 (``untyped_edge_tuple``)
   - Rule 13 (``hot_path_pingpong``)
   - Rule 14 (``raw_vector_truncation``)
   - Rule 15 (``domain_dict_contract``)
   - Rule 16 (``dead_bus_symbol``)
2. Every exported ``msgspec.Struct`` in ``spec/bus.py`` enforces ``forbid_unknown_fields=True``.
3. ``SOTA2028_RESIDUAL_LEDGER`` is physically deleted and all 16 AST purity rules pass on ``src/atlas_memory``.
4. Isolated E2E probe in ``/tmp`` exercising Control Plane -> Data Plane -> Sleep -> SOP bake
   -> ``atlas_ds_cli.py run`` & ``diff`` under ``pixi run -e eda python -W error::RuntimeWarning``.
"""
from __future__ import annotations

import asyncio
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import types
from typing import Any

import msgspec
import pyarrow as pa
import pytest

from atlas_memory.cognition.read_pipeline import PrefetchEngine
from atlas_memory.cognition.sleep_pipeline import MemoryAuditor
from atlas_memory.cognition.sop_baker import SleepBaker, compile_and_register_sop
from atlas_memory.math.causal_bn import compile_causal_bayes_net, evaluate_oed_observation
from atlas_memory.spec import bus as bus_mod
from atlas_memory.spec.bus import (
    BUS_TOPOLOGY,
    CausalEdge,
    ConfidenceUpdate,
    EpistemicStatus,
    OedObservationResult,
    ProceduralBakeReceipt,
    ProvenanceGrade,
    RecallReceipt,
    SleepCycleReceipt,
    WriteCommand,
    WriteReceipt,
    procedural_bake_receipt_to_wire,
)
from atlas_memory.spec.events import StateTickEvent, make_cid, make_eid
from atlas_memory.spec.models import ProcedureStep, StandardProcedure
from atlas_memory.substrate.arrow_causal import causal_edges_to_arrow
from atlas_memory.substrate.graph_store import LadybugGraphStore
from atlas_memory.substrate.kv_wal import VerifiedKVStore
from atlas_memory.substrate.vector_index import USearchVectorStore
from atlas_memory.substrate.write_path import EpistemicWritePath
from atlas_memory.telemetry.arrow_ring import UnifiedArrowRing

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
_SRC_ROOT = _REPO_ROOT / "src" / "atlas_memory"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import ast_purity  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Ledger removal & 16-rule full-spine AST lock
# ---------------------------------------------------------------------------
def test_residual_ledger_deleted_and_all_16_rules_green() -> None:
    assert not hasattr(ast_purity, "SOTA2028_RESIDUAL_LEDGER")
    assert not hasattr(ast_purity, "format_sota2028_ledger")
    assert not hasattr(ast_purity, "_ledgered_count")

    gates = ast_purity.run_all_ast_purity_gates(_SRC_ROOT)
    assert len(gates) == 16, sorted(gates.keys())
    assert "domain_dict_contract" in gates
    failures = {rule: errs for rule, errs in gates.items() if errs}
    assert not failures, f"AST purity failures detected: {failures}"


# ---------------------------------------------------------------------------
# 2. Mutation tests for Rules 11-16
# ---------------------------------------------------------------------------
def test_mutation_rules_11_through_16_catch_regressions(tmp_path: pathlib.Path) -> None:
    # Rule 11: status_string_bypass
    r11 = ast_purity.scan_status_string_bypass_source(
        'def check(rec):\n    return rec.get("epistemic_status") == "suspended"\n',
        "cognition/mod.py",
    )
    assert r11, "Rule 11 failed to catch raw epistemic_status string comparison"

    # Rule 12: untyped_edge_tuple
    r12 = ast_purity.scan_untyped_edge_tuple_source(
        "def push(edges: list[tuple[str, str, str, float]]) -> None:\n    return None\n",
        "cognition/mod.py",
    )
    assert len(r12) == 1, r12

    # Rule 13: hot_path_pingpong
    r13 = ast_purity.scan_hot_path_pingpong_source(
        "def step(vec, obj):\n    return vec.tolist(), obj.model_dump()\n",
        "math/mod.py",
    )
    assert len(r13) == 2, r13

    # Rule 14: raw_vector_truncation
    r14 = ast_purity.scan_raw_vector_truncation_source(
        "def proj(v):\n    return v[:32], v[:64]\n",
        "substrate/mod.py",
    )
    assert len(r14) == 2, r14

    # Rule 15: domain_dict_contract (public vs wire/boundary/private/runtime)
    bad_r15 = (
        "def bad_dict(payload: dict[str, Any]) -> dict[str, Any]:\n"
        "    return payload\n\n"
        "def bad_tuple(rows: Sequence[tuple[Any, ...]]) -> None:\n"
        "    return None\n\n"
        "def to_wire(payload: dict[str, Any]) -> dict[str, Any]:\n"
        "    return payload\n\n"
        "def codec_to_wire(payload: dict[str, Any]) -> dict[str, Any]:\n"
        "    return payload\n\n"
        "def load_row(conn) -> dict[str, Any]:  # Boundary I/O: SQLite decoder\n"
        "    return {}\n\n"
        "def _private(payload: dict[str, Any]) -> dict[str, Any]:\n"
        "    return payload\n\n"
        "def typed_ok(x: dict[str, float]) -> dict[str, int]:\n"
        "    return {'a': int(x.get('a', 0))}\n"
    )
    hits_r15 = ast_purity.scan_domain_dict_contract_source(bad_r15, "cognition/mod.py")
    assert len(hits_r15) == 2, hits_r15
    assert "bad_dict" in hits_r15[0] and "bad_tuple" in hits_r15[1]
    assert ast_purity.scan_domain_dict_contract_source(bad_r15, "runtime/rpc.py") == []

    # Rule 16: dead_bus_symbol
    fake_src = tmp_path / "src" / "atlas_memory"
    (fake_src / "spec").mkdir(parents=True)
    (fake_src / "substrate").mkdir(parents=True)
    (fake_src / "cognition").mkdir(parents=True)
    (fake_src / "spec" / "bus.py").write_text(
        "LIVE_CONST = 1\nPHANTOM_CONST = 2\n__all__ = ['LIVE_CONST', 'PHANTOM_CONST']\n",
        encoding="utf-8",
    )
    (fake_src / "substrate" / "arrow_causal.py").write_text("__all__ = []\n", encoding="utf-8")
    (fake_src / "cognition" / "consumer.py").write_text(
        "from atlas_memory.spec.bus import LIVE_CONST\nX = LIVE_CONST\n",
        encoding="utf-8",
    )
    r16 = ast_purity.scan_dead_bus_symbols(fake_src)
    assert len(r16) == 1 and "PHANTOM_CONST" in r16[0], r16


# ---------------------------------------------------------------------------
# 3. Control Plane forbid_unknown_fields=True across all spec/bus.py structs
# ---------------------------------------------------------------------------
def test_all_bus_structs_enforce_forbid_unknown_fields() -> None:
    sample_required: dict[type[msgspec.Struct], dict[str, Any]] = {
        bus_mod.BusTopology: {},
        bus_mod.CausalEdge: {"source": "a", "target": "b"},
        bus_mod.ConfidenceUpdate: {"key": "fact:tank:ph", "confidence": 0.9},
        bus_mod.WriteCommand: {"key": "fact:tank:ph"},
        bus_mod.WriteReceipt: {"status": "ok", "key": "fact:tank:ph", "persisted": True},
        bus_mod.CausalQueryResult: {"status": "ok", "target": "temp"},
        bus_mod.OedObservationResult: {"status": "ok", "target": "temp", "probe": "ph"},
        bus_mod.OedProbeRecommendation: {"probe": "ph", "target": "temp"},
        bus_mod.RecallHit: {"key": "fact:tank:ph"},
        bus_mod.RecallReceipt: {"status": "ok", "query": "ph"},
        bus_mod.SleepCycleReceipt: {"status": "ok"},
        bus_mod.ProceduralBakeReceipt: {"status": "ok", "procedure_id": "sop_1"},
        bus_mod.SmtClaim: {"key": "fact:tank:ph", "var_scope": "tank", "kind": "observation"},
    }
    exported_structs = [
        getattr(bus_mod, name)
        for name in bus_mod.__all__
        if isinstance(getattr(bus_mod, name), type) and issubclass(getattr(bus_mod, name), msgspec.Struct)
    ]
    assert exported_structs
    for cls in exported_structs:
        assert cls in sample_required, f"Missing sample payload for exported bus struct {cls.__name__}"
        assert cls.__struct_config__.forbid_unknown_fields is True, (
            f"{cls.__name__} must set forbid_unknown_fields=True"
        )
        valid_payload = dict(sample_required[cls])
        inst = msgspec.convert(valid_payload, cls)
        assert isinstance(inst, cls)
        with pytest.raises(msgspec.ValidationError):
            msgspec.convert({**valid_payload, "__unknown_field_probe__": "reject_me"}, cls)


# ---------------------------------------------------------------------------
# 4. Isolated E2E probe -> atlas_ds_cli.py run & diff (zero ~/.hermes/ writes)
# ---------------------------------------------------------------------------
def test_isolated_e2e_bus_and_ds_pipeline_eda_env(tmp_path: pathlib.Path) -> None:
    e2e_dir = pathlib.Path(tempfile.mkdtemp(prefix="atlas_transcendence_e2e_"))
    try:
        db_path = e2e_dir / "atlas.db"
        audit_db = e2e_dir / "atlas_audit.db"
        vec_dir = e2e_dir / "qdrant"
        graph_dir = e2e_dir / "ladybug"
        tel_dir = e2e_dir / "telemetry"
        tel_dir.mkdir(parents=True, exist_ok=True)
        out_a = e2e_dir / "ds_out_a"
        out_b = e2e_dir / "ds_out_b"

        kv = VerifiedKVStore(db_path=str(db_path), audit_db_path=str(audit_db))
        gs = LadybugGraphStore(db_path=str(graph_dir))
        vec = USearchVectorStore(location=str(vec_dir), dimension=BUS_TOPOLOGY.STIEFEL_DIM)
        ring = UnifiedArrowRing(capacity=1024)
        try:
            wp = EpistemicWritePath(kv_store=kv, graph_store=gs, vector_store=vec)

            # 30 unique writes
            for i in range(30):
                wr = wp.write_command(
                    WriteCommand(
                        key=f"fact:e2e:sensor_{i}",
                        value=f"Sensor {i} reading nominal stability value {10 + i}",
                        confidence=0.85,
                        source_type="user_explicit",
                        reason="e2e_seed",
                    )
                )
                assert isinstance(wr, WriteReceipt) and wr.persisted is True

            # 20 duplicate writes -> idempotent_noop
            for i in range(20):
                dup = wp.write_command(
                    WriteCommand(
                        key=f"fact:e2e:sensor_{i}",
                        value=f"Sensor {i} reading nominal stability value {10 + i}",
                        confidence=0.85,
                        source_type="user_explicit",
                        reason="e2e_dup",
                    )
                )
                assert dup.persisted is False and dup.action == "idempotent_noop"

            # Downward ConfidenceUpdate
            cu = wp.apply_confidence_update(
                ConfidenceUpdate(key="fact:e2e:sensor_0", confidence=0.45, delta=-0.40, reason="e2e_downgrade")
            )
            assert isinstance(cu, WriteReceipt)

            # Z3 UNSAT rejection (two colliding normative constraints sharing smt_var)
            wp.write_command(WriteCommand(key="rule:e2e:limit", value="<= 10 mg/l", confidence=0.95, source_type="user_explicit", metadata={"smt_var": "e2e:limit"}))
            unsat = wp.write_command(WriteCommand(key="rule:e2e:limit_over", value=">= 25 mg/l", confidence=0.90, source_type="agent_inference", metadata={"smt_var": "e2e:limit"}))
            assert isinstance(unsat, WriteReceipt) and not unsat.persisted and unsat.reason == "z3_constraint_unsat" and unsat.details.get("smt_unsat_triggered") is True

            # Suspend & Unseal cycle
            wp.suspend("fact:e2e:sensor_1", reason="epoche_check")
            assert str(((kv.get_sync("fact:e2e:sensor_1") or {}).get("metadata") or {}).get("epistemic_status")) == EpistemicStatus.SUSPENDED.value
            wp.unseal("fact:e2e:sensor_1", reason="reverified")
            assert str(((kv.get_sync("fact:e2e:sensor_1") or {}).get("metadata") or {}).get("epistemic_status")) == EpistemicStatus.ACTIVE.value

            # 10 queries -> RecallReceipt
            pe = PrefetchEngine(engine=types.SimpleNamespace(kv=kv, graph=gs, vector_store=vec, write_path=wp))
            for q_idx in range(10):
                rec_rcpt = asyncio.run(pe.execute({"query": f"Sensor {q_idx} nominal stability", "force": True, "limit": 5}))
                assert isinstance(rec_rcpt, RecallReceipt) and rec_rcpt.status == "ok"

            # OED observation -> OedObservationResult
            edge_tbl = causal_edges_to_arrow([
                CausalEdge(source="PumpPressure", target="TankFlow", weight=0.85, predicate="CAUSES"),
                CausalEdge(source="TankFlow", target="OxygenLevel", weight=0.80, predicate="CAUSES"),
            ])
            assert isinstance(edge_tbl, pa.Table)
            bn = compile_causal_bayes_net(edge_tbl)
            oed_res = evaluate_oed_observation(bn, "OxygenLevel", "PumpPressure", 1)
            assert isinstance(oed_res, OedObservationResult) and oed_res.status == "ok"

            # Sleep cycles (active + second cycle) -> SleepCycleReceipt
            aud = MemoryAuditor(gs, kv, vec, write_path=wp)
            sl_1 = asyncio.run(aud.run_sleep_cycle_consolidation())
            assert isinstance(sl_1, SleepCycleReceipt)
            sl_2 = asyncio.run(aud.run_sleep_cycle_consolidation())
            assert isinstance(sl_2, SleepCycleReceipt)

            # SOP bake + skill compile -> ProceduralBakeReceipt
            baker = SleepBaker()
            baker.engine = types.SimpleNamespace(kv=kv, graph=gs, vector_store=vec, write_path=wp)
            baker.write_path = wp
            proc = StandardProcedure(
                procedure_id="sop_e2e_v3",
                name="SOP: E2E Pipe",
                steps=[
                    ProcedureStep(tool_name="atlas_recall", parameters={"query": "sensor"}, step_id=0),
                    ProcedureStep(tool_name="atlas_stats", parameters={}, step_id=1),
                ],
                success_rate=1.0,
                invocations_count=5,
                signature="atlas_recall->atlas_stats",
                provenance_grade=ProvenanceGrade.PROCEDURAL_BAKED,
            )
            bake_rcpt = asyncio.run(baker.bake_into_sop(proc, kv_store=kv, vector_store=vec, write_path=wp))
            assert isinstance(bake_rcpt, ProceduralBakeReceipt)
            skill_rcpt = compile_and_register_sop(proc, hermes_skills_root=e2e_dir / "skills")
            assert isinstance(skill_rcpt, ProceduralBakeReceipt)
            bake_wire = procedural_bake_receipt_to_wire(bake_rcpt)
            assert "procedure_id" in bake_wire

            # Log isolated state ticks directly via UnifiedArrowRing -> Parquet
            for idx in range(12):
                ring.record_typed_event(
                    StateTickEvent(
                        eid=make_eid(),
                        cid=make_cid(),
                        ttt_step=idx + 1,
                        free_energy_nats=0.4 + 0.02 * idx,
                        jepa_cosine_dist=0.2,
                        effective_rank=4.0,
                        coh_l0_l1=0.85,
                    )
                )
            ring.compact_to_parquet(tel_dir)
        finally:
            gs.close()
            kv.close_sync()

        pixi_bin = shutil.which("pixi") or str(pathlib.Path.home() / ".pixi" / "bin" / "pixi")
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["ATLAS_DIR"] = str(e2e_dir)
        env["HERMES_HOME"] = str(e2e_dir)
        env["TMPDIR"] = env.get("TMPDIR") or "/tmp/atlas_m1_long_tmpdir_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
        pathlib.Path(env["TMPDIR"]).mkdir(parents=True, exist_ok=True)

        run_cmd = [
            pixi_bin, "run", "-e", "eda", "python", "-W", "error::RuntimeWarning",
            str(_SCRIPTS_DIR / "atlas_ds_cli.py"), "run",
            "--metrics-path", str(tel_dir),
            "--db", str(db_path),
            "--audit-db", str(audit_db),
            "--ladybug-dir", str(graph_dir),
            "--vec-db", str(vec_dir / "metadata.sqlite"),
            "--mnemosyne-db", str(e2e_dir / "mnemosyne_absent.db"),
            "--out-dir", str(out_a),
            "--no-plots",
        ]
        res_run = subprocess.run(run_cmd, cwd=str(_REPO_ROOT), env=env, capture_output=True, text=True, check=False)
        assert res_run.returncode == 0, f"atlas_ds_cli run failed:\nSTDOUT:\n{res_run.stdout}\nSTDERR:\n{res_run.stderr}"
        contract_a = out_a / "ds_contract.json"
        assert contract_a.is_file()

        ro_baseline = pathlib.Path.home() / ".hermes" / "atlas" / "reports" / "ds_20261209_133359_waveC48h" / "ds_contract.json"
        if ro_baseline.is_file():
            contract_b = ro_baseline
        else:
            run_cmd_b = [*run_cmd[:-3], "--out-dir", str(out_b), "--no-plots"]
            res_run_b = subprocess.run(run_cmd_b, cwd=str(_REPO_ROOT), env=env, capture_output=True, text=True, check=False)
            assert res_run_b.returncode == 0, f"atlas_ds_cli synthetic baseline run failed:\n{res_run_b.stderr}"
            contract_b = out_b / "ds_contract.json"

        diff_md = e2e_dir / "ds_diff.md"
        diff_json = e2e_dir / "ds_diff.json"
        diff_cmd = [
            pixi_bin, "run", "-e", "eda", "python", "-W", "error::RuntimeWarning",
            str(_SCRIPTS_DIR / "atlas_ds_cli.py"), "diff",
            str(contract_b), str(contract_a),
            "--out", str(diff_md),
            "--json-out", str(diff_json),
        ]
        res_diff = subprocess.run(diff_cmd, cwd=str(_REPO_ROOT), env=env, capture_output=True, text=True, check=False)
        assert res_diff.returncode == 0, f"atlas_ds_cli diff failed:\nSTDOUT:\n{res_diff.stdout}\nSTDERR:\n{res_diff.stderr}"
        assert diff_md.is_file() and diff_json.is_file()
    finally:
        shutil.rmtree(e2e_dir, ignore_errors=True)
