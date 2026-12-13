"""AGI SOTA 2028 REMEDIATION 1/4 — controller gate (RED -> GREEN).

Single mandated contract file. Authored by the controller BEFORE any src/ edit;
lanes implement to it and never edit it. Zero mocks: hand-built fixtures plus the
REAL VerifiedKVStore / EpistemicWritePath / ConflictArbiter / SleepBaker on
tmp_path only (ZERO ingerencji w ~/.hermes/ i w zywym daemonie).

Root-cause anchors on HEAD f06270a:
  C1 substrate/write_path.py:908 (+1061 prev_state read) - no content-hash no-op
     before persist_kv/audit/vector/graph; _dedup_cache (228) only ever cleared (271,277).
  C2 cognition/ingest.py:1011-1035 episodic_memory rows are stamped
     AGENT_INFERENCE; runtime/rpc.py:645 rebuilds MnemosyneIngestEngine per call;
     no ephemeral-noise filter; no cooperative yield inside the batch loop.
  C3 cognition/sleep_pipeline.py:1039 lesson value embeds a volatile
     ``(delta_G=...)`` provenance float; math/symbolic.py:263 lifts it into a
     global ``var:delta_g`` linear equality -> unrelated lessons collide -> Z3
     UNSAT -> the producer retries every sleep cycle (2002 blocks).
  C4 cognition/sop_baker.py:1592-1613 bakes raw steps_dump + procedure.metadata
     (8-36 KB, raw transcript markers) with no source_type -> H3 raw_chat share.

Contract (exact, implemented by the lanes):
  C1  wp.write() with an identical normalized payload for an active key returns
      {"status": "no_op", "action": "idempotent_noop", "persisted": False} and
      performs ZERO sqlite WAL/audit/vector/graph writes. Changed payload writes.
  C2  ingester.sync_into_atlas_engine(engine) run twice on the same Mnemosyne db:
      2nd run ingests 0 new records in < 20 ms; every ingested KV record carries
      metadata["source"] == "mnemosyne_ingest"; keys matching the ephemeral noise
      prefixes are never written.
  C3  a lesson provenance float ``delta_G=`` is NOT lifted into a Z3 linear
      constraint variable; a genuine physical contradiction is still blocked
      (status "rejected", smt_unsat_triggered True).
  C4  bake_into_sop() stores <= 2048 B of serialized value, no [USER]/[ASSISTANT]
      raw-chat markers, metadata source == "sleep_baking", origin == "sop_baker";
      a second bake of the same procedure writes nothing new.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import time
from pathlib import Path
from typing import Any

from atlas_memory.cognition.arbiter import ConflictArbiter
from atlas_memory.cognition.ingest import MnemosyneIngestEngine
from atlas_memory.cognition.sop_baker import SleepBaker
from atlas_memory.cognition.write_pipeline import arbitrate_epistemic_conflict
from atlas_memory.math.symbolic import extract_smt_constraints_nl
from atlas_memory.spec.models import ProcedureStep, StandardProcedure
from atlas_memory.substrate.kv_wal import VerifiedKVStore
from atlas_memory.substrate.write_path import EpistemicWritePath


def test_c5_rpc_bool_flags_parse_wire_false_as_false() -> None:
    """`"false"` / `"0"` / `"no"` / `"off"` / `""` must never become True in RPC handlers.

    Audit P1: five handlers coerced boolean params with a bare `bool(...)`, so
    `{"task_success": "false"}` was truthy and pushed confidence UP instead of down.
    All param reads now go through the strict wrappers in `runtime/rpc_feedback.py`
    (`bool_flag` / `task_success_flag`), built on the canonical `spec.paths.parse_bool`,
    so an unparseable token degrades to the caller-supplied default instead of True.
    """
    from atlas_memory.runtime import rpc as rpc_mod
    from atlas_memory.runtime.rpc_feedback import bool_flag, task_success_flag

    for token in ("false", "False", "0", "no", "off", "none"):
        assert bool_flag({"force": token}, "force", default=True) is False, f"{token!r} coerced to True"
    for token in ("true", "1", "yes", "on", "y"):
        assert bool_flag({"force": token}, "force") is True, f"{token!r} coerced to False"
    assert bool_flag({}, "force", default=True) is True
    assert bool_flag({"force": False}, "force", default=True) is False
    assert bool_flag({"force": "banana"}, "force", default=True) is True, "unknown token falls back to default=True"
    assert bool_flag({"force": "banana"}, "force") is False, "unparseable flag must not be truthy"
    assert task_success_flag({"task_success": "false"}) is False
    assert task_success_flag({"outcome": "success"}) is True
    assert task_success_flag({}) is False
    assert rpc_mod.bool_flag is bool_flag and rpc_mod.task_success_flag is task_success_flag

    from atlas_memory.spec.bus import WriteReceipt

    ctrl = rpc_mod.MemoryController.__new__(rpc_mod.MemoryController)
    captured: dict[str, Any] = {}

    async def _stub_persist(**kwargs: Any) -> WriteReceipt:
        captured.update(kwargs)
        return WriteReceipt(status="ok", persisted=True, key=str(kwargs.get("key") or ""))

    ctrl._persist_state_variable = _stub_persist  # type: ignore[method-assign]
    res = asyncio.run(
        rpc_mod.MemoryController._handle_set(
            ctrl,
            {
                "key": "fact:rpc_gate:bool_flag",
                "value": "Pump priming cycle reduces cavitation risk.",
                "task_success": "false",
                "confidence": 0.8,
                "source_type": "user_explicit",
            },
        )
    )
    assert res.get("status") == "ok", f"handler rejected the payload: {res!r}"
    assert captured.get("task_success") is False, f'task_success="false" reached the write path as {captured.get("task_success")!r}'

    captured.clear()
    asyncio.run(
        rpc_mod.MemoryController._handle_set(
            ctrl,
            {"key": "fact:rpc_gate:bool_flag2", "value": "Filter backwash restores flow rate.", "success": "0"},
        )
    )
    assert captured.get("task_success") is False, f'success="0" reached the write path as {captured.get("task_success")!r}'


def test_c6_no_bare_bool_coercion_of_rpc_params() -> None:
    """Structural gate: no `bool(<... params ...>)` may survive in runtime/rpc.py."""
    import ast

    src_path = Path(__file__).resolve().parents[1] / "src" / "atlas_memory" / "runtime" / "rpc.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
    offenders: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or len(node.args) != 1:
            continue
        func = node.func
        if not (isinstance(func, ast.Name) and func.id == "bool"):
            continue
        rendered = ast.unparse(node.args[0])
        if "params" in rendered:
            offenders.append(f"rpc.py:{node.lineno} bool({rendered})")
    assert not offenders, f"bare bool(...) coercion of RPC params remains: {offenders}"


NOISE_KEY = "mnemosyne:ep:user_background_process_proc_20261208_175326_4d237e"
LESSON_A = "lesson:counterfactual:pump_alpha_restart"
LESSON_B = "lesson:counterfactual:pump_beta_restart"


def _audit_rows(kv: VerifiedKVStore, key: str | None = None) -> int:
    """Counts audit rows via the REAL store API (deltas keep the assertions exact)."""
    if key is None:
        try:
            return int(kv.count_audit_log_rows_sync())
        except AttributeError:
            return -1
    audit_db = str(getattr(kv, "audit_db_path", "") or "")
    if not audit_db or not Path(audit_db).exists():
        return -1
    conn = sqlite3.connect(audit_db)
    try:
        row = conn.execute("SELECT COUNT(*) FROM state_audit_log WHERE key = ?", (key,)).fetchone()
        return int(row[0]) if row else 0
    finally:
        conn.close()


def _mk_kv(tmp_path: Path, name: str = "kv.db") -> VerifiedKVStore:
    return VerifiedKVStore(str(tmp_path / name))


def _mk_wp(kv: VerifiedKVStore) -> EpistemicWritePath:
    return EpistemicWritePath(kv_store=kv, conflict_arbiter=ConflictArbiter())


def _seed_mnemosyne(db_path: Path, rows: list[tuple[str, str, float]]) -> None:
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS episodic_memory ("
            "id TEXT, content TEXT, importance REAL, session_id TEXT, created_at TEXT)"
        )
        conn.execute(
            "CREATE TABLE IF NOT EXISTS working_memory ("
            "id TEXT, content TEXT, importance REAL, session_id TEXT, created_at TEXT)"
        )
        for rid, content, imp in rows:
            conn.execute(
                "INSERT INTO episodic_memory (id, content, importance, session_id, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (rid, content, imp, "sess_probe", "2026-12-09T00:00:00Z"),
            )
        conn.commit()
    finally:
        conn.close()


class _EngineLite:
    """Hand-built engine surface for the ingester (real kv + real write path)."""

    def __init__(self, kv: VerifiedKVStore, wp: EpistemicWritePath) -> None:
        self.kv = kv
        self.write_path = wp
        self.vector_store = None
        self.graph = None


# --------------------------------------------------------------------------- C1
def test_c1_identical_write_is_idempotent(tmp_path: Path) -> None:
    """50x identical payload -> audit_rows == 1, one effective kv write, 0 smt blocks."""
    kv = _mk_kv(tmp_path)
    wp = _mk_wp(kv)
    key = "fact:probe:identical_payload"
    payload = {"subject": "probe", "value": 42, "status": "active"}
    meta = {"subject": "probe", "predicate": "value", "source": "wave1_gate"}

    first = wp.write(key=key, value=payload, confidence=0.9, metadata=dict(meta), source_type="user_explicit")
    assert first.persisted is True, f"first write must persist, got {first!r}"

    for _ in range(49):
        res = wp.write(key=key, value=payload, confidence=0.9, metadata=dict(meta), source_type="user_explicit")
        assert res.action == "idempotent_noop", f"repeat action mismatch: {res!r}"
        assert res.persisted is False, f"no-op must NOT claim persistence: {res!r}"

    assert _audit_rows(kv, key) == 1, f"audit chain grew on identical payloads: {_audit_rows(kv, key)}"

    # Negative control: a genuinely different payload must still write.
    changed = wp.write(
        key=key,
        value={"subject": "probe", "value": 43, "status": "active"},
        confidence=0.9,
        metadata=dict(meta),
        source_type="user_explicit",
    )
    assert changed.persisted is True, f"changed payload must persist: {changed!r}"
    assert _audit_rows(kv, key) == 2, f"changed payload must append exactly one audit row: {_audit_rows(kv, key)}"


# --------------------------------------------------------------------------- C2
def _kv_by_record_id(kv: VerifiedKVStore, record_id: str) -> list[tuple[str, dict[str, Any]]]:
    hits: list[tuple[str, dict[str, Any]]] = []
    offset = 0
    while True:
        page = kv.get_all_sync(limit=200, offset=offset, paged=True) or {}
        if not page:
            break
        for k, rec in page.items():
            if isinstance(rec, dict) and str((rec.get("metadata") or {}).get("id") or "") == record_id:
                hits.append((k, rec))
        if len(page) < 200:
            break
        offset += 200
    return hits


def test_c2_sync_mnemosyne_watermark_and_source(tmp_path: Path) -> None:
    """Sync twice: 2nd run is a fast no-op, source mnemosyne_ingest, noise filtered."""
    mnemo_db = tmp_path / "mnemosyne.db"
    _seed_mnemosyne(
        mnemo_db,
        [
            ("ep_1", "The aquarium pump alpha was restarted after a pressure drop.", 0.8),
            ("ep_2", "Sensor calibration drift was observed on channel beta.", 0.7),
            ("ep_noise_1", "tool_output_warning: truncated output at 9000 bytes", 0.9),
            ("ep_noise_2", "tool_status_ok: exit 0", 0.9),
            ("ep_noise_3", "user_background_process_proc_20261208_175326_4d237e finished", 0.9),
        ],
    )
    kv = _mk_kv(tmp_path, "atlas_kv.db")
    wp = _mk_wp(kv)
    ingester = MnemosyneIngestEngine(db_path=mnemo_db, memory_md_path=tmp_path / "MEMORY.md")
    engine = _EngineLite(kv, wp)

    t0 = time.perf_counter()
    first = ingester.sync_into_atlas_engine(engine, skip_memory_md=True)
    elapsed_first = time.perf_counter() - t0
    assert isinstance(first, dict), f"sync must return a summary dict: {first!r}"
    rows_after_first = _audit_rows(kv)
    assert rows_after_first > 0, f"first sync ingested nothing: {first!r}"

    t1 = time.perf_counter()
    second = ingester.sync_into_atlas_engine(engine, skip_memory_md=True)
    elapsed_second = time.perf_counter() - t1
    assert second.get("ingested", 0) == 0, f"second sync re-ingested: {second!r}"
    assert elapsed_second < 0.020, f"second sync must be a fast no-op, took {elapsed_second:.4f}s"
    assert elapsed_first >= 0.0
    assert _audit_rows(kv) == rows_after_first, "second sync must not append audit rows"

    # Provenance: every record this sync produced carries the ingest source (code 4).
    for rid in ("ep_1", "ep_2"):
        hits = _kv_by_record_id(kv, rid)
        assert hits, f"episodic record {rid} never reached the KV"
        for k, rec in hits:
            meta = rec.get("metadata") or {}
            src = str(meta.get("source_type") or meta.get("source") or "")
            assert src == "mnemosyne_ingest", f"{k} stamped source={src!r}, expected mnemosyne_ingest"

    # Ephemeral tool/process noise never reaches the substrate (directive §1.pkt2).
    for rid in ("ep_noise_1", "ep_noise_2", "ep_noise_3"):
        assert _kv_by_record_id(kv, rid) == [], f"ephemeral noise {rid} was written to the KV"

    # Rejected-conflict memo (directive §2: a Z3-rejected sync record must not be
    # retried every cycle). ep_bad contradicts the pre-existing active fact; the
    # 2nd run re-extracts it after a table change, and the memo must skip it.
    anchor = wp.write(
        key="fact:probe:timeout_floor",
        value="Pump timeout is at least 500 ms.",
        confidence=0.99,
        metadata={"subject": "probe", "predicate": "timeout", "unit": "milliseconds", "source": "wave1_gate"},
        source_type="user_explicit",
    )
    assert anchor.persisted is True
    audit_before = _audit_rows(kv)
    conn = sqlite3.connect(str(mnemo_db))
    try:
        conn.execute(
            "INSERT INTO episodic_memory (id, content, importance, session_id, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            ("ep_bad", "Pump timeout must not exceed 100 ms.", 0.95, "sess_probe", "2026-12-09T00:05:00Z"),
        )
        conn.commit()
    finally:
        conn.close()
    blocked_run = ingester.sync_into_atlas_engine(engine, skip_memory_md=True)
    assert blocked_run.get("rejected") == 1, f"contradicting sync record must be rejected once: {blocked_run!r}"
    assert "rejected_replays" in blocked_run, "sync summary must expose the rejected_replays memo counter"
    rows_after_blocked = _audit_rows(kv)
    assert rows_after_blocked >= audit_before, "audit row count must never decrease"

    third = ingester.sync_into_atlas_engine(engine, skip_memory_md=True)
    assert third.get("rejected_replays", 1) == 0, (
        f"rejected record was re-attempted after a memo hit: {third!r}"
    )


# --------------------------------------------------------------------------- C3
def test_c3_lesson_provenance_is_not_a_z3_variable() -> None:
    """A volatile delta_G= provenance float must not become a global constraint."""
    lesson_text = (
        "Counterfactual sleep lesson for pump:alpha: replace high-cost action 'restart' "
        "with 'inspect_gauge' (delta_G=0.4321)."
    )
    constraints = extract_smt_constraints_nl(
        LESSON_A, lesson_text, {"entity": "pump", "source": "counterfactual_sleep_dream"}
    )
    provenance_vars = [c for c in constraints if "delta_g" in json.dumps(c).lower()]
    assert provenance_vars == [], f"provenance float lifted into Z3 constraints: {provenance_vars!r}"


def test_c3_real_contradiction_still_blocked(tmp_path: Path) -> None:
    """A genuine cross-key physical contradiction must remain hard-blocked by Z3.

    symbolic.py:512 skips the same key, so the Z3 domain is CROSS-KEY conflict:
    a low-confidence active record + a high-confidence conflicting record on a
    DIFFERENT key. Same-key flips are the arbiter/repo domain, not Z3's.
    """
    kv = _mk_kv(tmp_path)
    wp = _mk_wp(kv)
    base_meta = {"unit": "milliseconds", "source": "wave1_gate"}
    anchor = wp.write(
        key="fact:probe:timeout_min_500",
        value="Pump timeout is at least 500 ms.",
        confidence=0.99,
        metadata={"subject": "probe", "predicate": "timeout", "unit": "milliseconds", **base_meta},
        source_type="user_explicit",
    )
    assert anchor.persisted is True, f"anchor fact must persist: {anchor!r}"

    reject = None
    arb = None
    for attempt in range(3):
        arb, _existing, reject = arbitrate_epistemic_conflict(
            write_path=wp,
            key=f"fact:probe:timeout_max_a{attempt}",
            value="Pump timeout must not exceed 100 ms.",
            confidence=0.90 - attempt * 0.30,
            metadata={"subject": "probe", "predicate": "timeout", "unit": "milliseconds", **base_meta},
            source_type="agent_inference",
        )
        if reject is not None:
            break
    assert reject is not None, f"cross-key contradiction must be rejected (arb={arb!r})"
    assert reject.get("persisted") is False
    assert reject.get("smt_unsat_triggered") is True, f"Z3 guard did not fire: {reject!r}"

    # Same-domain lesson pair (different delta_G) must NOT be blocked by Z3.
    r1, _e1, rej1 = arbitrate_epistemic_conflict(
        write_path=wp,
        key=LESSON_A,
        value="Counterfactual sleep lesson for pump:alpha: replace 'restart' with 'inspect_gauge' (delta_G=0.4321).",
        confidence=0.92,
        metadata={"entity": "pump", "source": "counterfactual_sleep_dream", "avoid_action": "restart"},
        source_type="agent_inference",
    )
    assert rej1 is None, f"first lesson must be admitted: {rej1!r}"
    r2, _e2, rej2 = arbitrate_epistemic_conflict(
        write_path=wp,
        key=LESSON_B,
        value="Counterfactual sleep lesson for pump:beta: replace 'restart' with 'inspect_gauge' (delta_G=0.7100).",
        confidence=0.92,
        metadata={"entity": "pump", "source": "counterfactual_sleep_dream", "avoid_action": "restart"},
        source_type="agent_inference",
    )
    assert rej2 is None, f"second unrelated lesson was Z3-blocked (the 2002-block loop): {rej2!r}"
    assert r1 is not None and r2 is not None


def test_c3b_contradictory_lessons_share_one_z3_variable(tmp_path: Path) -> None:
    """Contradictory `lesson:*` bounds on the same entity must produce a hard UNSAT.

    Regression for the audit finding that `lesson:z3probe:budget_upper` (<= 100) and
    `lesson:z3probe:budget_lower` (>= 250) were both SAT and both persisted: the SMT
    variable was derived from the whole key stem, so the two bounds never shared a
    symbol and the contradiction was invisible to Z3. `_ROLE_SUFFIX_RE` now strips
    bound-role suffixes, so both lessons quantify `pump::lesson:z3probe:budget`.
    """
    kv = _mk_kv(tmp_path)
    wp = _mk_wp(kv)
    lesson_meta = {"entity": "pump", "source": "counterfactual_sleep_dream", "predicate": "budget"}

    anchor = wp.write(
        key="lesson:z3probe:budget_upper",
        value="Sleep budget for pump must stay at most 100 cycles.",
        confidence=0.98,
        metadata=dict(lesson_meta),
        source_type="agent_inference",
    )
    assert anchor.persisted is True, f"first lesson bound must persist: {anchor!r}"

    arb, _existing, reject = arbitrate_epistemic_conflict(
        write_path=wp,
        key="lesson:z3probe:budget_lower",
        value="Sleep budget for pump must stay at least 250 cycles.",
        confidence=0.95,
        metadata=dict(lesson_meta),
        source_type="agent_inference",
    )
    assert reject is not None, f"contradictory lesson bound must be rejected, not admitted: {arb!r}"
    assert reject.get("persisted") is False, f"rejected lesson must not persist: {reject!r}"
    assert reject.get("smt_unsat_triggered") is True, f"lesson contradiction was not UNSAT: {reject!r}"
    core_blob = json.dumps([str(v) for v in (reject.get("smt_unsat_core") or [])])
    assert "lesson:z3probe:budget" in core_blob, f"UNSAT core must name the colliding lesson keys: {reject!r}"

    # A consistent lesson bound on the same quantity must still be admitted.
    ok_arb, _ok_existing, ok_reject = arbitrate_epistemic_conflict(
        write_path=wp,
        key="lesson:z3probe:budget_floor",
        value="Sleep budget for pump must stay at least 40 cycles.",
        confidence=0.95,
        metadata=dict(lesson_meta),
        source_type="agent_inference",
    )
    assert ok_reject is None, f"consistent lesson bound was Z3-blocked: {ok_reject!r} / {ok_arb!r}"


# --------------------------------------------------------------------------- C4
def _raw_transcript(size: int = 24000) -> str:
    chunk = "[USER] restart the pump now\n[ASSISTANT] ok, restarting | [USER] again | "
    return (chunk * ((size // len(chunk)) + 1))[:size]


def test_c4_sop_baker_bounded_and_sourced(tmp_path: Path) -> None:
    """A >20 KB raw transcript must bake to a <=2048 B, sourced, deduped SOP record."""
    kv = _mk_kv(tmp_path)
    wp = _mk_wp(kv)
    baker = SleepBaker(min_frequency=1)
    procedure = StandardProcedure(
        procedure_id="sop_wave1_gate",
        name="Restart pump after pressure drop",
        signature="check_pressure -> restart_pump -> verify_flow",
        success_rate=0.9,
        invocations_count=3,
        steps=[
            ProcedureStep(
                tool_name="restart_pump",
                parameters={"entity": "pump:alpha", "raw_transcript": _raw_transcript()},
                expected_outcome="flow restored",
                step_id=1,
            )
        ],
        metadata={
            "origin": "sleep_baking",
            "raw_transcript": _raw_transcript(),
            "eligible_sessions": 3,
        },
    )

    from atlas_memory.spec.bus import ProceduralBakeReceipt
    out = asyncio.run(baker.bake_into_sop(procedure, kv_store=kv, write_path=wp, vector_store=None))
    assert isinstance(out, ProceduralBakeReceipt), f"bake must return ProceduralBakeReceipt: {out!r}"

    rec = kv.get_sync("sop:procedure:sop_wave1_gate")
    assert rec is not None, "baked SOP record missing from KV"
    stored = rec.get("value")
    serialized = stored if isinstance(stored, str) else json.dumps(stored, ensure_ascii=False)
    assert len(serialized.encode("utf-8")) <= 2048, f"baked SOP is {len(serialized.encode('utf-8'))} B (limit 2048)"
    for marker in ("[USER]", "[ASSISTANT]", " | "):
        assert marker not in serialized, f"raw transcript marker {marker!r} leaked into the SOP payload"

    meta = rec.get("metadata") or {}
    assert str(meta.get("source") or "") == "sleep_baking", f"SOP source must be sleep_baking, got {meta!r}"
    assert str(meta.get("origin") or "") == "sop_baker", f"SOP origin must be sop_baker, got {meta!r}"

    before = _audit_rows(kv, "sop:procedure:sop_wave1_gate")
    asyncio.run(baker.bake_into_sop(procedure, kv_store=kv, write_path=wp, vector_store=None))
    assert _audit_rows(kv, "sop:procedure:sop_wave1_gate") == before, "second bake re-wrote the same SOP"
