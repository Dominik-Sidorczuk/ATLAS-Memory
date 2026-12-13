"""R2-4 substrate contract (write_tx SAGA/JTMS + ram_graph) - RED gate, zero mocks.

Covers the four R2-4 requirements:

* T1  Belief-revision supersede must be enrolled in the SAGA: when the revision
      write fails after supersede, the old fact must be restored to ``active``
      (not left tombstoned ``superseded`` with no replacement committed), and a
      failed write must leave ZERO PENDING transaction intents (never a
      dangling intent from a failed savepoint boundary).
* T2  JTMS premise invalidation must speak the consumer vocabulary
      (``NEEDS_REVERIFICATION``): the invalidated dependent must be discoverable
      by ``get_records_needing_revalidation_sync``, its HotBuffer entry must not
      keep serving the pre-invalidation confidence, and JTMS->SOP matching must
      be EXACT (superstring/substring precondition is a negative control).
* T3  Premise-dependents must be resolved by a targeted premise lookup, never a
      full ``get_all_sync`` scan, and dependent confidence reads must be batched
      (``get_states_sync``), never per-key.
* T4  AtlasMultiDiGraph delta/index hygiene: ``add_edges_from`` records exactly
      one real-key delta per edge, ``remove_node`` emits removal deltas for
      every incident edge (core + PPR + index queues), the lemma index drops
      removed nodes, ``RamTopology.get_edge_data`` honours ``default``, and
      ``clear()`` empties every pending delta queue while keeping
      ``get_stats_sync()["revision"]`` equal to ``graph.revision``.

Zero mocks: real VerifiedKVStore (SQLite WAL + audit chain), real
EpistemicWritePath/ConflictArbiter, real HotBufferPolicy, real rustworkx-backed
AtlasMultiDiGraph. Fault injection is done by replacing real collaborator
methods on live instances (see test_w4a precedent), never by MagicMock.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from atlas_memory.cognition.arbiter import ConflictArbiter
from atlas_memory.substrate.belief_revision import propagate_jtms_invalidation
from atlas_memory.substrate.hot_buffer import HotBufferPolicy
from atlas_memory.substrate.kv_wal import VerifiedKVStore
from atlas_memory.substrate.ram_graph import AtlasMultiDiGraph
from atlas_memory.substrate.write_path import EpistemicWritePath
from atlas_memory.substrate.write_tx import DoyleJTMSCascade

PREMISE_KEY = "fact:r24:pump:temp"
DEPENDENT_KEYS = ("fact:r24:valve:leak", "fact:r24:seal:wear")


def _fresh_kv(tmp_path: Path, name: str) -> VerifiedKVStore:
    return VerifiedKVStore(db_path=str(tmp_path / f"{name}.db"), audit_db_path=str(tmp_path / f"{name}_aud.db"))


def _fresh_write_path(kv: VerifiedKVStore) -> EpistemicWritePath:
    return EpistemicWritePath(kv_store=kv, conflict_arbiter=ConflictArbiter())


def _seed_row(kv: VerifiedKVStore, key: str, value: Any, confidence: float, metadata: dict[str, Any] | None = None) -> None:
    """Real KV seeding through the internal write channel (no EpistemicWritePath overhead)."""
    kv._set_state_internal(key=key, value=value, confidence=confidence, metadata=dict(metadata or {}), reason="r2_4_seed")


def _row_meta(row: dict[str, Any] | None) -> dict[str, Any]:
    md = (row or {}).get("metadata")
    return md if isinstance(md, dict) else {}


# ---------------------------------------------------------------------------
# T1 - SAGA supersede rollback / intents
# ---------------------------------------------------------------------------

def test_r2_4_t1_saga_supersede_rollback_and_intents(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    red: list[str] = []
    kv = _fresh_kv(tmp_path, "r24_t1")
    wp = _fresh_write_path(kv)
    try:
        seeded = wp.write("fact:r24:old", "Turbina cisni 40 bar.", confidence=0.8, reason="r2_4_t1_seed")
        assert seeded.persisted is True, f"guard: seed write failed: {seeded!r}"

        def _fail_graph(write_path: Any, ctx: Any) -> None:
            raise RuntimeError("injected_r2_4_t1_graph_failure")

        monkeypatch.setattr(wp.saga_projector, "persist_graph", _fail_graph)
        with pytest.raises(RuntimeError, match="injected_r2_4_t1_graph_failure"):
            wp.write(
                "fact:r24:new",
                "Turbina cisni 42 bar.",
                confidence=0.9,
                metadata={"supersedes": "fact:r24:old"},
            )
        assert kv._active_savepoints == 0, "guard: savepoint leaked after SAGA rollback"

        old_row = kv.get_sync("fact:r24:old")
        old_meta = _row_meta(old_row)
        if bool(old_meta.get("is_superseded")):
            red.append(f"supersede rollback left old fact tombstoned: {old_meta!r}")
        if str(old_meta.get("epistemic_status") or "active") == "superseded":
            red.append(f"old fact left epistemic_status=superseded with no replacement: {old_meta!r}")
        if old_row is None or old_row.get("confidence") != pytest.approx(0.8):
            red.append("old fact confidence was destroyed by the failed revision write")
        if kv.count_pending_intents_sync() != 0:
            red.append(f"failed revision write left {kv.count_pending_intents_sync()} PENDING intents")

        # Intent half: a savepoint-boundary failure must never strand a PENDING intent.
        def _fail_savepoint(name: str) -> Any:
            raise OSError("injected_r2_4_t1_savepoint_failure")

        monkeypatch.setattr(kv, "savepoint", _fail_savepoint)
        try:
            wp.write("fact:r24:t1b", "val-b", confidence=0.9, reason="r2_4_t1_savepoint_fail")
            red.append("guard: write succeeded despite failing savepoint - fault injection lost")
        except Exception:  # noqa: BLE001 - InvariantViolation or wrapped failure is fine
            pass
        finally:
            monkeypatch.undo()
        if kv._active_savepoints != 0:
            red.append("guard: savepoint counter leaked after savepoint-begin failure")
        pending_after = kv.count_pending_intents_sync()
        if pending_after != 0:
            red.append(f"savepoint-begin failure stranded {pending_after} PENDING transaction intent(s)")

        assert not red, f"T1 RED: SAGA supersede rollback/intents violated ({len(red)} defect(s)): {red!r}"
    finally:
        kv.close_sync()


# ---------------------------------------------------------------------------
# T2 - needs-reverification + HotBuffer + SOP exact matching
# ---------------------------------------------------------------------------

def test_r2_4_t2_needs_reverification_hotbuffer_and_sop_exact_match(tmp_path: Path) -> None:
    red: list[str] = []
    kv = _fresh_kv(tmp_path, "r24_t2")
    wp = _fresh_write_path(kv)
    hot = HotBufferPolicy(maxlen=8)
    wp.hot_buffer = hot
    try:
        _seed_row(kv, PREMISE_KEY, "Temperatura pompy 40 C", 0.9)
        dep_seed = {
            DEPENDENT_KEYS[0]: ("Cieknie zawor przy 40 C", 0.9),
            DEPENDENT_KEYS[1]: ("Uszczelka zuzyta przy 40 C", 0.8),
        }
        for dep_key, (dep_val, dep_conf) in dep_seed.items():
            _seed_row(kv, dep_key, dep_val, dep_conf, {"premises": [PREMISE_KEY]})
            hot.update(dep_key, dep_val, confidence=dep_conf, metadata={"premises": [PREMISE_KEY]})

        cascaded = propagate_jtms_invalidation(wp, PREMISE_KEY, is_popperian=False, max_cascade_depth=2)
        assert set(cascaded) == set(DEPENDENT_KEYS), f"guard: cascade missed dependents: {cascaded!r}"

        for dep_key, (_dep_val, dep_conf) in dep_seed.items():
            row = kv.get_sync(dep_key)
            meta = _row_meta(row)
            assert bool(meta.get("needs_revalidation")), f"guard: dependent {dep_key} not marked stale-premise"
            assert float(row.get("confidence") or 0.0) < dep_conf, f"guard: {dep_key} confidence not discounted"
            # The invalidation must speak the read-pipeline vocabulary: NEEDS_REVERIFICATION.
            if str(meta.get("epistemic_status") or "").upper() != "NEEDS_REVERIFICATION":
                red.append(
                    f"dependent {dep_key} epistemic_status={meta.get('epistemic_status')!r} "
                    "is not NEEDS_REVERIFICATION - read pipeline never re-verifies it"
                )

        reval = {str(r.get("key")) for r in kv.get_records_needing_revalidation_sync(limit=10)}
        if not set(DEPENDENT_KEYS) <= reval:
            red.append(
                f"invalidated dependents {sorted(DEPENDENT_KEYS)} invisible to "
                f"get_records_needing_revalidation_sync (got {sorted(reval)!r})"
            )

        # HotBuffer must not keep serving the pre-invalidation confidence.
        for dep_key, (_dep_val, dep_conf) in dep_seed.items():
            hb_entry = next((e for e in list(hot._buffer) if e.key == dep_key), None)
            if hb_entry is None:
                continue  # purged or replaced by the invalidation - contract satisfied
            served_conf = float(getattr(hb_entry, "confidence", dep_conf) or dep_conf)
            served_meta = dict(getattr(hb_entry, "metadata", None) or {})
            stale_served = (
                served_conf >= dep_conf
                and not bool(served_meta.get("needs_revalidation"))
                and str(served_meta.get("epistemic_status") or "").upper() != "NEEDS_REVERIFICATION"
            )
            if stale_served:
                red.append(
                    f"HotBuffer still serves {dep_key} at pre-invalidation confidence "
                    f"{served_conf} without a needs-reverification marker"
                )

        # JTMS->SOP matching: EXACT key match only (negative control: super/substring).
        class _Sop:
            def __init__(self, pid: str, preds: list[str]) -> None:
                self.procedure_id = pid
                self.precondition_predicates = preds
                self.epistemic_status = "VALID"
                self.popper_falsification_count = 0

        class _ProcStore:
            def __init__(self, sops: list[Any]) -> None:
                self.baked_sops = {s.procedure_id: s for s in sops}

            def falsify_procedure(self, pid: str) -> None:
                sop = self.baked_sops[pid]
                sop.epistemic_status = "FALSIFIED"
                sop.popper_falsification_count += 1

        sop_exact = _Sop("sop_exact", [PREMISE_KEY])
        sop_superstring = _Sop("sop_superstring", [f"{PREMISE_KEY}_v2"])
        sop_substring = _Sop("sop_substring", ["fact:r24:pump"])
        store = _ProcStore([sop_exact, sop_superstring, sop_substring])
        falsified = DoyleJTMSCascade().invalidate_fact(PREMISE_KEY, notify_procedural_store=store)
        if falsified != ["sop_exact"]:
            red.append(f"exact SOP matching violated - falsified {falsified!r}, expected ['sop_exact']")
        if sop_superstring.epistemic_status != "VALID":
            red.append("superstring precondition was falsified (substring match, negative control)")
        if sop_substring.epistemic_status != "VALID":
            red.append("substring precondition was falsified (substring match, negative control)")

        assert not red, f"T2 RED: needs-reverification/HotBuffer/SOP contract violated ({len(red)} defect(s)): {red!r}"
    finally:
        kv.close_sync()


# ---------------------------------------------------------------------------
# T3 - premise dependent helper / no full scan / batched confidence reads
# ---------------------------------------------------------------------------

class _ReadCountingKV(VerifiedKVStore):
    """Real KV subclass that records read calls (fault-injection free, zero mocks)."""

    def __init__(self, *a: Any, **kw: Any) -> None:
        super().__init__(*a, **kw)
        self.read_calls: list[tuple[str, int]] = []

    def get_all_sync(self, *a: Any, **kw: Any) -> dict[str, Any]:
        page = super().get_all_sync(*a, **kw)
        self.read_calls.append(("get_all_sync", len(page) if isinstance(page, dict) else -1))
        return page

    def get_sync(self, *a: Any, **kw: Any) -> dict[str, Any] | None:
        row = super().get_sync(*a, **kw)
        self.read_calls.append(("get_sync", 0))
        return row

    def get_states_sync(self, *a: Any, **kw: Any) -> dict[str, Any]:
        rows = super().get_states_sync(*a, **kw)
        self.read_calls.append(("get_states_sync", len(rows) if isinstance(rows, dict) else -1))
        return rows


def test_r2_4_t3_premise_dependents_no_full_scan_and_batched_confidence_reads(tmp_path: Path) -> None:
    red: list[str] = []
    kv = _ReadCountingKV(db_path=str(tmp_path / "r24_t3.db"), audit_db_path=str(tmp_path / "r24_t3_aud.db"))
    wp = EpistemicWritePath(kv_store=kv, conflict_arbiter=ConflictArbiter())
    try:
        _seed_row(kv, PREMISE_KEY, "Pompa A", 0.9)
        seed_conf = {DEPENDENT_KEYS[0]: 0.8, DEPENDENT_KEYS[1]: 0.7}
        for dep_key, dep_conf in seed_conf.items():
            _seed_row(kv, dep_key, f"Dep {dep_key}", dep_conf, {"premises": [PREMISE_KEY]})
        for i in range(80):
            _seed_row(kv, f"fact:r24:noise:{i}", f"n{i}", 0.5)

        kv.read_calls.clear()
        cascaded = propagate_jtms_invalidation(wp, PREMISE_KEY, is_popperian=False, max_cascade_depth=2)
        assert set(cascaded) == set(DEPENDENT_KEYS), f"guard: premise dependents misresolved: {cascaded!r}"
        # Snapshot the cascade's own read trace BEFORE the test's verification
        # reads pollute it — the assertions below must only audit
        # propagate_jtms_invalidation traffic, never the guard loop.
        cascade_calls = list(kv.read_calls)
        for dep_key, dep_conf in seed_conf.items():
            row = kv.get_sync(dep_key)
            assert float(row.get("confidence") or 0.0) < dep_conf, f"guard: {dep_key} confidence not discounted"

        scans = [(n, sz) for n, sz in cascade_calls if n == "get_all_sync"]
        if scans:
            red.append(
                f"JTMS cascade full-scanned the KV store via get_all_sync {scans!r} "
                "- premise dependents must come from a targeted premise lookup"
            )
        per_key = [n for n, _sz in cascade_calls if n == "get_sync"]
        if per_key:
            red.append(f"JTMS cascade read dependent confidences per-key ({len(per_key)} calls) - must be batched")
        batched = [(n, sz) for n, sz in cascade_calls if n == "get_states_sync"]
        if not batched:
            red.append("JTMS cascade never used the batched confidence read channel (get_states_sync)")
        elif sum(sz for _n, sz in batched if sz > 0) < len(DEPENDENT_KEYS):
            red.append(f"batched confidence read covered fewer keys than the dependent set: {batched!r}")

        assert not red, f"T3 RED: premise-lookup/batching contract violated ({len(red)} defect(s)): {red!r}"
    finally:
        kv.close_sync()


# ---------------------------------------------------------------------------
# T4 - RamGraph delta / remove / clear / topology / lemma / revision
# ---------------------------------------------------------------------------

def test_r2_4_t4_ram_graph_deltas_remove_clear_topology_lemma_revision() -> None:
    red: list[str] = []
    g = AtlasMultiDiGraph()
    g.add_edge("A", "N", predicate="CAUSES", confidence=0.9)
    g.add_edge("N", "B", predicate="CAUSES", confidence=0.9)
    assert g.number_of_edges() == 2, "guard: fresh multigraph edge count wrong"

    # delta: batch inserts record exactly one real-key delta entry per edge.
    g.add_edges_from([("C", "D", {"predicate": "RELATES_TO", "confidence": 0.5})])
    assert g.number_of_edges() == 3, "guard: add_edges_from did not insert the edge"
    batch_added = [e for e in g._pending_added_edges if e[0] == "C" and e[1] == "D"]
    if len(batch_added) != 1:
        red.append(f"add_edges_from recorded {len(batch_added)} delta entries for one edge: {batch_added!r}")
    elif batch_added[0][2] is None:
        red.append(f"add_edges_from delta entry carries key=None, consumers cannot address the edge: {batch_added!r}")

    # remove: node removal must emit removal deltas for every incident edge on
    # all three delta queues (core, PPR, index).
    g.remove_node("N")
    if g.number_of_edges() != 1:
        red.append(f"guard: remove_node left {g.number_of_edges()} edges in the multigraph")
    expected_removed = {("A", "N"), ("N", "B")}
    if not expected_removed <= {(u, v) for u, v, _k in g._pending_removed_edges}:
        red.append(f"remove_node emitted no removal deltas for incident edges: {list(g._pending_removed_edges)!r}")
    if not expected_removed <= {(u, v) for u, v, _k in g._pending_ppr_removed_edges}:
        red.append(f"remove_node missed the PPR delta queue: {list(g._pending_ppr_removed_edges)!r}")
    if not expected_removed <= {(u, v) for u, v, _k in g._pending_index_removed_edges}:
        red.append(f"remove_node missed the index delta queue: {list(g._pending_index_removed_edges)!r}")

    # lemma: node removal must drop the node from the lemma index.
    g.add_node("Biegacz Fast", role="agent")
    if g.resolve_nodes_by_lemma("biegacz") != {"Biegacz Fast"}:
        red.append("lemma index does not index fresh nodes")
    g.remove_node("Biegacz Fast")
    stale_lemma = [n for bucket in g._lemma_index.values() for n in bucket if n == "Biegacz Fast"]
    if stale_lemma:
        red.append(f"lemma index retains removed node: {stale_lemma!r}")
    if g.resolve_nodes_by_lemma("biegacz") != set():
        red.append("stale lemma resolution returns removed node")

    # topology: get_edge_data must honour `default` (positional-key bug in pristine).
    topo = g.topology
    try:
        live = topo.get_edge_data("C", "D", default={"sentinel": 1})
        if live is None or live == {"sentinel": 1} or dict(live or {}).get("predicate") != "RELATES_TO":
            red.append(f"topology.get_edge_data ignores edge data for a live edge: {live!r}")
    except (TypeError, ValueError, KeyError) as exc:
        red.append(f"topology.get_edge_data raised {type(exc).__name__} for a live edge: {exc}")
    try:
        missing = topo.get_edge_data("C", "nope", default={"sentinel": 1})
        if missing != {"sentinel": 1}:
            red.append(f"topology.get_edge_data ignores default for a missing edge: {missing!r}")
    except (TypeError, ValueError, KeyError) as exc:
        red.append(f"topology.get_edge_data raised {type(exc).__name__} instead of returning default: {exc}")

    # clear: revision must advance and every pending delta queue must be emptied.
    rev_before = g.revision
    stats_before = int(g.get_stats_sync().get("revision", 0))
    g.clear()
    if g.number_of_edges() != 0 or g.number_of_nodes() != 0:
        red.append("guard: clear() did not empty the graph")
    if not g.revision > rev_before:
        red.append("clear() must advance the topology revision")
    if g._pending_added_edges:
        red.append(f"clear() left stale add deltas: {list(g._pending_added_edges)!r}")
    if g._pending_removed_edges:
        red.append(f"clear() left stale removal deltas: {list(g._pending_removed_edges)!r}")
    if g._pending_ppr_added_edges or g._pending_ppr_removed_edges:
        red.append(
            f"clear() left stale PPR deltas: {list(g._pending_ppr_added_edges)!r} / {list(g._pending_ppr_removed_edges)!r}"
        )
    if g._pending_index_added_edges or g._pending_index_removed_edges:
        red.append(
            f"clear() left stale index deltas: {list(g._pending_index_added_edges)!r} / {list(g._pending_index_removed_edges)!r}"
        )

    # revision: observability stats must report the graph's real composite revision.
    stats_after = int(g.get_stats_sync().get("revision", 0))
    if stats_after != g.revision:
        red.append(
            f"get_stats_sync revision {stats_after} diverges from graph.revision {g.revision} "
            "- cache invalidation keyed on stats would go stale"
        )
    if stats_before > stats_after:
        red.append("reported revision is not monotone across clear()")

    assert not red, f"T4 RED: RamGraph delta/remove/clear/topology/lemma/revision contract violated ({len(red)} defect(s)): {red!r}"
