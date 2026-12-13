"""AGI SOTA 2028 REMEDIATION 4/4 - ATLAS_DS final precision + E2E verification gate.

Contract (locked by controller; lanes may NOT edit this file):
  Lane A (report.py, ring_diagnostics.py, census.py)
    * build_evidence_cards(): for a JEPA axis the offender string is
      f"{regime} (n={n}, cos_p50={round(1.0 - dist_p50, 4)})" -- similarity, never raw distance.
    * CONTROL_FEEDBACK_RPC_METHODS frozenset exported; classify_rpc_method() returns
      one of hot_rpc | control_feedback_rpc | batch_sync_rpc | unclassified_rpc;
      summarize_ops_rpc()["class_counts"] carries all four keys.
    * census._SLA_THRESHOLDS / _SLA_PRIMARY_TABLE: no "ops_rpc.latency_ms";
      "ops_rpc.control_feedback_latency_ms" present (threshold 250.0, table ops_rpc).
    * _sla_category("ops_rpc.control_feedback_latency_ms") == "control_feedback_rpc".
  Lane B (eda_engine.py, stats_core.py)
    * anomaly_geometry()/mcd_mahalanobis() survive plateau series (lag1_acf > 0.98) with
      zero "Determinant has increased" RuntimeWarning, outlier ratio < 0.10 and D2 sane.
    * halves_drift() always computes intra-PID temporal H1 vs H2 as the PRIMARY drift
      ("drift" rows), and reports cross-PID drift separately under "cross_pid_drift".
  Lane C (causal_sleep.py, atlas_ds_cli.py)
    * causal_sleep exports is_dirty_predicate(pred) and case_duplicate_predicates(counts)
      and reports "case_duplicate_predicates" inside the ladybug audit payload.
  Controller: this gate + the atomic commit.
"""
from __future__ import annotations

import json
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def _plateau_series(
    n: int = 1400, p: int = 3, spike_frac: float = 0.02, seed: int = 3
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stationary plateau (runs of 100 identical rows) + injected spikes.

    Returns (spiked, spike_idx, plateau): the plateau matrix without spikes is
    returned separately so the fixture can certify lag1_acf > 0.98 on the true
    plateau, not on a series the spikes have already de-correlated.
    """
    rng = np.random.default_rng(seed)
    base = rng.normal(0.0, 0.05, size=(n, p))
    plateau = np.repeat(base[::100], 100, axis=0)[:n].astype(np.float64)
    vals = plateau.copy()
    n_spk = max(4, int(round(spike_frac * n)))
    spike_idx = rng.choice(np.arange(20, n), size=n_spk, replace=False)
    vals[spike_idx] += rng.choice([-1.0, 1.0], size=(n_spk, p)) * rng.uniform(8.0, 14.0, size=(n_spk, 1))
    return vals, np.sort(spike_idx), plateau


def _lag1_acf(x: np.ndarray) -> float:
    a, b = x[:-1], x[1:]
    if a.std() < 1e-12 or b.std() < 1e-12:
        return 1.0
    return float(np.corrcoef(a, b)[0, 1])


def _row_status(row: dict[str, Any]) -> str:
    """Drift rows carry the verdict under `status` (consumed by _synthesize_confounders); accept `verdict` too."""
    return str(row.get("status") or row.get("verdict") or "").upper()


def test_g1_evidence_card_renders_similarity_not_distance() -> None:
    """Evidence Card #1 must print cos_p50 = 1 - dist (0.1422), never raw 0.8578."""
    from atlas_ds.report import build_evidence_cards

    contract = {
        "scorecard": {
            "axes": [
                {
                    "axis": "1. World Model (Lie-JEPA)",
                    "status": "FAIL",
                    "evidence": "mean_cos=-0.20 below 0.70",
                    "action": "Inspect Lie-JEPA transfer.",
                }
            ]
        },
        "ring_diagnostics": {
            "state_ticks_stratified": {
                "by_regime": [
                    {
                        "regime_name": "CRITICAL_PLASTICITY",
                        "n": 1860,
                        "metrics": {"jepa_cosine_dist": {"p50": 0.8578, "p95": 1.02}},
                    }
                ]
            }
        },
    }
    cards = build_evidence_cards(contract)
    assert len(cards) == 1
    joined = " | ".join(cards[0]["top_offenders"])
    assert "cos_p50=0.1422" in joined, f"Evidence card prints raw distance: {joined}"
    assert "cos_p50=0.8578" not in joined, f"Raw JEPA distance leaked as similarity: {joined}"


def test_g2_plateau_covariance_is_robust_and_spikes_dominate() -> None:
    """Plateau + 2% spikes: no MinCovDet RuntimeWarning, ratio < 0.10, spikes in top-3 D2."""
    from atlas_ds.eda_engine import anomaly_geometry
    from atlas_ds.stats_core import mcd_mahalanobis

    vals, spike_idx, plateau = _plateau_series()
    for col in range(plateau.shape[1]):
        acf = _lag1_acf(plateau[:, col])
        assert acf > 0.98, f"faulty fixture: plateau lag1_acf must exceed 0.98 (col {col}: {acf:.4f})"

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        geom = anomaly_geometry(vals)
        mcd = mcd_mahalanobis(vals)

    noisy = [str(w.message) for w in caught if issubclass(w.category, RuntimeWarning)]
    assert not any("Determinant has increased" in m for m in noisy), f"MinCovDet artefact: {noisy}"

    assert float(geom["outlier_ratio"]) < 0.10, f"Plateau artefact: outlier_ratio={geom['outlier_ratio']}"
    assert float(mcd["outlier_frac"]) < 0.10, f"Plateau artefact: outlier_frac={mcd['outlier_frac']}"
    assert float(mcd["max_mahalanobis2"] or 0.0) < 1e5, f"Degenerate D2: {mcd['max_mahalanobis2']}"

    d2 = np.asarray(geom["d2"], dtype=float)
    rows = np.asarray(geom["rows"], dtype=int)
    top3 = set(rows[np.argsort(d2)[-3:]].tolist())
    assert len(top3 & set(spike_idx.tolist())) >= 2, (
        f"Injected spikes missing from top-3 D2 incidents: top3={sorted(top3)} spikes={spike_idx[:5].tolist()}"
    )


def test_g3_rpc_taxonomy_complete_and_sla_legacy_key_removed() -> None:
    """Three disjoint RPC classes fully classify the 42 directive methods; legacy mixed SLA key gone."""
    from atlas_ds import census, ring_diagnostics
    from atlas_ds.ring_diagnostics import classify_rpc_method

    hot = {
        "prefetch", "atlas_recall", "recall", "get", "atlas_get", "query_graph", "atlas_query_graph",
        "remember", "atlas_remember", "set", "what_if", "atlas_what_if", "ping", "shadow_enqueue",
        "active_sensing", "atlas_active_sensing", "delete", "suspend", "unseal", "session_start",
    }
    feedback = {
        "get_stats", "stats", "atlas_stats", "task_feedback", "record_action_outcome",
        "get_epistemic_frontier", "epistemic_frontier", "atlas_epistemic_frontier", "commit_observation",
        "trajectory/ingest", "verify_audit_log", "verify_chain", "atlas_verify_chain",
    }
    batch = {
        "sync_mnemosyne", "sync_turn", "session/end", "session_end", "sleep", "sleep_sync",
        "atlas_sleep_sync", "trigger_sleep_consolidation", "memory/sleep",
    }
    assert hot.isdisjoint(feedback) and hot.isdisjoint(batch) and feedback.isdisjoint(batch)
    assert ring_diagnostics.HOT_RPC_METHODS >= hot, (
        f"hot_rpc missing: {sorted(hot - ring_diagnostics.HOT_RPC_METHODS)}"
    )
    assert ring_diagnostics.BATCH_SYNC_RPC_METHODS >= batch, (
        f"batch_sync_rpc missing: {sorted(batch - ring_diagnostics.BATCH_SYNC_RPC_METHODS)}"
    )
    ctrl = getattr(ring_diagnostics, "CONTROL_FEEDBACK_RPC_METHODS", None)
    assert ctrl is not None, "ring_diagnostics must export CONTROL_FEEDBACK_RPC_METHODS"
    assert ctrl >= feedback, f"control_feedback_rpc missing: {sorted(feedback - ctrl)}"
    assert ctrl.isdisjoint(hot) and ctrl.isdisjoint(ring_diagnostics.BATCH_SYNC_RPC_METHODS)

    # the 256/863 unclassified report methods must all land in a class
    for method in sorted(feedback | hot | batch):
        assert classify_rpc_method(method) != "unclassified_rpc", method
    assert classify_rpc_method("get_stats") == "control_feedback_rpc"
    assert classify_rpc_method("task_feedback") == "control_feedback_rpc"
    assert classify_rpc_method("commit_observation") == "control_feedback_rpc"
    assert classify_rpc_method("suspend") == "hot_rpc"
    assert classify_rpc_method("atlas_sleep_sync") == "batch_sync_rpc"

    assert "ops_rpc.latency_ms" not in census._SLA_THRESHOLDS, "legacy mixed SLA key still declared"
    assert "ops_rpc.latency_ms" not in census._SLA_PRIMARY_TABLE, "legacy mixed SLA key still mapped"
    assert census._SLA_THRESHOLDS.get("ops_rpc.control_feedback_latency_ms") == 250.0
    assert census._SLA_PRIMARY_TABLE.get("ops_rpc.control_feedback_latency_ms") == "ops_rpc"
    assert "ops_rpc.hot_latency_ms" in census._SLA_THRESHOLDS
    assert "ops_rpc.batch_sync_latency_ms" in census._SLA_THRESHOLDS

    from atlas_ds.report import _sla_category

    assert _sla_category("ops_rpc.control_feedback_latency_ms") == "control_feedback_rpc"
    assert _sla_category("ops_rpc.hot_latency_ms") == "hot_rpc"
    assert _sla_category("ops_rpc.batch_sync_latency_ms") == "batch_sync_rpc"


def test_g4_halves_drift_is_intra_pid_temporal_not_cross_pid() -> None:
    """Stationary-per-PID series -> intra H1/H2 drift is STABLE; shifted PID means live in cross_pid_drift."""
    from atlas_ds.eda_engine import halves_drift

    rng = np.random.default_rng(11)
    n_a, n_b = 600, 300
    ta = rng.normal(0.0, 1.0, size=n_a)
    tb = rng.normal(5.0, 1.0, size=n_b)  # cross-PID mean shift, stationary within each PID
    ya = rng.normal(0.0, 1.0, size=n_a)
    yb = rng.normal(0.0, 1.0, size=n_b)
    ts = np.concatenate([np.arange(n_a) * 0.5, 1000.0 + np.arange(n_b) * 0.5])
    rt = pl.DataFrame(
        {
            "pid": [100] * n_a + [101] * n_b,
            "x": np.concatenate([ta, tb]),
            "y": np.concatenate([ya, yb]),
        }
    )
    res = halves_drift(rt, ["x", "y"], ts)
    intra = res.get("intra_pid_temporal_drift")
    assert isinstance(intra, dict) and intra.get("rows"), f"halves_drift lost intra_pid_temporal_drift: keys={sorted(res)}"
    cross = res.get("cross_pid_drift")
    assert isinstance(cross, dict) and cross.get("rows"), f"cross_pid_drift section missing: keys={sorted(res)}"
    intra_rows = list(intra["rows"])
    assert {str(r["metric"]) for r in intra_rows} == {"x", "y"}, f"partial intra coverage: {intra_rows}"
    for r in intra_rows:
        assert _row_status(r) != "SHIFT", f"intra-PID temporal drift falsely SHIFT on stationary series: {r}"
    cross_rows = list(cross["rows"])
    shifted = [r for r in cross_rows if _row_status(r) == "SHIFT"]
    assert any(str(r["metric"]) == "x" for r in shifted), (
        f"cross-PID mean shift (pid100 vs pid101) must surface in cross_pid_drift: {cross_rows}"
    )
    assert res.get("drift") == intra_rows, "legacy 'drift' key must keep aliasing the intra-PID rows (L4 consumers)"


def test_g5_dirty_predicate_detects_escaped_newlines_and_case_duplicates() -> None:
    """dirty_predicate_count must catch literal backslash-n/r/t escapes; case duplicates are reported."""
    from atlas_ds.causal_sleep import case_duplicate_predicates, is_dirty_predicate

    dirty = ["daemon\\n", "daemon\\r", "daemon\\t", "daemon\n", "bad\ufffdpred", "x" * 121, "\\nleading"]
    clean = ["clean_predicate", "predicate with spaces", "relates_to", "observation", ""]
    for pred in dirty:
        assert is_dirty_predicate(pred) is True, f"escaped/control predicate not flagged: {pred!r}"
    for pred in clean:
        assert is_dirty_predicate(pred) is False, f"clean predicate falsely flagged: {pred!r}"

    dupes = case_duplicate_predicates({"Daemon": 4, "daemon": 2, "RELATES_TO": 7, "relates_to": 1, "unique": 3})
    assert isinstance(dupes, list)
    keys = {str(d.get("predicate") or d.get("normalized") or "").lower() for d in dupes}
    assert "daemon" in keys and "relates_to" in keys, f"case duplicates not reported: {dupes}"
    assert not any("unique" in k for k in keys), f"false case-duplicate group: {dupes}"


# ---------------------------------------------------------------- E2E (SOTA 2028)

def _overrides(tbl_name: str, n: int, bad_jepa: bool) -> dict[str, list[Any]]:
    """Synthetic telemetry tuned so a healthy run yields L4/L6 PASS and the jepa_fail run yields a FAIL axis."""
    import numpy as np

    out: dict[str, list[Any]] = {}
    if tbl_name == "state_ticks":
        rng = np.random.default_rng(4)
        out["u_alea_nats"] = rng.uniform(0.05, 0.30, n).tolist()
        out["u_epist_nats"] = rng.uniform(0.05, 0.45, n).tolist()
        out["u_contra_nats"] = [0.0] * n
        if bad_jepa:
            out["jepa_cosine_dist"] = [1.2] * n
    if tbl_name == "ops_recall":
        rng = np.random.default_rng(9)
        span_mcts = rng.uniform(2.0, 4.0, n)
        out["span_mcts_ms"] = span_mcts.tolist()
        out["mcts_latency_us"] = (span_mcts * 800.0).tolist()
        out["mcts_simulations"] = [32] * n
    return out


def _apply(tbl: Any, overrides: dict[str, list[Any]]) -> Any:
    import pyarrow as pa

    for col, values in overrides.items():
        idx = tbl.column_names.index(col)
        field_type = tbl.schema.field(col).type
        tbl = tbl.set_column(idx, col, pa.array(values, type=pa.float32() if pa.types.is_floating(field_type) else field_type))
    return tbl


def _write_telemetry(root: Path, *, bad_jepa: bool) -> Path:
    import pyarrow as pa
    import pyarrow.ipc as pa_ipc
    import pyarrow.parquet as pq

    sys.path.insert(0, str(REPO_ROOT / "tests"))
    from test_v364_sota_ds_platform import _make_table_batch  # type: ignore[import-not-found]

    counts = {
        "state_ticks": (3000, 800),
        "ops_recall": (1800, 400),
        "ops_write": (2400, 500),
        "ops_sleep": (160, 40),
        "ops_system2": (600, 150),
        "module_events": (300, 100),
        "ops_rpc": (500, 120),
    }
    wal = root / "wal"
    wal.mkdir(parents=True, exist_ok=True)
    for idx, (tbl_name, (pq_n, wal_n)) in enumerate(counts.items()):
        pq_dir = root / "parquet" / tbl_name / "date=2026-12-01"
        pq_dir.mkdir(parents=True, exist_ok=True)
        t_pq = _apply(
            _make_table_batch(tbl_name, pq_n, seed=10 + idx, pid=100, start_seq=1, bad_jepa=bad_jepa),
            _overrides(tbl_name, pq_n, bad_jepa),
        )
        pq.write_table(t_pq, pq_dir / f"pid=100_{idx}.parquet")
        t_wal = _apply(
            _make_table_batch(tbl_name, wal_n, seed=50 + idx, pid=100, start_seq=pq_n + 1, bad_jepa=bad_jepa),
            _overrides(tbl_name, wal_n, bad_jepa),
        )
        with pa.OSFile(str(wal / f"{tbl_name}_pid100.arrows"), "wb") as sink:
            with pa_ipc.new_stream(sink, t_wal.schema) as writer:
                writer.write_table(t_wal)
    return root


def _walk(node: Any, key: str, acc: list[Any]) -> None:
    if isinstance(node, dict):
        for k, v in node.items():
            if k == key:
                acc.append(v)
            _walk(v, key, acc)
    elif isinstance(node, list):
        for item in node:
            _walk(item, key, acc)


def _collect_loop_status(contract: Any, out: dict[str, str]) -> None:
    if isinstance(contract, dict):
        if "loop_id" in contract and "status" in contract:
            out[str(contract["loop_id"])] = str(contract["status"]).upper()
        for v in contract.values():
            _collect_loop_status(v, out)
    elif isinstance(contract, list):
        for item in contract:
            _collect_loop_status(item, out)


def test_g6_e2e_engine_then_full_cli_run(tmp_path: Path) -> None:
    """Real ATLAS engine in tmp_path (write/dedup/sleep active+noop/sop) + full `atlas_ds_cli.py run` on synthetic telemetry."""
    import asyncio

    from atlas_memory.cognition.engine import HybridMemoryEngine
    from atlas_memory.cognition.sop_baker import SleepBaker
    from atlas_memory.math.inference import CalibrationEngine
    from atlas_memory.runtime.rpc_sleep import SleepController
    from atlas_memory.spec.models import ProcedureStep, StandardProcedure
    from atlas_memory.substrate.graph_store import LadybugGraphStore
    from atlas_memory.substrate.kv_wal import VerifiedKVStore
    from atlas_memory.substrate.vector_index import DeterministicFallbackEncoder, USearchVectorStore

    # ---- real engine, strictly inside tmp_path
    kv = VerifiedKVStore(db_path=str(tmp_path / "atlas.db"), audit_db_path=str(tmp_path / "atlas_audit.db"))
    vec = USearchVectorStore(location=str(tmp_path / "vec_idx"), dimension=64, encoder=DeterministicFallbackEncoder(dimension=64))
    graph = LadybugGraphStore(db_path=str(tmp_path / "ladybug"))
    eng = HybridMemoryEngine(vector_store=vec, graph_client=graph, kv_store=kv, active_sensing_engine=None)
    eng.calibration_engine = CalibrationEngine(enabled=True)

    kv.set_state_sync("fact:aquarium:gh", "17 dGH", confidence=0.9, metadata={"source_type": "user_explicit"})
    kv.set_state_sync("fact:aquarium:gh", "17 dGH", confidence=0.9, metadata={"source_type": "user_explicit"})
    import sqlite3

    with sqlite3.connect(str(tmp_path / "atlas.db")) as conn:
        n_rows = conn.execute("SELECT COUNT(*) FROM state_variables WHERE key='fact:aquarium:gh'").fetchone()[0]
    assert n_rows == 1, f"duplicate KV row after idempotent re-write: {n_rows}"

    ctrl = SleepController(engine=eng, write_path=eng.write_path, latent_buffer=eng.latent, causal_engine=eng.causal_engine)
    ctrl.record_dirty_write(1)
    res1 = asyncio.run(ctrl._handle_trigger_sleep_consolidation({"trigger_source": "wave4_e2e_1"}))
    assert res1.get("status") == "ok", f"active sleep cycle failed: {res1}"
    res2 = asyncio.run(ctrl._handle_trigger_sleep_consolidation({"trigger_source": "wave4_e2e_2"}))
    assert res2.get("status") == "ok", f"noop sleep cycle failed: {res2}"
    assert res2.get("sleep_mode") == "noop_early_exit", f"second sleep cycle must noop: {res2}"

    baker = SleepBaker(min_frequency=1)
    procedure = StandardProcedure(
        procedure_id="sop_wave4_e2e",
        name="Dose aquarium buffer",
        signature="measure_kh -> dose_salt -> verify_kh",
        success_rate=0.9,
        invocations_count=3,
        steps=[ProcedureStep(tool_name="dose_salt", parameters={"entity": "aquarium"}, expected_outcome="kh stable", step_id=1)],
        metadata={"origin": "sleep_baking", "eligible_sessions": 3},
    )
    from atlas_memory.spec.bus import ProceduralBakeReceipt
    baked = asyncio.run(baker.bake_into_sop(procedure, kv_store=kv, write_path=eng.write_path, vector_store=None))
    assert isinstance(baked, ProceduralBakeReceipt), f"bake must return ProceduralBakeReceipt: {baked!r}"
    assert kv.get_sync("sop:procedure:sop_wave4_e2e") is not None, "baked SOP missing from KV"

    # G5 E2E: seed dirty predicates straight into the tmp LadybugDB (fixture seeding, not production write):
    # 3 escaped backslash sequences (\\n \\r \\t as literal 2-char) + a causes/CAUSES case-duplicate pair.
    seed_q = (
        "MERGE (u:Entity {name: $s}) ON CREATE SET u.entity_type='entity' "
        "MERGE (v:Entity {name: $o}) ON CREATE SET v.entity_type='entity' "
        "MERGE (u)-[r:RELATION {predicate: $p}]->(v) "
        "ON CREATE SET r.confidence=0.9, r.timestamp=1.0, r.session_id='wave4_seed', r.lag=0"
    )
    for dirty_pred in ("daemon\\n", "daemon\\r", "daemon\\t", "causes", "CAUSES"):
        assert graph.conn is not None, "LadybugGraphStore connection unavailable in tmp_path"
        graph.conn.execute(seed_q, parameters={"s": "DaemonService", "o": "AuditLog", "p": dirty_pred})
    # VerifiedKVStore.close() is a coroutine (kv_wal.py:886); closing it un-awaited leaves a
    # pending coroutine that pytest reports as PytestUnraisableExceptionWarning. Use the sync variant.
    eng.kv.close_sync()
    graph.close()

    # ---- full DS pipeline on synthetic telemetry (healthy + failing JEPA axis)
    cli = REPO_ROOT / "scripts" / "atlas_ds_cli.py"
    assert cli.is_file(), f"missing CLI: {cli}"
    for tag, bad_jepa in (("healthy", False), ("jepa_fail", True)):
        tel = _write_telemetry(tmp_path / f"tel_{tag}", bad_jepa=bad_jepa)
        out = tmp_path / f"ds_{tag}"
        proc = subprocess.run(
            [
                sys.executable, str(cli), "run",
                "--metrics-path", str(tel),
                "--db", str(tmp_path / "atlas.db"),
                "--audit-db", str(tmp_path / "atlas_audit.db"),
                "--ladybug-dir", str(tmp_path / "ladybug"),
                "--vec-db", str(tmp_path / "vec_idx_missing.sqlite"),
                "--mnemosyne-db", str(tmp_path / "mnemo_missing.db"),
                "--export-dir", str(out),
                "--overwrite",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=240,
        )
        assert proc.returncode == 0, (
            f"[{tag}] atlas_ds_cli failed rc={proc.returncode}\nSTDOUT:{proc.stdout[-4000:]}\nSTDERR:{proc.stderr[-4000:]}"
        )
        blob = proc.stdout + proc.stderr
        assert "RuntimeWarning" not in blob, f"[{tag}] RuntimeWarning leaked:\n{blob[-3000:]}"
        assert "InvalidFooter" not in blob, f"[{tag}] InvalidFooter leaked:\n{blob[-3000:]}"

        contract = json.loads((out / "ds_contract.json").read_text(encoding="utf-8"))
        for name in ("executive_scorecard.md", "census_appendix.md", "ds_contract.json", "ds_dashboard.html"):
            p = out / name
            assert p.is_file() and p.stat().st_size > 100, f"[{tag}] missing artifact {name}"

        html = (out / "ds_dashboard.html").read_text(encoding="utf-8")
        pngs = sorted(out.rglob("*.png"))
        assert len(pngs) >= 6, f"[{tag}] too few PNG figures: {[p.name for p in pngs]}"
        for png in pngs:
            assert png.stat().st_size > 5000, f"[{tag}] empty PNG: {png}"
            assert png.name in html, f"[{tag}] figure not embedded in ds_dashboard.html: {png.name}"

        errs: list[Any] = []
        _walk(contract, "rpc_errors", errs)
        assert errs, f"[{tag}] contract carries no rpc_errors block (serialization dropped it)"
        for e in errs:
            if isinstance(e, dict):
                assert int(e.get("total_errors") or 0) == 0, f"[{tag}] rpc_errors={e}"

        dirty: list[Any] = []
        _walk(contract, "dirty_predicate_count", dirty)
        assert dirty, f"[{tag}] dirty_predicate_count missing from causal_sleep audit"
        for d in dirty:
            assert int(d or 0) >= 3, f"[{tag}] escaped dirty predicates not detected (seeded 3): {d}"

        casedup: list[Any] = []
        _walk(contract, "case_duplicate_predicates", casedup)
        assert any(isinstance(c, int) and c >= 1 for c in casedup), (
            f"[{tag}] causes/CAUSES case duplicate not detected: {casedup}"
        )

        swallow: list[Any] = []
        _walk(contract, "swallow_ledger", swallow)
        for s in swallow:
            if isinstance(s, dict) and str(s.get("status") or "") == "skipped":
                continue
            if isinstance(s, dict):
                total = s.get("total") if s.get("total") is not None else s.get("total_swallowed")
                assert int(total or 0) == 0, f"[{tag}] swallow_ledger={s}"

        by_loop: dict[str, str] = {}
        _collect_loop_status(contract, by_loop)
        assert by_loop.get("L4") == "PASS", f"[{tag}] L4={by_loop.get('L4')} (all={by_loop})"
        assert by_loop.get("L6") == "PASS", f"[{tag}] L6={by_loop.get('L6')} (all={by_loop})"

        cls: list[Any] = []
        _walk(contract, "class_counts", cls)
        assert cls, f"[{tag}] class_counts absent from contract (RPC taxonomy not wired)"
        for cc in cls:
            assert int(cc.get("unclassified_rpc") or 0) == 0, f"[{tag}] unclassified RPC: {cc}"
            assert int(cc.get("control_feedback_rpc") or 0) > 0, f"[{tag}] control_feedback class empty: {cc}"

        cards = contract.get("evidence_cards")
        if not isinstance(cards, list):
            cards = build_cards_from_contract(contract)
        offenders = [
            str(o)
            for card in cards
            if isinstance(card, dict)
            for o in (card.get("top_offenders") or [])
            if "cos_p50=" in str(o)
        ]
        if bad_jepa:
            assert offenders, f"[{tag}] failing JEPA axis produced no Evidence Card offender with cos_p50: {cards!r}"
        for off in offenders:
            val = float(str(off).split("cos_p50=", 1)[1].split(")", 1)[0].split(",")[0].strip())
            assert -1.0 <= val <= 1.0, f"[{tag}] cos_p50 outside cosine similarity range [-1,1]: {off}"
            assert abs(val - 1.2) > 0.15, f"[{tag}] raw JEPA distance rendered as similarity: {off}"
            if bad_jepa:
                assert val < -0.05, f"[{tag}] cos_p50 must be negative for dist=1.2: {off}"


def build_cards_from_contract(contract: dict[str, Any]) -> list[dict[str, Any]]:
    """Fallback: rebuild Evidence Cards from a raw contract via the fixed renderer."""
    from atlas_ds.report import build_evidence_cards

    return build_evidence_cards(contract)


def test_g7_lag1_acf_plateau_halves_never_warn() -> None:
    """lag1_acf must hard-guard BOTH shifted halves: plateau + one step at head/tail.

    Pre-fix, `np.corrcoef(arr[:-1], arr[1:])` on `[1.0] + [0.0]*100` divides by a zero
    standard deviation on the constant half and emits
    `RuntimeWarning: invalid value encountered in divide` (35x per live DS run).
    """
    from atlas_ds.eda_engine import lag1_acf

    degenerate = {
        "spike_head": [1.0] + [0.0] * 100,
        "spike_tail": [0.0] * 100 + [1.0],
        "flat": [0.0] * 101,
    }
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for name, series in degenerate.items():
            got = lag1_acf(np.asarray(series, dtype=np.float64))
            assert got == 0.0, f"{name}: degenerate plateau must yield lag1_acf=0.0, got {got}"

    # A real plateau (stable runs of 100 identical rows) still measures high persistence.
    _, _, plateau = _plateau_series()
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        plateau_acf = lag1_acf(plateau[:, 0])
    assert plateau_acf > 0.98, f"true plateau lost its persistence: lag1_acf={plateau_acf}"


def test_g8_functional_rejects_split_from_rpc_errors() -> None:
    """A Z3 UNSAT reject must land in `functional_rejects`, never in `rpc_errors`.

    Two `remember` rows carry status="error": one correlated by `cid` with a blocked
    write (`ops_write.outcome == 5`, `smt_unsat_triggered == 1`), one a genuine handler
    failure (no blocked write behind it). Only the second is an operational error.
    """
    from atlas_ds.ring_diagnostics import summarize_ops_rpc

    ops_rpc = pl.DataFrame({
        "method": ["remember", "remember", "recall"],
        "status": ["error", "error", "ok"],
        "outcome": [8, 5, 1],
        "latency_ms": [3.0, 12.5, 0.4],
        "epoch_s": [1, 2, 3],
        "cid": ["c-real", "c-z3", "c-ok"],
        "pid": [7, 7, 7],
        "seq_id": [1, 2, 3],
    })
    ops_write = pl.DataFrame({
        "cid": ["c-z3", "c-real"],
        "outcome": [5, 8],
        "smt_unsat_triggered": [1, 0],
    })
    module_events = pl.DataFrame({"cid": ["c-z3"], "detail": ["BLOCKED smt_unsat_conflict reject_ungrounded"]})

    summary = summarize_ops_rpc(ops_rpc, ops_write=ops_write, module_events=module_events)
    assert summary["functional_rejects"]["total_rejects"] == 1, summary["functional_rejects"]
    assert summary["rpc_errors"]["total_errors"] == 1, summary["rpc_errors"]
    assert summary["functional_rejects"]["by_method"] == [
        {"method": "remember", "count": 1, "p95_ms": 12.5}
    ], summary["functional_rejects"]
    assert summary["rpc_errors"]["by_method"] == [{"method": "remember", "count": 1, "p95_ms": 3.0}], summary["rpc_errors"]

    # Without the cid correlation the blocked row is still an error: the split must
    # never silently reclassify an unexplained failure as an intended rejection.
    blind = summarize_ops_rpc(ops_rpc)
    assert blind["functional_rejects"]["total_rejects"] == 0, blind["functional_rejects"]
    assert blind["rpc_errors"]["total_errors"] == 2, blind["rpc_errors"]
