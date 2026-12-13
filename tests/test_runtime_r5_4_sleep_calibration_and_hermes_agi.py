"""R5-4 RED gate (T1-T4): live sleep calibration, non-blocking sleep, closed Hermes task_feedback loop
and the full AGI Hermes toolset.

Zero mocks / zero monkeypatching of production methods:
  * T1/T2 drive a REAL isolated ``AtlasDaemon`` in ``tmp_path`` over its UDS socket (conftest
    ``isolated_uds_daemon``) and the real ``SleepController``/``_fit_jepa_lie_from_lakehouse`` seams;
  * T3 exercises the real in-process fallback dispatcher against a real ``VerifiedKVStore`` and a
    real ``MnemosyneStorageBridge``/``BeamMemory`` file;
  * T4 drives the real ``AtlasUdsToolHandlers`` against the live isolated daemon.

Statement-shape contracts (graph-lock scope, span nesting, eval-free error parser) use
``inspect.getsource`` exactly like the R5-1/R5-2 gates in this repo. Everything the tests touch at
runtime lives under pytest ``tmp_path``; production ``~/.hermes`` paths are only ever stat-ed.

Directive: RING 5+4 CYCLE R5-4 (FINAL AGI CLOSURE), FAZA 1 -> FAZA 3.
"""
from __future__ import annotations

import ast
import inspect
import json
import re
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import polars as pl
import pytest

from atlas_memory.runtime import hermes_bridge, hermes_plugin, hermes_tools, rpc_sleep
from atlas_memory.spec.bus import RecallHit

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _rpc_ok(handle: Any, method: str, params: dict[str, Any] | None = None, timeout: float = 60.0) -> dict[str, Any]:
    raw = handle.rpc(method, params or {}, timeout=timeout)
    assert "error" not in raw or raw["error"] is None, f"RPC {method} returned error: {raw}"
    return dict(raw.get("result") or {})


def _source(fn: Any) -> str:
    return inspect.getsource(fn)


def _norm_quotes(src: str) -> str:
    return src.replace("'", '"')


# ---------------------------------------------------------------------------
# real VerifiedKVStore harness (T3 in-process fallback contract)
# ---------------------------------------------------------------------------


@pytest.fixture()
def real_kv_engine(tmp_path: Path) -> Any:
    from atlas_memory.substrate.kv_wal import VerifiedKVStore

    kv = VerifiedKVStore(db_path=str(tmp_path / "r54_kv.db"), audit_db_path=str(tmp_path / "r54_audit.db"))
    engine = SimpleNamespace(kv=kv, write_path=None)
    try:
        yield engine
    finally:
        kv.close_sync()


class _FallbackProvider:
    """Hand-built provider surface for the documented in-process fallback entry point."""

    def __init__(self, engine: Any, session_id: str = "sess_r54_fallback") -> None:
        self._engine = engine
        self._session_id = session_id
        self._mnemosyne = None

    def _get_fallback_engine(self) -> Any:
        return self._engine

    def invalidate_prefetch_cache(self) -> None:
        return None


def _seed_fallback_fact(engine: Any, key: str, value: str, confidence: float = 0.6) -> str:
    """Writes through the audited inner gate (the only sanctioned non-write_path channel)."""
    gate_key = f"{hermes_plugin.FALLBACK_KV_PREFIX}{key}"
    engine.kv.inner_gate_write_sync(
        gate_key, value, source_module="runtime.hermes_plugin", confidence=confidence, reason="r54_seed"
    )
    return gate_key


# ===========================================================================
# R5-4-T1: live external calibration from the daemon, ops_sleep parity,
#          live telemetry_report identity, base_dir/HERMES_HOME isolation,
#          Ring-4 vectorized read_calibration_pairs
# ===========================================================================


@pytest.mark.requires_encoder
def test_t1_daemon_sleep_refits_live_external_calibration(isolated_uds_daemon: Any) -> None:
    """recall -> record_action_outcome pairs must reach the sleep refit (no dead `n_samples=0`)."""
    sess = "sess_r54_t1_calib"
    rem = _rpc_ok(
        isolated_uds_daemon,
        "remember",
        {
            "key": "fact:r54:calib_gateway",
            "value": "Gateway calib-r54 uses AS65400 peer 10.54.0.4 on vlan54.",
            "confidence": 0.92,
            "session_id": sess,
        },
    )
    assert rem.get("status") == "ok" and rem.get("persisted"), rem

    for i in range(6):
        rec = _rpc_ok(
            isolated_uds_daemon,
            "recall",
            {
                "query": f"Gateway calib-r54 AS65400 vlan54 step {i}",
                "session_id": sess,
                "force": True,
                "limit": 4,
            },
        )
        assert rec.get("status") == "ok", rec
        ack = _rpc_ok(
            isolated_uds_daemon,
            "record_action_outcome",
            {
                "plan_id": "",
                "action": "verify_gateway_peer",
                "observed_outcome": "peer established" if (i % 2 == 0) else "peer timeout",
                "success": bool(i % 2 == 0),
                "session_id": sess,
            },
        )
        assert "action" in ack, ack

    slp = _rpc_ok(
        isolated_uds_daemon,
        "trigger_sleep_consolidation",
        {"session_id": sess, "min_calib_samples": 4},
        timeout=120.0,
    )
    assert slp.get("status") == "ok", slp

    cal = slp.get("calibration") or {}
    assert int(cal.get("n_samples") or 0) >= 4, (
        f"sleep refit saw n_samples={cal.get('n_samples')!r} after 6 recall->outcome pairs: {cal}"
    )
    assert str(cal.get("status") or "") != "noop_no_external_ground_truth", cal


@pytest.mark.requires_encoder
def test_t1_ops_sleep_stats_survive_daemon_restart(isolated_uds_daemon: Any) -> None:
    """get_stats()['sleep_cycles_completed'] >= 1 before AND after a real daemon restart."""
    slp = _rpc_ok(
        isolated_uds_daemon,
        "trigger_sleep_consolidation",
        {"session_id": "sess_r54_t1_cycle"},
        timeout=120.0,
    )
    assert slp.get("status") == "ok", slp

    before = _rpc_ok(isolated_uds_daemon, "get_stats", {})
    assert int(before.get("sleep_cycles_completed") or 0) >= 1, (
        f"sleep_cycles_completed before restart: {before.get('sleep_cycles_completed')!r}"
    )

    isolated_uds_daemon.restart(timeout=30.0)

    after = _rpc_ok(isolated_uds_daemon, "get_stats", {})
    assert int(after.get("sleep_cycles_completed") or 0) >= 1, (
        f"sleep_cycles_completed did not survive restart: {after.get('sleep_cycles_completed')!r}"
    )


@pytest.mark.requires_encoder
def test_t1_telemetry_report_publishes_live_daemon_identity(isolated_uds_daemon: Any) -> None:
    """telemetry_report must describe the SERVING daemon, not an uninitialized SleepController."""
    stats = _rpc_ok(isolated_uds_daemon, "get_stats", {})
    rep = _rpc_ok(isolated_uds_daemon, "telemetry_report", {}, timeout=30.0)

    assert rep.get("status") == "ok", rep
    assert rep.get("pid") == isolated_uds_daemon.pid(), rep.get("pid")
    assert rep.get("serving") is True, (
        f"telemetry_report serving={rep.get('serving')!r} — controller not bound to the daemon"
    )
    assert str(rep.get("socket") or "") == str(isolated_uds_daemon.sock_path), (
        f"telemetry_report socket={rep.get('socket')!r} (expected {isolated_uds_daemon.sock_path})"
    )
    assert rep.get("has_graph_client") is True, rep.get("has_graph_client")
    assert rep.get("has_active_sensing") is True, rep.get("has_active_sensing")

    cog = rep.get("cognitive_state") or {}
    assert isinstance(cog, dict) and cog, f"empty cognitive_state: {cog!r}"
    assert str(cog.get("epistemic_regime") or "").strip() != "", f"cognitive_state has no regime: {cog!r}"
    assert float(cog.get("free_energy_F", -1.0)) == pytest.approx(float(stats.get("free_energy_F", -2.0)), abs=1e-6), (
        f"cognitive_state is not sourced from live stats: {cog!r} vs stats free_energy_F={stats.get('free_energy_F')!r}"
    )


@pytest.mark.requires_encoder
def test_t1_sleep_paths_are_scoped_to_base_dir_and_hermes_home(isolated_uds_daemon: Any) -> None:
    """Sleep-side artifacts must resolve through base_dir/HERMES_HOME — never the home/legacy roots."""
    mod_src = _source(rpc_sleep)
    assert "Path.home()" not in mod_src, (
        "sleep paths must resolve via resolve_hermes_home()/base_dir, not Path.home() "
        "(isolated daemon would write production skills/mnemosyne roots)"
    )
    assert "resolve_hermes_home" in mod_src, "sleep module must delegate home resolution to spec.paths"
    assert re.search(r"run_mnemosyne_r5_consolidation\(\s*\)", mod_src) is None, (
        "mnemosyne consolidation is called without an explicit db_path — an isolated base_dir would "
        "consolidate the production store or a home-derived db"
    )

    handler_src = _source(rpc_sleep.SleepController._handle_trigger_sleep_consolidation)
    assert "Path.home()" not in handler_src, (
        f"skills_dir fallback still uses Path.home(): {handler_src[handler_src.find('skills_dir'):][:160]!r}"
    )

    # Behavioural guard on the REAL user home: standalone cleanup must never touch production roots.
    prod_root = Path.home() / ".hermes"
    prod_db = prod_root / "mnemosyne" / "data" / "mnemosyne.db"
    prod_skills = prod_root / "skills" / "baked-skills"
    before_db = (prod_db.stat().st_mtime_ns, prod_db.stat().st_size) if prod_db.is_file() else None
    before_skills = sorted(p.name for p in prod_skills.glob("*")) if prod_skills.is_dir() else None

    dry = _rpc_ok(
        isolated_uds_daemon,
        "trigger_sleep_consolidation",
        {"session_id": "sess_r54_t1_iso", "dry_run": True},
        timeout=120.0,
    )
    assert dry.get("status") == "ok", dry

    after_db = (prod_db.stat().st_mtime_ns, prod_db.stat().st_size) if prod_db.is_file() else None
    after_skills = sorted(p.name for p in prod_skills.glob("*")) if prod_skills.is_dir() else None
    assert after_db == before_db, f"isolated sleep touched {prod_db}: {before_db} -> {after_db}"
    assert after_skills == before_skills, f"isolated sleep touched {prod_skills}: {before_skills} -> {after_skills}"


def test_t1_read_calibration_pairs_is_ring4_vectorized() -> None:
    """Ring 4: no per-row to_pylist/to_pydict in read_calibration_pairs and no polars/pandas/duckdb/sqlite3."""
    import atlas_memory.telemetry as telemetry_pkg
    from atlas_memory.telemetry.pipeline import TelemetryEngine

    src = _source(TelemetryEngine.read_calibration_pairs)
    assert "to_pylist" not in src, "read_calibration_pairs must dedupe with vectorized numpy/pyarrow, not to_pylist()"
    assert "to_pydict" not in src, "read_calibration_pairs must not materialise python dicts per row"
    assert "np.unique" in src, "read_calibration_pairs lost its vectorized (pid, seq_id) dedupe"

    banned = {"polars", "pandas", "duckdb", "sqlite3"}
    offenders: dict[str, set[str]] = {}
    for py in sorted((Path(telemetry_pkg.__file__).parent).glob("*.py")):
        tree = ast.parse(py.read_text(encoding="utf-8"))
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        hit = imported & banned
        if hit:
            offenders[py.name] = hit
    assert not offenders, f"Ring 4 telemetry imports banned analytics engines: {offenders}"


# ===========================================================================
# R5-4-T2: non-blocking sleep, atomic graph reconciliation under _graph_lock,
#          single "wal" span, columnar/base_dir-scoped Lie-JEPA fit
# ===========================================================================


class _LatentFitStub:
    """Hand-built latent surface consumed by the Lie-JEPA fit (no production code replaced)."""

    def encode_action(self, plan: Any) -> np.ndarray:
        return np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64)

    def fit_lie_generator_from_transitions(
        self, z0: Any, a0: Any, z1: Any, epochs: int = 4, lr: float = 0.10
    ) -> dict[str, Any]:
        return {
            "n_pairs": int(np.asarray(z0).shape[0]),
            "mean_cos_action": 0.91,
            "delta_cos": 0.12,
            "wilcoxon_p": 0.01,
        }


def test_t2_jepa_lie_fit_is_columnar_and_base_dir_scoped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """_fit_jepa_lie_from_lakehouse must be columnar Polars/NumPy and read <base_dir>/trajectories.parquet."""
    fn = rpc_sleep._fit_jepa_lie_from_lakehouse
    params = inspect.signature(fn).parameters
    assert "base_dir" in params, f"_fit_jepa_lie_from_lakehouse lacks base_dir (params={list(params)})"

    src = _source(fn)
    fn_tree = ast.parse(src)
    attr_calls = [
        ast.unparse(node.func)
        for node in ast.walk(fn_tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    ]
    to_list_calls = [call for call in attr_calls if "to_list" in call]
    assert not to_list_calls, f"Lie-JEPA fit still materialises python lists per column: {to_list_calls}"
    assert re.search(r"for\s+i\s+in\s+range\(len\(", src) is None, "Lie-JEPA fit still loops row-by-row in python"

    base = tmp_path / "daemon_base"
    base.mkdir()
    pl.DataFrame(
        {
            "session_id": ["sess_lie"] * 3,
            "latent_vector": [[1.0, 0.0], [1.0, 0.1], [0.9, 0.2]],
            "action_name": ["inspect", "verify_peer", "inspect"],
        }
    ).write_parquet(base / "trajectories.parquet")

    decoy = tmp_path / "global_root"
    decoy.mkdir()
    pl.DataFrame(
        {
            "session_id": ["sess_decoy"] * 6,
            "latent_vector": [[1.0, 0.0, 0.0]] * 6,
            "action_name": ["decoy"] * 6,
        }
    ).write_parquet(decoy / "trajectories.parquet")
    monkeypatch.setenv("ATLAS_DIR", str(decoy))

    stub = _LatentFitStub()
    res = fn(None, stub, base_dir=base)
    assert res.get("status") == "fitted", f"base_dir parquet not fitted: {res}"
    assert int(res.get("n_pairs") or 0) >= 1, res

    empty = tmp_path / "empty_base"
    empty.mkdir()
    missing = fn(None, stub, base_dir=empty)
    assert missing.get("status") == "no_parquet", f"missing base_dir parquet must be a no-op, got {missing}"


def test_t2_jepa_lie_fit_handles_arrow_fixed_shape_tensor_parquet(tmp_path: Path) -> None:
    """_fit_jepa_lie_from_lakehouse must read native Arrow fixed_shape_tensor Parquet zero-copy without Polars cast errors."""
    from atlas_memory.spec.models import ActionPlan, LatentState, PredictedTransition
    from atlas_memory.substrate.checkpoints import ArrowTrajectoryBuffer

    base = tmp_path / "fst_base"
    base.mkdir()
    dim = 32
    buf = ArrowTrajectoryBuffer(state_dim=dim)
    for step in range(4):
        vec = np.zeros(dim, dtype=np.float32)
        vec[step % dim] = 1.0
        vec[(step + 1) % dim] = 0.25
        state = LatentState(vector=vec.tolist(), dimension=dim, step_index=step + 1, timestamp=1700000000.0 + step)
        tr = PredictedTransition(
            previous_state=state,
            action=ActionPlan(name="inspect" if step % 2 == 0 else "verify_peer"),
            predicted_state=state,
            simulated_reward=0.1,
            uncertainty=0.05,
        )
        buf.append_transition(tr, session_id="sess_fst")

    assert buf.sync_to_default_parquet(base) is True
    assert (base / "trajectories.parquet").is_file()

    stub = _LatentFitStub()
    res = rpc_sleep._fit_jepa_lie_from_lakehouse(None, stub, base_dir=base)
    assert res.get("status") == "fitted", f"FST Parquet fit failed: {res}"
    assert int(res.get("n_pairs") or 0) == 3, res


def test_t2_graph_reconcile_is_atomic_under_graph_lock() -> None:
    """reconcile_graph_drift_sync + re-hydration must be ONE critical section under g_rec._graph_lock."""
    mod_src = _source(rpc_sleep)
    assert "_graph_lock" in mod_src, (
        "sleep graph reconciliation never takes the graph store's _graph_lock "
        "(concurrent recall can observe the cleared intermediate graph)"
    )

    tree = ast.parse(mod_src)
    segs: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            seg = ast.get_source_segment(mod_src, node) or ""
            if "hydrate_from_disk_sync" in seg or "clear()" in seg:
                segs.append(seg)
    assert segs, "no function performs graph clear/re-hydration in rpc_sleep"
    assert any(
        "_graph_lock" in seg and (re.search(r"with\s+lock\s*:", seg) or re.search(r"with\s+[\w\.]*_graph_lock\s*:", seg))
        for seg in segs
    ), "graph clear/re-hydrate is not lexically inside a _graph_lock critical section"

    finalize_src = _source(rpc_sleep.SleepController._phase_finalize_sleep_checkpoint)
    assert re.search(r"to_thread\([^)]*reconcile", finalize_src), (
        "graph reconcile/re-hydration is not dispatched off the event loop (asyncio.to_thread)"
    )


def test_t2_sleep_is_off_loop_and_wal_span_is_single() -> None:
    """Heavy sleep phases leave the event loop; the 'wal' span is opened once per cycle (never nested)."""
    handler_src = _source(rpc_sleep.SleepController._handle_trigger_sleep_consolidation)
    finalize_src = _source(rpc_sleep.SleepController._phase_finalize_sleep_checkpoint)

    assert "asyncio.to_thread" in handler_src, (
        "sleep introspection still runs synchronously on the event loop (non-blocking contract)"
    )
    wal = re.compile(r"""span\(\s*["']wal["']\s*\)""")
    handler_wal = bool(wal.search(handler_src))
    finalize_wal = bool(wal.search(finalize_src))
    assert not (handler_wal and finalize_wal), (
        "double-nested tracker.span('wal'): the handler wraps the finalize call and the finalize opens it again"
    )


# ===========================================================================
# R5-4-T3: closed task_feedback loop, session-scoped prefetch cache,
#          dict-safe in-process fallback on real VerifiedKVStore,
#          evaluated HN home resolution
# ===========================================================================


def test_t3_fallback_get_returns_clean_value(real_kv_engine: Any) -> None:
    """atlas_get on a real KV dict record returns the value, never str(dict)."""
    key = "fact:r54:fallback_get"
    value = "Grafana dashboard r54getz port 3443"
    _seed_fallback_fact(real_kv_engine, key, value)
    out = hermes_plugin.handle_in_process_tool_call(_FallbackProvider(real_kv_engine), "atlas_get", {"key": key})
    assert out.get("found") is True, out
    assert out.get("state") == value, f"atlas_get returned {out.get('state')!r} instead of the clean value"


def test_t3_fallback_recall_matches_value_content(real_kv_engine: Any) -> None:
    """atlas_recall searches the KV `value`, not only the key string."""
    key = "fact:r54:fallback_recall"
    value = "Cluster r54recz witness token delta"
    _seed_fallback_fact(real_kv_engine, key, value)
    out = hermes_plugin.handle_in_process_tool_call(
        _FallbackProvider(real_kv_engine), "atlas_recall", {"query": "r54recz"}
    )
    objects = [str(r.get("object") or "") for r in (out.get("records") or [])]
    assert out.get("count", 0) >= 1, f"atlas_recall found nothing for a value token: {out}"
    assert any("r54recz" in obj for obj in objects), f"recalled records lack the value match: {objects}"


def test_t3_fallback_task_feedback_updates_dict_confidence(real_kv_engine: Any) -> None:
    """atlas_task_feedback must move confidence on a dict record without raising AttributeError."""
    key = "fact:r54:fallback_feedback"
    gate_key = _seed_fallback_fact(real_kv_engine, key, "Feedback fact r54feedz value", confidence=0.6)
    out = hermes_plugin.handle_in_process_tool_call(
        _FallbackProvider(real_kv_engine),
        "atlas_task_feedback",
        {"key": key, "task_success": True, "delta": 0.05},
    )
    assert float(out.get("updated_confidence", -1.0)) == pytest.approx(0.65, abs=1e-6), out
    persisted = real_kv_engine.kv.get_sync(gate_key) or {}
    assert float(persisted.get("confidence", -1.0)) == pytest.approx(0.65, abs=1e-6), (
        f"task_feedback was not persisted to the KV record: {persisted.get('confidence')!r}"
    )


def test_t3_fallback_verify_chain_uses_audit_log(real_kv_engine: Any) -> None:
    """atlas_verify_chain must call verify_audit_log_sync and report verified=True on a healthy chain."""
    _seed_fallback_fact(real_kv_engine, "fact:r54:fallback_chain", "Chain fact r54chainz value")
    out = hermes_plugin.handle_in_process_tool_call(_FallbackProvider(real_kv_engine), "atlas_verify_chain", {})
    assert out.get("status") == "ok", out
    assert out.get("verified") is True, f"healthy audit chain reported as unverified: {out}"
    assert int(out.get("chain_length") or 0) >= 1, out


def test_t3_fallback_remember_persists_without_mnemosyne(real_kv_engine: Any) -> None:
    """ATLAS persistence alone is success: no Mnemosyne must still yield persisted=True."""
    key = "fact:r54:fallback_remember"
    out = hermes_plugin.handle_in_process_tool_call(
        _FallbackProvider(real_kv_engine),
        "atlas_remember",
        {"key": key, "value": "Remembered fact r54remz value", "confidence": 0.8},
    )
    assert out.get("persisted") is True, f"ATLAS write reported as non-persisted without Mnemosyne: {out}"
    stored = real_kv_engine.kv.get_sync(f"{hermes_plugin.FALLBACK_KV_PREFIX}{key}")
    assert stored is not None, f"in-process remember did not persist the key: {key}"


def test_t3_mnemosyne_prefetch_filters_tool_noise(tmp_path: Path) -> None:
    """MnemosyneStorageBridge.prefetch() filters [TOOL_CALL]/[TOOL] noise exactly like recall_records()."""
    bridge = hermes_bridge.MnemosyneStorageBridge(db_path=str(tmp_path / "r54_mn.db"), hermes_home=str(tmp_path / "hh"))
    beam = bridge.get_beam("sess_r54_noise")
    beam.remember("[TOOL_CALL] r54noisez alfa bravo charlie delta payload", source="tool", importance=0.30)

    noisy = bridge.prefetch("r54noisez alfa bravo charlie delta payload", session_id="sess_r54_noise")
    assert "tool_call" not in noisy.lower(), f"tool-call noise leaked through prefetch(): {noisy[:240]!r}"

    beam.remember("r54cleanz gateway alpha bravo charlie consolidated evidence", source="conversation", importance=0.6)
    clean = bridge.prefetch("r54cleanz gateway alpha bravo charlie", session_id="sess_r54_noise")
    assert "r54cleanz" in clean, f"positive control failed — clean fact not prefetched: {clean[:240]!r}"


class _InlineWorker:
    """Executes submitted callables synchronously so the remember payload is observable."""

    def __init__(self) -> None:
        self.submitted: list[Any] = []

    def submit(self, fn: Any) -> bool:
        self.submitted.append(fn)
        return True

    def drain(self, timeout: float = 2.0) -> bool:
        return True


class _SupplementSource:
    def recall_records(self, query: str, *, session_id: str = "", top_k: int = 10) -> tuple[RecallHit, ...]:
        return (
            RecallHit(
                key="mnemosyne:wm:r54supp",
                value="r54supp gateway alpha marker words consolidated evidence from operator",
                confidence=0.72,
                score=0.9,
            ),
        )


class _SupplementProvider:
    def __init__(self) -> None:
        self._mnemosyne = _SupplementSource()
        self._worker = _InlineWorker()
        self.remembered: list[tuple[str, dict[str, Any]]] = []

    def _ensure_mnemosyne_initialized(self, session_id: str = "") -> None:
        return None

    def _call_uds_sync(self, method: str, params: dict[str, Any] | None = None) -> Any:
        self.remembered.append((method, dict(params or {})))
        return {"status": "ok"}

    def _record_injected_facts(self, records: Any) -> None:
        return None


def test_t3_supplement_remember_payload_carries_session_id() -> None:
    """supplement_prefetch_from_mnemosyne must remember facts under the caller's session (no global leak)."""
    provider = _SupplementProvider()
    block = hermes_bridge.supplement_prefetch_from_mnemosyne(
        provider,
        "r54supp gateway alpha marker words",
        "sess_r54_sup",
        {"records": [], "reason": "ok"},
        lambda recs, max_object_chars=1200: "supplement-block",
    )
    assert block == "supplement-block", block
    for fn in provider._worker.submitted:
        fn()

    remember_calls = [params for method, params in provider.remembered if method == "remember"]
    assert remember_calls, f"supplement never remembered the fact over UDS: {provider.remembered}"
    assert all(p.get("session_id") == "sess_r54_sup" for p in remember_calls), (
        f"supplement remember lost the session boundary: {remember_calls}"
    )


@pytest.mark.requires_encoder
def test_t3_uds_prefetch_registers_injected_facts_and_closes_feedback_loop(isolated_uds_daemon: Any) -> None:
    """UDS prefetch must feed _last_injected_facts so on_session_end can emit atlas_task_feedback."""
    sess = "sess_r54_prefetch_loop"
    key = "fact:r54:prefetch_fact"
    value = "r54pfz token gateway delta echo port 3443"
    rem = _rpc_ok(
        isolated_uds_daemon, "remember", {"key": key, "value": value, "confidence": 0.80, "session_id": sess}
    )
    assert rem.get("persisted"), rem
    _rpc_ok(
        isolated_uds_daemon,
        "recall",
        {"query": value, "session_id": sess, "force": True, "limit": 4},
    )

    provider = hermes_plugin.AtlasMemoryProvider(socket_path=str(isolated_uds_daemon.sock_path))
    provider._mnemosyne = None
    try:
        block = provider.prefetch(value, session_id=sess)
        assert block.strip() != "", f"prefetch returned no context block (last={provider._last_prefetch!r})"
        assert provider._last_injected_facts, (
            f"UDS prefetch path did not register injected facts (last={provider._last_prefetch!r})"
        )

        before = _rpc_ok(isolated_uds_daemon, "get", {"key": key}).get("state") or {}
        provider.on_session_end([{"role": "user", "content": "r54pfz confirm", "session_id": sess}])
        after = _rpc_ok(isolated_uds_daemon, "get", {"key": key}).get("state") or {}
        conf_before = float(before.get("confidence") or 0.0)
        conf_after = float(after.get("confidence") or 0.0)
        assert conf_after != pytest.approx(conf_before, abs=1e-9), (
            f"closed task_feedback loop did not move confidence ({conf_before} -> {conf_after})"
        )
    finally:
        provider.shutdown()


@pytest.mark.requires_encoder
def test_t3_queue_prefetch_cache_is_session_scoped(isolated_uds_daemon: Any) -> None:
    """queue_prefetch caches per (session_id, query); another session must never inherit the block."""
    sess_a, sess_b = "sess_r54_qA", "sess_r54_qB"
    query = "r54qxz queue scope alpha bravo charlie delta"
    rem = _rpc_ok(
        isolated_uds_daemon,
        "remember",
        {"key": "fact:r54:queue_scope", "value": query, "confidence": 0.85, "session_id": sess_a},
    )
    assert rem.get("persisted"), rem
    _rpc_ok(isolated_uds_daemon, "recall", {"query": query, "session_id": sess_a, "force": True, "limit": 4})

    provider = hermes_plugin.AtlasMemoryProvider(socket_path=str(isolated_uds_daemon.sock_path))
    provider._mnemosyne = None
    try:
        provider.queue_prefetch(query, session_id=sess_a)
        deadline = time.time() + 20.0
        while time.time() < deadline and not (provider._queued_context or "").strip():
            time.sleep(0.1)
        cached = provider._queued_context or ""
        assert cached.strip() != "", f"queue_prefetch produced no cached context (last={provider._last_prefetch!r})"
        assert isinstance(provider._queued_query, tuple), (
            f"prefetch cache key is not (session_id, query): {provider._queued_query!r}"
        )
        assert provider._queued_query[0] == sess_a, provider._queued_query

        bleed = provider.prefetch(query, session_id=sess_b)
        assert "r54qxz" not in bleed, f"session B received session A's cached prefetch block: {bleed[:240]!r}"
    finally:
        provider.shutdown()


def test_t3_on_session_end_gates_uds_ok_on_non_none_result() -> None:
    """uds_ok may only be True when session/end returned a non-None result (in-process fallback otherwise)."""
    src = _source(hermes_plugin.AtlasMemoryProvider.on_session_end)
    assert "uds_ok = True" not in src, (
        "on_session_end marks the UDS path healthy unconditionally — a `None` session/end result is ignored"
    )
    assert re.search(r"uds_ok\s*=\s*[A-Za-z_][\w\.]*\s+is\s+not\s+None", src), (
        "uds_ok must be derived from the session/end result (`res is not None`)"
    )


def test_t3_resolve_hermes_home_delegates_without_recursive_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_resolve_hermes_home delegates to spec.paths.resolve_hermes_home (no /opt or /home globbing)."""
    src = _source(hermes_bridge._resolve_hermes_home)
    assert ".glob(" not in src, f"_resolve_hermes_home still scans the filesystem recursively: {src!r}"
    assert "resolve_hermes_home" in src, "home resolution must delegate to atlas_memory.spec.paths.resolve_hermes_home"

    home = tmp_path / "r54_home"
    monkeypatch.setenv("HERMES_HOME", str(home))
    assert hermes_bridge._resolve_hermes_home() == str(home)
    assert hermes_bridge._resolve_hermes_home(str(tmp_path / "explicit")) == str(tmp_path / "explicit")


# ===========================================================================
# R5-4-T4: full AGI toolset — schema/handler presence, live RPC round-trips,
#          epistemic atlas_remember payload, eval-free RPC error parsing
# ===========================================================================


def _schema_names() -> set[str]:
    return {str(s.get("function", {}).get("name") or "") for s in hermes_tools.ATLAS_TOOL_SCHEMAS}


def test_t4_agi_tool_schemas_handlers_and_registry() -> None:
    """atlas_record_action_outcome & atlas_epistemic_frontier exist in schemas, handlers and SCHEMA_MAP."""
    names = {"atlas_record_action_outcome", "atlas_epistemic_frontier"}
    missing_schemas = names - _schema_names()
    assert not missing_schemas, f"ATLAS_TOOL_SCHEMAS is missing {sorted(missing_schemas)}"

    missing_handlers = names - set(hermes_tools.AtlasUdsToolHandlers(Path("/tmp/r54.sock")).as_dict())
    assert not missing_handlers, f"AtlasUdsToolHandlers.as_dict() is missing {sorted(missing_handlers)}"

    missing_map = names - set(hermes_tools.AtlasToolRegistry.SCHEMA_MAP)
    assert not missing_map, f"AtlasToolRegistry.SCHEMA_MAP is missing {sorted(missing_map)}"

    for tool_name in sorted(names):
        handler = getattr(hermes_tools.AtlasUdsToolHandlers(Path("/tmp/r54.sock")), f"handle_{tool_name}", None)
        assert callable(handler), f"AtlasUdsToolHandlers has no callable handle_{tool_name}"


@pytest.mark.requires_encoder
def test_t4_record_action_outcome_handler_round_trip(isolated_uds_daemon: Any) -> None:
    """atlas_record_action_outcome sends RPC record_action_outcome and returns the daemon ack."""
    handlers = hermes_tools.AtlasUdsToolHandlers(isolated_uds_daemon.sock_path)
    res = handlers.handle_atlas_record_action_outcome(
        {
            "plan_id": "",
            "observed_outcome": "r54 outcome observed",
            "success": True,
            "action": "verify_r54_peer",
            "session_id": "sess_r54_t4_outcome",
        }
    )
    assert isinstance(res, dict), res
    assert res.get("status") == "ok", f"tool did not reach the daemon record_action_outcome RPC: {res}"
    assert "action" in res, f"daemon ack lacks the executed action: {res}"


@pytest.mark.requires_encoder
def test_t4_epistemic_frontier_handler_round_trip(isolated_uds_daemon: Any) -> None:
    """atlas_epistemic_frontier sends RPC get_epistemic_frontier and returns the open frontier."""
    handlers = hermes_tools.AtlasUdsToolHandlers(isolated_uds_daemon.sock_path)
    res = handlers.handle_atlas_epistemic_frontier({"limit": 5})
    assert isinstance(res, dict), res
    assert res.get("status") == "ok", f"tool did not reach get_epistemic_frontier: {res}"
    assert isinstance(res.get("frontier"), list), f"frontier payload missing: {res}"
    assert "open_count" in res, res


@pytest.mark.requires_encoder
def test_t4_remember_forwards_epistemic_arguments(isolated_uds_daemon: Any) -> None:
    """atlas_remember must forward predicate/premises/supersedes/source_type/metadata to RPC set."""
    handlers = hermes_tools.AtlasUdsToolHandlers(isolated_uds_daemon.sock_path)
    res = handlers.handle_atlas_remember(
        {
            "key": "fact:r54:t4_epistemic",
            "value": "r54epi forwarded epistemic payload",
            "confidence": 0.88,
            "session_id": "sess_r54_t4_epi",
            "predicate": "uses",
            "premises": ["fact:r54:premise"],
            "supersedes": "fact:r54:older",
            "source_type": "tool_output",
            "metadata": {"r54_tag": "epi"},
        }
    )
    assert res.get("status") == "ok", res
    assert res.get("persisted") is True, f"remember with epistemic args was not persisted: {res}"

    key = str(res.get("key") or "fact:r54:t4_epistemic")
    state = _rpc_ok(isolated_uds_daemon, "get", {"key": key}).get("state") or {}
    meta = state.get("metadata") or {}
    assert meta.get("premises") == ["fact:r54:premise"], f"premises not forwarded to RPC set: {meta}"
    assert str(meta.get("predicate") or "") == "uses", f"predicate not forwarded: {meta}"
    assert str(meta.get("source_type") or "") == "tool_output", f"source_type not forwarded: {meta}"
    assert meta.get("r54_tag") == "epi", f"metadata not forwarded: {meta}"


def test_t4_rpc_error_message_parser_is_eval_free() -> None:
    """_extract_rpc_error_message parses without ast.literal_eval and survives JSON-literal details."""
    src = _source(hermes_tools._extract_rpc_error_message)
    module_src = _source(hermes_tools)
    called_names = {
        ast.unparse(node.func)
        for node in ast.walk(ast.parse(src))
        if isinstance(node, ast.Call)
    }
    assert not any(name.endswith("literal_eval") for name in called_names), "RPC error parsing still calls the eval-family parser"
    assert re.search(r"^\s*import ast\b", module_src, re.MULTILINE) is None, "hermes_tools still imports ast"

    json_detail = '{"message": "rpc gate rejected", "retryable": true}'
    assert hermes_tools._extract_rpc_error_message(json_detail) == "rpc gate rejected", (
        f"JSON-literal detail not parsed safely: {hermes_tools._extract_rpc_error_message(json_detail)!r}"
    )
    repr_detail = "{'message': 'legacy repr detail', 'cause': <SocketError>}"
    assert hermes_tools._extract_rpc_error_message(repr_detail) == "legacy repr detail", (
        f"python-repr detail not parsed safely: {hermes_tools._extract_rpc_error_message(repr_detail)!r}"
    )
    assert json.dumps({}) == "{}"
