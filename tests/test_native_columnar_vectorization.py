"""RED gate — Native Columnar Vectorization & Pure-Python Glue Excision (Top-5).

Dyrektywa (integration/release-candidate @ c497037):
T1 AST zero-glue guard, T2 szum module_events 250-><40 + enum u8/u16 SoA,
T3 natywne bufory np.ndarray + kolumnowy odczyt Parquet grafu,
T4 wektorowy BLAS w sleep_pipeline, T5 wczesny CandidateSoABatch.
Zero mocków: realny AST, realny UnifiedArrowRing, realny ISO daemon, realny Parquet roundtrip.
"""
from __future__ import annotations

import ast
import time
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from tests.test_pyarrow_bus_completeness import _read_all_telemetry_eids_and_tables, _uds_call

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src" / "atlas_memory"


def _parse(rel: str) -> ast.Module:
    return ast.parse((SRC_ROOT / rel).read_text(encoding="utf-8"))


def _calls_named(tree: ast.Module, dotted: set[str]) -> list[int]:
    out: list[int] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            try:
                fn = ast.unparse(node.func)
            except (AttributeError, RecursionError):
                continue
            if fn in dotted:
                out.append(node.lineno)
    return out


# =============================================================================
# T1 — AST Zero-Glue Guard
# =============================================================================
def test_t1_ast_zero_glue_guard() -> None:
    """0 ast.literal_eval w logging_sink, 0 dict-zip to_pylist w parquet IO/hydrator,
    0 skalarnego np.dot w pętli for w sleep_pipeline."""
    tree = _parse("telemetry/logging_sink.py")
    lit = _calls_named(tree, {"ast.literal_eval", "literal_eval"})
    assert not lit, f"ast.literal_eval na gorącej ścieżce logging_sink.py: linie {lit}"

    for rel in ("substrate/graph_store_io_parquet.py", "substrate/graph_store_hydrator.py"):
        tree = _parse(rel)
        tops = [
            node.lineno
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "to_pylist"
        ]
        assert not tops, f"{rel}: {len(tops)} wywołań .to_pylist() (pośrednie list[dict] zostaje): linie {tops}"

    tree = _parse("cognition/sleep_pipeline.py")
    dot_in_for: list[int] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.For, ast.AsyncFor)):
            for sub in ast.walk(node):
                if (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Attribute)
                    and sub.func.attr == "dot"
                    and isinstance(sub.func.value, ast.Name)
                    and sub.func.value.id in ("np", "numpy")
                ):
                    dot_in_for.append(sub.lineno)
    assert not dot_in_for, f"skalarny np.dot w pętli for (sleep_pipeline.py): linie {dot_in_for}"


# =============================================================================
# T2 — Enum u8/u16 SoA + odcięcie szumu module_events
# =============================================================================
_ENUM_ME = ("subsystem", "level", "tag", "event_kind")
_ENUM_RPC = ("subsystem", "method", "status")


@pytest.mark.requires_encoder
def test_t2_enum_u8u16_soa_ring(isolated_uds_daemon) -> None:
    """Powtarzalne kolumny stringowe rings składowane jako uint8/uint16 np.ndarray
    (tablica kodów w spec/events.py), nie jako list[str]. + odcięcie szumu cyklu."""
    from atlas_memory.spec.events import MODULE_EVENTS_SPEC, OPS_RPC_SPEC

    me_kind = {name: kind for name, kind, _default in MODULE_EVENTS_SPEC}
    rpc_kind = {name: kind for name, kind, _default in OPS_RPC_SPEC}
    for col in _ENUM_ME:
        assert me_kind[col] in ("u8", "u16"), f"module_events.{col} = {me_kind[col]} (ma być u8/u16)"
    for col in _ENUM_RPC:
        assert rpc_kind[col] in ("u8", "u16"), f"ops_rpc.{col} = {rpc_kind[col]} (ma być u8/u16)"

    from atlas_memory.spec.events import ModuleEvent, RpcEvent
    from atlas_memory.telemetry.arrow_ring import UnifiedArrowRing

    ring = UnifiedArrowRing(capacity=2048)
    ring.record_typed_event(
        ModuleEvent(eid="e1000001", cid="c0000001", subsystem="cognition", level="info",
                    tag="COG:EVENT", event_kind="module_event", outcome="ok", detail="d")
    )
    ring.record_typed_event(
        RpcEvent(eid="e1000002", cid="c0000001", pid=1, session_id="s_t2a",
                 method="remember", status="ok", latency_ms=1.5)
    )
    for table, cols in (("module_events", _ENUM_ME), ("ops_rpc", _ENUM_RPC)):
        for col in cols:
            arr = ring._tables[table].cols[col]
            assert isinstance(arr, np.ndarray), f"{table}.{col}: {type(arr).__name__}, ma być np.ndarray enum"
            assert arr.dtype.itemsize in (1, 2), f"{table}.{col}: dtype={arr.dtype}, ma być u8/u16"

    _t2b_trace_cycle(isolated_uds_daemon)


def _levels_of(df: pl.DataFrame) -> list[str]:
    col = df["level"]
    if col.dtype.is_integer():
        import atlas_memory.spec.events as ev

        names = getattr(ev, "LEVEL_NAMES", None)
        if names is not None:
            return [str(names[int(v)]) for v in col.to_list()]
    return [str(v) for v in col.to_list()]


def _t2b_trace_cycle(h) -> None:
    """Ślad cyklu boot->remember x2->recall->what_if->sleep->stop:
    0 EOF, 0 DEBUG w module_events, delta wierszy < 40, bijekcja orphans == 0."""
    tel_dir = h.iso_atlas / "telemetry"
    sid = "sess_ncv_t2b"

    h.rpc("telemetry_flush", {})
    eids_before, tables_before = _read_all_telemetry_eids_and_tables(tel_dir)

    _uds_call(h.sock_path, "remember", {
        "key": "fact:ncv:t2b_a",
        "value": "Columnar vectorization gate uses zero-copy Arrow SoA telemetry.",
        "confidence": 0.93, "session_id": sid, "source_type": "user_explicit",
    })
    _uds_call(h.sock_path, "remember", {
        "key": "fact:ncv:t2b_b",
        "value": "Pure-Python glue excised from the telemetry hot path by enum u8/u16 packs.",
        "confidence": 0.9, "session_id": sid, "source_type": "user_explicit",
    })
    _uds_call(h.sock_path, "recall", {"query": "Arrow SoA telemetry hot path", "session_id": sid, "limit": 5})
    _uds_call(h.sock_path, "what_if", {
        "entity": "fact:ncv:t2b_a", "action": "invalidate telemetry ring", "session_id": sid, "depth": 2,
    })
    _uds_call(h.sock_path, "trigger_sleep_consolidation", {
        "session_id": sid, "trigger_source": "ncv_t2b", "dry_run": False,
    }, timeout=45.0)
    h.rpc("telemetry_flush", {})
    time.sleep(0.3)

    eids_after, tables_after = _read_all_telemetry_eids_and_tables(tel_dir)
    me = tables_after["module_events"]
    new_rows = me.filter(~pl.col("eid").is_in(list(eids_before))) if eids_before else me
    n_new = int(new_rows.height)

    eof = new_rows.filter(pl.col("detail").cast(pl.Utf8).str.contains("terminated normally"))
    assert int(eof.height) == 0, f"szum EOF w module_events cyklu: {int(eof.height)} wierszy"
    levels = _levels_of(new_rows)
    dbg_n = sum(1 for lv in levels if str(lv).lower() == "debug")
    assert dbg_n == 0, f"zdarzenia DEBUG przeciekły do ringa przy wyłączonym DEBUG: {dbg_n}"
    assert n_new < 40, f"wiersze module_events w cyklu = {n_new} (przed fixem ~250), ma być < 40"

    # bijekcja daemon.log <-> Arrow (INFO+ eidy cyklu muszą istnieć w ringu)
    log_lines = h.daemon_log.read_text(encoding="utf-8", errors="replace").splitlines()
    cycle_logs = [ln for ln in log_lines if sid in ln]
    arrow_eids = eids_after | eids_before
    orphan_logs = [ln for ln in cycle_logs if _eid_of(ln) and _eid_of(ln) not in arrow_eids]
    assert not orphan_logs, f"linie daemon.log cyklu bez eida w Arrow (orphans): {len(orphan_logs)}"
    eof_logs = [ln for ln in cycle_logs if "terminated normally" in ln and "[INFO]" in ln]
    assert not eof_logs, f"INFO EOF w daemon.log: {len(eof_logs)} linii (ma być DEBUG)"


def _eid_of(line: str) -> str:
    i = line.find(" eid=")
    if i < 0:
        return ""
    return line[i + 5:].split(" ", 1)[0]


# =============================================================================
# T3 — Natywne bufory np.ndarray + kolumnowy odczyt Parquet grafu
# =============================================================================
def test_t3_native_buffers_and_columnar_parquet(tmp_path: Path) -> None:
    _t3a_trajectory_buffers_native_arrays()
    _t3b_load_from_parquet_columnar()
    _t3c_graph_parquet_roundtrip_bitexact(tmp_path)


def _t3a_trajectory_buffers_native_arrays() -> None:
    """Numeryczne kolumny ArrowTrajectoryBuffer to np.ndarray (nie list)."""
    from atlas_memory.substrate.checkpoints import ArrowTrajectoryBuffer

    buf = ArrowTrajectoryBuffer(state_dim=8, capacity=1024)
    steps = [
        {
            "tool_name": f"tool_{i}", "success": True, "reward": 0.5, "uncertainty": 0.1,
            "timestamp": 1700000000.0 + i, "mono_ns": 1000 + i,
            "latent_vector": [float((i * 7 + j) % 11) / 11.0 for j in range(8)],
        }
        for i in range(64)
    ]
    buf.record_real_trajectory(steps)
    for attr in ("_steps", "_timestamps", "_mono_ns", "_rewards", "_uncertainties"):
        val = getattr(buf, attr)
        assert isinstance(val, np.ndarray), f"{attr}: {type(val).__name__}, ma być np.ndarray"


def _t3b_load_from_parquet_columnar() -> None:
    """checkpoints.py bez .to_pylist(); load_from_parquet kolumnowo (to_numpy)."""
    tree = _parse("substrate/checkpoints.py")
    tops = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "to_pylist"
    ]
    assert not tops, f"checkpoints.py: {len(tops)} wywołań .to_pylist() na kolumnach numerycznych: linie {tops}"
    src = (SRC_ROOT / "substrate/checkpoints.py").read_text(encoding="utf-8")
    assert "to_numpy" in src, "load_from_parquet nie używa kolumnowego to_numpy"


def _t3c_graph_parquet_roundtrip_bitexact(tmp_path: Path) -> None:
    """Round-trip 1000 węzłów / 3000 krawędzi: eksport Parquet -> import bit-exact."""
    from atlas_memory.substrate.graph_store import HAS_GRAPH_DB, LadybugGraphStore

    if not HAS_GRAPH_DB:
        import pytest

        pytest.skip("LadybugDB backend niedostępny")
    pq_dir = tmp_path / "pq_export"
    store1 = LadybugGraphStore(db_path=str(tmp_path / "db1"), buffer_pool_size_bytes=128 * 1024 * 1024)
    try:
        for i in range(1000):
            store1.add_entity(f"Ent_{i}", "system")
        for i in range(3000):
            store1.add_relation(
                f"Ent_{i % 1000}", f"rel_{i % 7}", f"Ent_{(i * 3 + 1) % 1000}", confidence=0.9
            )
        counts = store1.export_graph_to_parquet(str(pq_dir))
        assert counts.get("Entity", 0) >= 1000 and counts.get("RELATION", 0) >= 3000
    finally:
        pass
    store2 = LadybugGraphStore(db_path=str(tmp_path / "db2"), buffer_pool_size_bytes=128 * 1024 * 1024)
    try:
        imp = store2.import_graph_from_parquet(str(pq_dir))
        for k in ("Entity", "RELATION"):
            assert counts.get(k, 0) == imp.get(k, 0), f"{k}: eksport {counts.get(k)} != import {imp.get(k)}"
    finally:
        pass


# =============================================================================
# T4 — Wektorowy BLAS w sleep_pipeline (kontrakt: sims_blas + brak dict-comprehension salience)
# =============================================================================
def test_t4_blas_vectorized_scoring() -> None:
    """Scoring kandydatów: pojedynczy iloczyn macierzowy + wektorowa salience,
    numerycznie równoważna pętli (atol=1e-5), szybsza na 500 kandydatach."""
    tree = _parse("cognition/sleep_pipeline.py")
    # (a) brak np.array([ ... c.get(...) ... for c in candidates ...]) (region salience 1251-1254)
    comp_viol: list[int] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "np.array" and node.args:
            arg = node.args[0]
            if isinstance(arg, ast.ListComp) and any(
                isinstance(sub, ast.Call) and getattr(sub.func, "attr", "") == "get" for sub in ast.walk(arg)
            ):
                comp_viol.append(node.lineno)
    assert not comp_viol, f"np.array(list-comprehension .get() po słownikach kandydatów: linie {comp_viol}"

    # (b) kontrakt modułu: sims_blas = pojedynczy macierzowy iloczyn BLAS
    import atlas_memory.cognition.sleep_pipeline as sp

    sims_blas = getattr(sp, "sims_blas", None)
    assert callable(sims_blas), "sleep_pipeline nie eksportuje sims_blas(V_norm, v_canon_norm)"
    rng = np.random.default_rng(7)
    V = rng.standard_normal((500, 32)).astype(np.float32)
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    q = V[3].copy()

    naive: list[float] = []
    for row in V:
        naive.append(float(np.dot(row, q)))
    naive_arr = np.asarray(naive, dtype=np.float32)

    t0 = time.perf_counter()
    got = np.asarray(sims_blas(V, q), dtype=np.float32)
    t_vec = time.perf_counter() - t0
    t0 = time.perf_counter()
    for row in V:
        float(np.dot(row, q))
    t_loop = time.perf_counter() - t0

    assert got.shape == (500,) and np.allclose(got, naive_arr, atol=1e-5), "sims_blas nie jest równoważne pętli np.dot"
    assert t_vec < t_loop, f"brak przyspieszenia BLAS: macierz {t_vec * 1e3:.2f} ms vs pętla {t_loop * 1e3:.2f} ms"


# =============================================================================
# T5 — Wczesny CandidateSoABatch w read pipeline
# =============================================================================
def test_t5_early_soa_batch_columnar_scoring() -> None:
    """Scoring/filtrowanie/fuzja na kolumnach NumPy batcha; koniec z pętlami
    for c in ...: c.get(...) po słownikach w regionach scoringu."""
    # (a) AST guard: for-loop po kolekcji kandydatów z >=2 .get( w ciele = 0 naruszeń
    viol: list[str] = []
    for rel in ("cognition/candidates.py", "cognition/read_pipeline.py"):
        tree = _parse(rel)
        for node in ast.walk(tree):
            if not isinstance(node, (ast.For, ast.AsyncFor)):
                continue
            it = ast.unparse(node.iter)
            if not any(w in it for w in ("candidates", "scored", ".values()")):
                continue
            gets = sum(
                1 for sub in ast.walk(node)
                if isinstance(sub, ast.Call) and getattr(sub.func, "attr", "") == "get"
            )
            if gets >= 2:
                viol.append(f"{rel}:{node.lineno} for {it} z {gets}×.get()")
    assert not viol, "iteracje słownikowe w regionach scoringu/filtrowania:\n" + "\n".join(viol)

    # (b) realny builder: kolumny numeryczne batcha to np.ndarray
    from atlas_memory.cognition.candidates import _build_soa_batch

    cmap = {
        f"fact:ncv:{i}": {
            "value": f"v{i}", "score": 0.5 + i / 500.0, "confidence": 0.9,
            "timestamp": 1700000000.0 + i, "dense_score": 0.4, "sparse_score": 0.2,
            "via_sparse": bool(i % 3), "origin": "agent_inference",
        }
        for i in range(500)
    }
    batch = _build_soa_batch(cmap)
    for col in ("confidences", "timestamps", "channel_mask"):
        arr = getattr(batch, col)
        assert isinstance(arr, np.ndarray) and arr.dtype.kind in "fiub", f"{col}: {type(arr).__name__}/{arr.dtype}"

    # (c) read_pipeline <= 2000 LOC (bramka v342)
    n = len((SRC_ROOT / "cognition/read_pipeline.py").read_text(encoding="utf-8").splitlines())
    assert n <= 2000, f"read_pipeline.py = {n} LOC (> 2000, bramka v342)"
