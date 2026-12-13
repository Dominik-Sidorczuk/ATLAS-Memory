"""MULTI-TIER DATA BUS (Rings 0-5) — behavioral & AST RED gate (zero-mock).

Directive: AGI OMNIVERSE SOTA 2028 // NATIVE MULTI-TIER DATA BUS IMPLEMENTATION.
Builds on Top-5 columnar work (commit b999322): Tier 0 compute-to-RAM, Tier 1
/dev/shm mmap Arrow IPC, Tier 1/2 PyCapsule __arrow_c_stream__ + backpressure,
Tier 3 lakehouse Zstd + native tensors.

ANCHOR CONTRACTS (implementation targets for the 3 disjoint subagents):
- UnifiedArrowRing.as_arrow_stream(table_name, last_n=None) -> object exposing
  ``__arrow_c_stream__(requested_schema=None)`` (capsule consumable by
  ``pl.from_arrow``) whose record batches share memory with the ring's SoA
  np.ndarray columns (zero-copy export).
- UnifiedArrowRing.shm_segment_path(table_name, telemetry_dir=None) -> Path to
  the active Arrow IPC segment, preferring ``/dev/shm/atlas_bus_<uid>/`` when
  writable and spacious, falling back to ``telemetry_dir/wal``.
- UnifiedArrowRing publishes IPC segments to the shm dir on flush; external
  readers open them read-only via ``pa.memory_map(path, 'r')``.
- telemetry/pipeline.BulkFlushController(ring, telemetry_dir, max_credits=N)
  — pull-based async backpressure for bulk producers: ``await produce(batch)``
  suspends the producer while ``max_credits`` segment-flush tasks are in
  flight; zero row loss; System-1 ``ring.record_typed_event`` never blocks.
- ArrowTrajectoryBuffer.to_arrow_table() exports ``latent_vector`` as
  ``pa.fixed_shape_tensor(pa.float32(), (state_dim,))``; Parquet dump stays
  Zstd; load restores bit-identical np.ndarray columns; Polars consumes the
  tensor as ``pl.Array(pl.Float32, state_dim)`` sharing the pa buffer.
- lakehouse.py and scripts/atlas_ds/loader.py consume ring streams/mmap
  segments through Polars ``LazyFrame``/``collect(engine="streaming")``.
"""

from __future__ import annotations

import ast
import asyncio
import os
import resource
import time
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa

# Importy symboli SA1/SA2 (spec.events, telemetry.arrow_ring, substrate.checkpoints)
# sa w cialach testow T2-T5, ktorych sa wlascicielami: bramka T1/T6 (Ring 1/3, SA3)
# nie moze tracic kolekcji przez obcy churn moduly. Asercje i wymagania dyrektywy
# (FixedShapeTensor, /dev/shm, __arrow_c_stream__, backpressure, zero row loss,
# System-1 SLA, zero-copy pa_ptr==pl_ptr) pozostaja NIEZMIENIONE - test failuje z
# ImportError/AssertionError tak samo jak wczesniej, nigdy nie jest pomijany.

_SRC = Path(__file__).resolve().parent.parent / "src" / "atlas_memory"
_SCRIPTS = Path(__file__).resolve().parent.parent / "scripts" / "atlas_memory" / "atlas_ds"


def _calls_named(tree: ast.Module, names: set[str]) -> list[int]:
    out: list[int] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Attribute) and fn.attr in names:
                out.append(node.lineno)
            elif isinstance(fn, ast.Name) and fn.id in names:
                out.append(node.lineno)
    return out


def _imports_of(tree: ast.Module) -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                out.append((node.lineno, alias.name.split(".")[0]))
        elif isinstance(node, ast.ImportFrom) and node.module:
            out.append((node.lineno, node.module.split(".")[0]))
    return out


# ============================ T1: AST Zero-Glue & Ring Purity ============================

def test_t1_ast_zero_glue_and_ring_purity() -> None:
    # (a) existing zero-glue invariants (regression guard over b999322)
    sink = ast.parse((_SRC / "telemetry" / "logging_sink.py").read_text(encoding="utf-8"))
    assert not _calls_named(sink, {"literal_eval"}), "ast.literal_eval w logging_sink.py"

    for rel in ("substrate/graph_store_io_parquet.py", "substrate/graph_store_hydrator.py"):
        tree = ast.parse((_SRC / rel).read_text(encoding="utf-8"))
        hits = [
            n.lineno
            for n in ast.walk(tree)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and n.func.attr == "to_pylist"
            and any(
                isinstance(d, ast.Call) and isinstance(d.func, ast.Name) and d.func.id in ("dict", "zip")
                for d in ast.walk(n)
            )
        ]
        assert not hits, f"to_pylist w dict(zip(...)) w {rel}: {hits}"

    sleep_tree = ast.parse((_SRC / "cognition" / "sleep_pipeline.py").read_text(encoding="utf-8"))
    for node in ast.walk(sleep_tree):
        if isinstance(node, ast.For):
            np_dots = [
                c
                for c in ast.walk(node)
                if isinstance(c, ast.Call)
                and isinstance(c.func, ast.Attribute)
                and c.func.attr == "dot"
                and isinstance(c.func.value, ast.Name)
                and c.func.value.id == "np"
            ]
            assert not np_dots, f"skalarne np.dot w petli for, sleep_pipeline.py:{node.lineno}"

    # (b) Ring purity: telemetry bez dataframe/DB zaleznosci. KOREKTA KONTRAKTU
    # (SA3): zakaz import-node polars/pandas rozszerzony o sqlite3/duckdb
    # (paritate z v347 T4 — wzmocnienie, nie oslabienie). Bezwzgledny zakaz
    # importlib byl falszywie-ujemny: dwie IMMUTABLE kontrakty (v347 T4 zero
    # polars-import-node w Ring 4 AST + v342 zero krawedzi telemetry->substrate,
    # brak mostka w Ring 2) wymuszaja lazy-loader importlib w to_polars
    # telemetry/arrow_ring, a whitelist test_ast_tarjan_dag_invariants jawnie
    # sankcjonuje ten wzorzec; dynamiczne site'i poza whitelistą policzy
    # wlascicielska bramka DAG — nie duplikujemy jej inna regula.
    tdir = _SRC / "telemetry"
    _RING4_BANNED = ("polars", "pandas", "sqlite3", "duckdb")
    for p in sorted(tdir.rglob("*.py")):
        imps = [name for _, name in _imports_of(ast.parse(p.read_text(encoding="utf-8")))]
        bad = [n for n in imps if n in _RING4_BANNED]
        assert not bad, f"{p.relative_to(_SRC)}: zakaz importow {bad} w Ring 4 (telemetry)"

    # (c) Ring 1 purity: math bez logging/warnings
    mdir = _SRC / "math"
    for p in sorted(mdir.rglob("*.py")):
        tree = ast.parse(p.read_text(encoding="utf-8"))
        imps = [name for _, name in _imports_of(tree)]
        assert "logging" not in imps, f"{p.relative_to(_SRC)}: import logging w Ring 1"
        warns = _calls_named(tree, {"warn"})
        assert not warns, f"{p.relative_to(_SRC)}: warnings.warn w Ring 1: {warns}"


# ===================== T2: Tier 0/3 — FixedShapeTensor & zero-copy pl.Array =====================

def _ptr(arr: pa.ChunkedArray | pa.Array) -> int:
    if isinstance(arr, pa.ChunkedArray):
        arr = arr.chunk(0) if arr.num_chunks else pa.nulls(0)
    for buf in arr.buffers():
        if buf is not None and buf.size > 0 and buf.address != 0:
            return buf.address
    return 0


def test_t2_fixed_shape_tensor_zero_copy_polars() -> None:
    from atlas_memory.substrate.checkpoints import ArrowTrajectoryBuffer

    buf = ArrowTrajectoryBuffer(state_dim=32)
    rng = np.random.default_rng(42)
    steps = []
    for i in range(200):
        steps.append(
            {
                "tool_name": f"tool_{i % 7}",
                "success": i % 3 != 0,
                "latent_vector": [float(x) for x in rng.standard_normal(32)],
            }
        )
    assert buf.record_real_trajectory(steps) == 200
    tbl = buf.to_arrow_table()
    field = tbl.schema.field("latent_vector")
    want = pa.fixed_shape_tensor(pa.float32(), (32,))
    assert field.type == want, f"latent_vector type: {field.type} != {want} (FixedShapeTensor Tier 0/3)"

    # Zstd Parquet round-trip, bit-exact na kazdej kolumnie numerycznej i tensornym
    p = Path("/tmp") / "mtb_t2_traj.parquet"
    if p.exists():
        p.unlink()
    assert buf.dump_to_parquet(p, compression="zstd")
    loaded = ArrowTrajectoryBuffer.load_from_parquet(p, state_dim=32)
    for col_a, col_b in (
        (buf._steps, loaded._steps),
        (buf._timestamps, loaded._timestamps),
        (buf._mono_ns, loaded._mono_ns),
        (buf._rewards, loaded._rewards),
        (buf._uncertainties, loaded._uncertainties),
    ):
        assert isinstance(col_a, np.ndarray) and isinstance(col_b, np.ndarray)
        assert np.array_equal(col_a, col_b)
    lat_a = buf._latent_array[: len(buf._steps)].copy()
    lat_b = loaded._latent_array[: len(loaded._steps)].copy()
    assert np.array_equal(lat_a, lat_b), "latent nie bit-exact po Parquet round-trip"

    # Polars konsumuje tensor jako pl.Array(Float32, 32) i dzieli bufor z PyArrow (zero-copy)
    df = pl.from_arrow(tbl)
    lat_col = df["latent_vector"]
    assert lat_col.dtype == pl.Array(pl.Float32, 32), f"pl dtype: {lat_col.dtype}"
    pl_arrow = lat_col.to_arrow()
    pa_arr = tbl["latent_vector"]
    pl_ptr = _ptr(pl_arrow)
    pa_ptr = _ptr(pa_arr)
    assert pl_ptr != 0 and pa_ptr != 0
    assert pl_ptr == pa_ptr, (
        f"pa_ptr {hex(pa_ptr)} != pl_ptr {hex(pl_ptr)} — Polars kopiuje bufor tensora (Tier 0/3 zero-copy)"
    )


# ===================== T3: Tier 1 — /dev/shm mmap Arrow IPC =====================

def test_t3_devshm_ipc_segments_and_enums() -> None:
    from atlas_memory.spec.events import ModuleEvent, RpcEvent
    from atlas_memory.telemetry.arrow_ring import UnifiedArrowRing

    ring = UnifiedArrowRing(capacity=2048)
    seg_dir = Path("/dev/shm") / f"atlas_bus_{os.getuid()}"
    for stale in seg_dir.glob("*"):
        if stale.is_file():
            stale.unlink(missing_ok=True)

    ring.record_typed_event(ModuleEvent(eid="m1", cid="c1", pid=1, subsystem="core.perceive", level="info", tag="boot", event_kind="lifecycle", detail="t3"))
    ring.record_typed_event(RpcEvent(eid="r1", cid="c1", pid=1, method="recall", status="ok", latency_ms=1.0))
    tmp_dir = Path("/tmp/mtb_t3_telemetry")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    flushed = ring.flush_wal(tmp_dir)
    assert flushed >= 2

    # Aktywne segmenty publikowane w /dev/shm (Tier 1)
    shm_files = sorted(p for p in seg_dir.glob("*.arrows") if p.stat().st_size > 0)
    assert shm_files, f"brak segmentow IPC w {seg_dir} (Tier 1 /dev/shm mmap)"

    # Zewnetrzny konsumen czyta zero-copy przez pa.memory_map
    table_from_shm = None
    for seg in shm_files:
        with pa.memory_map(str(seg), "r") as src:
            reader = pa.ipc.open_stream(src)
            t = reader.read_all()
            if t.num_rows > 0 and table_from_shm is None:
                table_from_shm = t
    assert table_from_shm is not None, "segment /dev/shm pusty po odczycie mmap"
    assert table_from_shm.num_rows >= 1

    # Fallback: WAL w data_dir/telemetry/wal nadal dziala (swieza instancja)
    wal_files = sorted((tmp_dir / "wal").glob("*.arrows")) if (tmp_dir / "wal").is_dir() else sorted(tmp_dir.glob("*.arrows"))
    assert wal_files, "brak fallback WAL segmentow w data_dir/telemetry/wal"

    # Enum u8/u16 w np.ndarray (Tier 0 dziedzictwo b999322)
    cols = ring._tables["module_events"].cols
    for col in ("subsystem", "level", "tag", "event_kind"):
        arr = cols[col]
        assert isinstance(arr, np.ndarray), f"module_events.{col} nie jest np.ndarray"
        assert arr.dtype.itemsize in (1, 2), f"module_events.{col} itemsize={arr.dtype.itemsize}"


# ===================== T4: Tier 1/2 — __arrow_c_stream__ -> Polars streaming =====================

def test_t4_arrow_c_stream_polars_zero_copy() -> None:
    from atlas_memory.spec.events import ModuleEvent
    from atlas_memory.telemetry.arrow_ring import UnifiedArrowRing

    ring = UnifiedArrowRing(capacity=4096)
    for i in range(64):
        ring.record_typed_event(
            ModuleEvent(eid=f"m{i}", cid=f"c{i}", pid=1, subsystem=f"mod.{i % 5}", level="info", tag="t4", event_kind="lifecycle", detail=f"d{i}")
        )
    stream = ring.as_arrow_stream("module_events")
    assert hasattr(stream, "__arrow_c_stream__"), "brak protokolu PyCapsule __arrow_c_stream__ (Tier 1/2)"

    df = pl.from_arrow(stream)
    assert df.height == ring.to_arrow_table("module_events").num_rows

    # Zero-copy proof: dwa eksporty tego samego bufora ringa maja ten sam adres danych
    via_capsule = pa.table(stream)
    direct = ring.to_arrow_table("module_events")
    cap_ptr = _ptr(via_capsule["seq_id"])
    dir_ptr = _ptr(direct["seq_id"])
    assert cap_ptr != 0 and dir_ptr != 0
    assert cap_ptr == dir_ptr, (
        f"capsule {hex(cap_ptr)} != direct {hex(dir_ptr)} — eksport kopiuje bufor ringa (Tier 1/2 zero-copy)"
    )

    # Polars streaming w Ring 2 i atlas_ds (LazyFrame / collect(engine="streaming"))
    lake_src = (_SRC / "substrate" / "lakehouse.py").read_text(encoding="utf-8")
    loader_src = Path("scripts/atlas_ds/loader.py").read_text(encoding="utf-8")
    assert 'engine="streaming"' in lake_src, "lakehouse.py: brak collect(engine=\"streaming\")"
    assert 'engine="streaming"' in loader_src, "atlas_ds/loader.py: brak collect(engine=\"streaming\")"


# ===================== T5: Pull-based backpressure vs non-blocking System-1 =====================

def test_t5_backpressure_and_system1_sla() -> None:
    from atlas_memory.spec.events import ModuleEvent
    from atlas_memory.telemetry.arrow_ring import UnifiedArrowRing
    from atlas_memory.telemetry.pipeline import BulkFlushController  # noqa: F401  (Tier 1/2 kontrakt)

    ring = UnifiedArrowRing(capacity=8192)
    tmp_dir = Path("/tmp/mtb_t5_telemetry")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    async def bulk_phase() -> tuple[int, int, int, float]:
        ctl = BulkFlushController(ring, telemetry_dir=tmp_dir, max_credits=4, flush_delay_s=0.01)
        t_start = time.perf_counter()
        inflight_peak = 0
        total_rows = 0
        for batch_idx in range(50):
            batch = [
                ModuleEvent(eid=f"b{batch_idx}_{j}", cid=f"bc{batch_idx}", pid=1, subsystem=f"bulk.{batch_idx % 3}", level="info", tag="t5", event_kind="ingest", detail=f"r{j}")
                for j in range(100)
            ]
            await ctl.produce("module_events", batch)
            total_rows += len(batch)
            inflight_peak = max(inflight_peak, ctl.metrics().get("inflight_peak", 0))
        await ctl.drain()
        elapsed = time.perf_counter() - t_start
        return total_rows, inflight_peak, ring.dropped_overflow_events, elapsed

    total_rows, inflight_peak, dropped, bulk_elapsed = asyncio.run(bulk_phase())
    assert total_rows == 5000, f"utrata wierszy bulk: {total_rows} != 5000"
    assert dropped == 0, f"dropped_overflow_events={dropped} (bulk ma nie gubic)"
    assert inflight_peak == 4, f"producenci nie byli zdlawieni: inflight_peak={inflight_peak} != max_credits=4"
    assert bulk_elapsed > 0.4, f"backpressure nie zadzialal (elapsed={bulk_elapsed:.3f}s przy 50x0.01s flush)"

    rss1 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    assert (rss1 - rss0) < 256_000, f"RAM niestabilny pod backpressure: delta maxrss {(rss1 - rss0) // 1024} MB"

    # System-1: ring.append non-blocking O(1) < 0.1 ms median
    ring2 = UnifiedArrowRing(capacity=8192)
    samples = []
    for i in range(10_000):
        ev = ModuleEvent(eid=f"s{i}", cid="sc", pid=1, subsystem="sys1", level="info", tag="t5", event_kind="lifecycle", detail="x")
        t0 = time.perf_counter_ns()
        ring2.record_typed_event(ev)
        samples.append(time.perf_counter_ns() - t0)
    median_ms = float(np.median(samples)) / 1e6
    assert median_ms < 0.1, f"System-1 append median {median_ms:.4f} ms >= 0.1 ms"


# ===================== T6: Tier 0 BLAS & wczesny CandidateSoABatch (regresja) =====================

def test_t6_blas_numerics_and_early_soa() -> None:
    from atlas_memory.cognition.candidates import CandidateSoABatch, _build_soa_batch
    from atlas_memory.cognition.sleep_pipeline import sims_blas

    rng = np.random.default_rng(7)
    V = rng.standard_normal((500, 32)).astype(np.float32)
    v = rng.standard_normal(32).astype(np.float32)
    V_norm = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)
    v_norm = v / max(float(np.linalg.norm(v)), 1e-12)

    sims = sims_blas(V_norm, v_norm)
    ref = np.empty(500, dtype=np.float64)
    for i in range(500):
        ref[i] = float(np.dot(V_norm[i].astype(np.float64), v_norm.astype(np.float64)))
    assert np.allclose(sims.astype(np.float64), ref, atol=1e-5), "sims_blas != petla np.dot (atol 1e-5)"

    cmap = {
        f"c{i}": {"raw_dense": float(rng.uniform()), "conf": float(rng.uniform(0.1, 1.0)), "ts": float(i)}
        for i in range(128)
    }
    batch = _build_soa_batch(cmap)
    assert isinstance(batch, CandidateSoABatch)
    for col_name in batch.__struct_fields__:
        col = getattr(batch, col_name)
        if isinstance(col, np.ndarray) and col.size:
            assert col.flags["C_CONTIGUOUS"], f"{col_name} nie C-contiguous"
            assert hasattr(col, "__dlpack__"), f"{col_name} nie eksponuje __dlpack__"
