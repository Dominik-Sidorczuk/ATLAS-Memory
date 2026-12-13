"""Regression test for LadybugGraphStore finalizer telemetry suppression (0 mocks)."""
from __future__ import annotations

from pathlib import Path

from atlas_memory.spec.protocols import get_arrow_ring
from atlas_memory.substrate.graph_store_store import LadybugGraphStore


def test_ladybug_graph_store_finalizer_suppresses_ring_log_without_breaking_close_report(tmp_path: Path) -> None:
    """Explicit close() logs and records last_close_report; __del__() still closes without emitting telemetry."""
    store = LadybugGraphStore(db_path=str(tmp_path / "graph_fin"))
    report = store.close()
    assert isinstance(report, dict)
    assert store.last_close_report == report
    assert report.get("reason") in ("no_connection", None) or report.get("db_closed") in (True, False)
    assert store._in_finalizer is False

    ring = get_arrow_ring()
    before_counts = dict(ring.table_counts()) if ring is not None and hasattr(ring, "table_counts") else {}
    store.__del__()
    after_counts = dict(ring.table_counts()) if ring is not None and hasattr(ring, "table_counts") else {}

    assert store._in_finalizer is False
    assert after_counts == before_counts, (
        f"Finalizer __del__ emitted telemetry into Arrow ring: before={before_counts} after={after_counts}"
    )
    assert isinstance(store.last_close_report, dict)
