"""SOTA consolidation & zero-legacy verification gates for `scripts/` and `scripts/atlas_ds/`."""

from __future__ import annotations

import ast
import contextlib
import importlib
import os
import sqlite3
import sys
from pathlib import Path

from tests.conftest import write_arrow_telemetry_fixture

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def test_zero_pandas_imports_in_scripts() -> None:
    """Every Python file in `scripts/` must be 100% free of legacy `pandas` imports."""
    offenders: list[str] = []
    for py_file in sorted(SCRIPTS_DIR.rglob("*.py")):
        if "__pycache__" in py_file.parts:
            continue
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import) and any(alias.name == "pandas" or alias.name.startswith("pandas.") for alias in node.names):
                offenders.append(str(py_file.relative_to(REPO_ROOT)))
            elif isinstance(node, ast.ImportFrom) and node.module and (node.module == "pandas" or node.module.startswith("pandas.")):
                offenders.append(str(py_file.relative_to(REPO_ROOT)))
    assert offenders == [], f"Legacy pandas imports found in scripts/: {offenders}"


def test_retired_legacy_scripts_removed_and_atlas_ds_unified() -> None:
    """All retired legacy/duplicate scripts are removed and consolidated inside `scripts/atlas_ds/`."""
    retired = (
        SCRIPTS_DIR / "atlas_eda",
        SCRIPTS_DIR / "atlas_ingest.py",
        SCRIPTS_DIR / "atlas_memory_map_v3.py",
        SCRIPTS_DIR / "generate_architecture_map.py",
        SCRIPTS_DIR / "ds_cross_telemetry.py",
        SCRIPTS_DIR / "ds_eda_plots.py",
    )
    existing = [str(p.relative_to(REPO_ROOT)) for p in retired if p.exists()]
    assert existing == [], f"Retired scripts still present: {existing}"

    mod_ct = importlib.import_module("atlas_ds.cross_telemetry")
    mod_ep = importlib.import_module("atlas_ds.eda_plots")
    mod_ld = importlib.import_module("atlas_ds.loader")
    assert callable(getattr(mod_ct, "build_cross_telemetry_report", None))
    assert callable(getattr(mod_ep, "render_eda_plots", None))
    assert callable(getattr(mod_ld, "load_joined_telemetry_dicts", None))


def test_atlas_ds_loader_joined_dicts_parity_and_7_tables(tmp_path: Path) -> None:
    """`load_joined_telemetry_dicts` works cleanly in pure Polars with full 7-table schema counts."""
    from atlas_ds.loader import TELEMETRY_TABLES, load_joined_telemetry_dicts, load_telemetry_bundle

    rows = [
        {
            "pid": 777,
            "seq_id": 1,
            "event": "recall",
            "outcome": "admitted",
            "state": {"free_energy_F": 0.41, "jepa_divergence": 0.22},
            "spans_ms": {"onnx_q": 0.8, "gather_candidates": 2.4},
            "fields": {"ch_kv": 3, "ch_vec": 4, "ch_graph": 2, "ch_hot": 1},
        }
    ]
    tel_dir = write_arrow_telemetry_fixture(tmp_path / "telemetry", rows)
    bundle = load_telemetry_bundle(tel_dir, qualifying_min_events=1)
    assert len(TELEMETRY_TABLES) == 7
    assert set(bundle.table_counts.keys()) == set(TELEMETRY_TABLES)

    joined = load_joined_telemetry_dicts(tel_dir)
    assert len(joined) == 1
    assert joined[0]["event"] == "recall"
    assert joined[0]["outcome"] == "admitted"
    assert joined[0]["spans_ms"]["gather_candidates"] > 0.0


def test_atlas_backup_audit_strict_ro_on_chmod_0444(tmp_path: Path) -> None:
    """`atlas_backup_audit` backs up a `chmod 0444` DB inside a `chmod 0555` directory with 0 writes."""
    import atlas_backup_audit

    src_dir = tmp_path / "ro_audit_dir"
    src_dir.mkdir(parents=True)
    src_db = src_dir / "atlas_audit.db"
    dst_db = tmp_path / "backup_out.db"

    with contextlib.closing(sqlite3.connect(src_db)) as con:
        con.execute("CREATE TABLE state_audit_log (id INTEGER PRIMARY KEY, key TEXT, val TEXT)")
        con.execute("INSERT INTO state_audit_log VALUES (1, 'fact:a', 'v1')")
        con.commit()

    os.chmod(src_db, 0o444)
    os.chmod(src_dir, 0o555)
    try:
        dest, count, size, wal_sz = atlas_backup_audit.backup_audit_database(src_db, dst_db, checkpoint=True)
        assert dest == dst_db.resolve()
        assert count == 1
        assert size > 0
        assert wal_sz == 0
        assert not (src_dir / "atlas_audit.db-wal").exists()
        assert not (src_dir / "atlas_audit.db-shm").exists()
    finally:
        os.chmod(src_dir, 0o755)
        os.chmod(src_db, 0o644)
