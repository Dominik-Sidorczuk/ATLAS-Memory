"""SOTA 2028 Wave-4 gate: `isinstance(x, dict)` shotgun parsing at a declared-boundary ratchet.

Contract (Fala 4):
* W4-T1 — analyzer rule ``dict_shotgun_parse`` exists, rejects internal dict tests and
  accepts the three legal boundary forms (annotated dict parameter, decoder result,
  ``# Boundary parse:`` marker).
* W4-T2 — the residual ledger is a real ratchet: a count above the committed per-file
  ceiling fails HARD, an unlisted file with any hit fails HARD, and a count below the
  ceiling is report-only. Verified on a synthetic mini-tree, not by editing src/.
* W4-T3 — hot files (>= 15 live hits at baseline 0e3d3a2) must strictly decrease and the
  repo-wide total must at least halve (516 -> <= 258).
* W4-T4 — columnar leftovers: ``.to_list()`` gone from substrate/lakehouse.py and
  ``materialize_dict`` collapsed to the single boundary helper.
* W4-T5 — the boundary marker stays a documented exception, not a general escape hatch:
  at most 20 occurrences under src/atlas_memory.
"""

from __future__ import annotations

import importlib.util
import pathlib
import typing

_REPO: pathlib.Path = pathlib.Path(__file__).resolve().parents[1]
_SRC: pathlib.Path = _REPO / "src" / "atlas_memory"
_SCRIPT: pathlib.Path = _REPO / "scripts" / "ast_purity.py"

_RULE = "dict_shotgun_parse"
_BASELINE_TOTAL = 495
_TARGET_TOTAL_MAX = 247
_HOT_BASELINE: dict[str, int] = {
    "cognition/candidates.py": 35,
    "cognition/ingest.py": 18,
    "cognition/render.py": 25,
    "cognition/sleep_pipeline.py": 16,
    "cognition/sop_baker.py": 20,
    "math/causal.py": 27,
    "runtime/hermes_plugin.py": 15,
    "runtime/hermes_tools.py": 21,
    "runtime/rpc.py": 43,
    "runtime/rpc_handlers.py": 21,
    "runtime/rpc_sleep.py": 18,
    "spec/models.py": 20,
    "substrate/write_tx.py": 24,
}


def _load() -> typing.Any:
    spec = importlib.util.spec_from_file_location("ast_purity_wave4", _SCRIPT)
    assert spec is not None and spec.loader is not None, "scripts/ast_purity.py missing"
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _live_counts(module: typing.Any) -> dict[str, int]:
    report = module.collect_sota2028_report(_SRC)
    return dict((report.get("ledger_counts") or {}).get(_RULE, {}))


def _hits(module: typing.Any, source: str, rel: str) -> list[dict[str, typing.Any]]:
    return [h for h in module.analyze_sota2028_source(source, rel) if h["rule"] == _RULE]


def test_w4_t1_rule_accepts_only_declared_boundaries() -> None:
    module = _load()
    assert not hasattr(module, "SOTA2028_RESIDUAL_LEDGER"), "residual ledger must be removed (ceiling == 0)"

    internal = (
        "def pack(res):\n"
        "    rows = []\n"
        "    if isinstance(res, dict):\n"
        "        rows.append(res.get('value'))\n"
        "    return rows\n"
    )
    assert len(_hits(module, internal, "runtime/probe.py")) == 1, "internal dict test must be flagged"

    annotated = (
        "def handle(params: dict[str, Any]) -> int:\n"
        "    return 1 if isinstance(params, dict) else 0\n"
    )
    assert len(_hits(module, annotated, "runtime/probe.py")) == 1, "bare dict parameter annotation no longer exempt"

    decoded = "import json\ndef parse(raw: bytes):\n    v = json.loads(raw)\n    return isinstance(v, dict)\n"
    assert not _hits(module, decoded, "runtime/probe.py"), "decoder result is a boundary"

    marked = (
        "def parse_legacy(payload):\n"
        "    # Boundary parse: SQLite WAL row handed over as a mapping by the C shim.\n"
        "    return isinstance(payload, dict)\n"
    )
    assert not _hits(module, marked, "substrate/probe.py"), "# Boundary parse marker is allowed"


def test_w4_t2_ledger_is_a_hard_ratchet(tmp_path: pathlib.Path) -> None:
    module = _load()
    assert not hasattr(module, "SOTA2028_RESIDUAL_LEDGER"), "residual ledger must stay deleted"
    tree = tmp_path / "atlas_memory"
    (tree / "runtime").mkdir(parents=True)
    body = "def f(res):\n    return isinstance(res, dict)\n"
    (tree / "runtime" / "rpc.py").write_text(body, encoding="utf-8")
    report = module.collect_sota2028_report(tree)
    assert len(report["hard"]) == 1, f"unmarked dict test must be hard (ceiling 0): {report['hard']}"


def test_w4_t3_hot_files_strictly_decrease_and_total_halves() -> None:
    module = _load()
    assert not hasattr(module, "SOTA2028_RESIDUAL_LEDGER"), "residual ledger must stay deleted"
    report = module.collect_sota2028_report(_SRC)
    assert not report["hard"], f"no hard hits allowed (ceiling 0): {report['hard'][:10]}"
    assert not report["residual"], f"no residual hits allowed: {report['residual']}"


def test_w4_t4_columnar_leftovers_closed() -> None:
    lakehouse = (_SRC / "substrate" / "lakehouse.py").read_text(encoding="utf-8")
    assert ".to_list()" not in lakehouse, "lakehouse.py must use to_numpy/to_pylist-free columnar reads"

    cognition_materialize = sum(
        1
        for path in (_SRC / "cognition").rglob("*.py")
        for line in path.read_text(encoding="utf-8").splitlines()
        if "materialize_dict(" in line and not line.lstrip().startswith(("#", '"', "'"))
    )
    assert cognition_materialize <= 1, f"materialize_dict must stay at the single boundary helper, found {cognition_materialize}"


def test_w4_t5_boundary_marker_budget() -> None:
    markers = sum(
        path.read_text(encoding="utf-8").count("# Boundary parse:")
        for path in _SRC.rglob("*.py")
    )
    assert markers <= 20, f"boundary markers used {markers} times (budget 20) - markers are exceptions, not the fix"
