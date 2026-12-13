"""SOTA 2028 Wave-3 gate: telemetry + runtime zero-glue and 100% src/ HARD FAIL.

Contract (directive Fala 3, scope src/atlas_memory/telemetry + src/atlas_memory/runtime + scripts/ast_purity.py):

* W3-T1 ``telemetry`` ring: analyzer finds zero glue hits across every telemetry module
  (baseline `ece3ab2` pinned 2 domain-getattr cascades in telemetry/verifier.py).
* W3-T2 ``runtime`` ring: analyzer finds zero glue hits across every runtime module
  (baseline `ece3ab2` pinned 13 hits: 6 nested cascades in boot.py, 4 in hermes_plugin.py,
  1 dict(getattr(...)) in rpc_handlers.py:1316, 2 in rpc_sleep.py).
* W3-T3 ``scripts/ast_purity.py`` promotes the remaining rings to HARD FAIL so that the
  whole src/atlas_memory tree (tests/ exempt) fails on any re-introduced glue; CLI exit 0
  with zero residual lines; negative control: synthetic glue snippets are rejected by the
  analyzer.
* W3-T4 structural purity: runtime/duck_attrs.py stays deleted, zero ``opt_attr(...)`` calls
  in src/, zero ``.to_pydict()``/``.to_pylist()`` outside the whitelisted
  substrate/graph_store_io_parquet.py, and no redundant ``RetrievalHit.model_validate`` ->
  ``model_dump`` round-trip in runtime/rpc.py.

Runs both on the live tree and inside a `git archive` pristine snapshot (repo-relative
resolution; analyzer imported from <repo>/scripts/ast_purity.py, CLI via sys.executable).
"""

from __future__ import annotations

import importlib.util
import pathlib
import subprocess
import sys
import typing

_REPO: pathlib.Path = pathlib.Path(__file__).resolve().parents[1]
_SRC: pathlib.Path = _REPO / "src" / "atlas_memory"
_W3_SCRIPT: pathlib.Path = _REPO / "scripts" / "ast_purity.py"

# Baseline hit counts pinned at ece3ab2 (pre-Wave-3); the == 0 assertions imply strict
# decrease, so any whitelist abuse that keeps hits must fail.
_BASELINE_RUNTIME_HITS: int = 13
_BASELINE_TELEMETRY_HITS: int = 2


def _load_analyzer() -> typing.Any:
    spec = importlib.util.spec_from_file_location("ast_purity_wave3", _W3_SCRIPT)
    assert spec is not None and spec.loader is not None, "ast_purity.py missing"
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _ring_hits(analyzer: typing.Any, ring: str) -> list[str]:
    assert not hasattr(analyzer, "SOTA2028_RESIDUAL_LEDGER"), "residual ledger must stay deleted"
    hits: list[str] = []
    for path in sorted((_SRC / ring).rglob("*.py")):
        rel = f"{ring}/{path.relative_to(_SRC / ring)}"
        for found in analyzer.analyze_sota2028_source(path.read_text(encoding="utf-8"), rel):
            hits.append(f"{rel}:{found['lineno']} {found['rule']}")
    return hits


def test_w3_t1_telemetry_ring_zero_glue() -> None:
    analyzer = _load_analyzer()
    hits = _ring_hits(analyzer, "telemetry")
    assert not hits, f"telemetry glue remains (baseline {_BASELINE_TELEMETRY_HITS}): {hits[:8]}"


def test_w3_t2_runtime_ring_zero_glue() -> None:
    analyzer = _load_analyzer()
    hits = _ring_hits(analyzer, "runtime")
    assert not hits, f"runtime glue remains (baseline {_BASELINE_RUNTIME_HITS}): {hits[:12]}"


def test_w3_t3_ast_purity_full_src_hard_fail() -> None:
    analyzer = _load_analyzer()
    enforcement: dict[str, bool] = dict(getattr(analyzer, "RING_ENFORCEMENT", {}))
    expected = ("spec", "substrate", "cognition", "math", "telemetry", "runtime")
    assert enforcement, "RING_ENFORCEMENT registry missing"
    for ring in expected:
        assert enforcement.get(ring) is True, f"ring {ring} must be HARD FAIL, got {enforcement.get(ring)!r}"
    assert set(enforcement) == set(expected), f"unexpected rings in registry: {sorted(enforcement)}"

    proc = subprocess.run(
        [sys.executable, str(_W3_SCRIPT)],
        cwd=str(_REPO),
        capture_output=True,
        text=True,
        timeout=300,
    )
    out = proc.stdout + proc.stderr
    assert proc.returncode == 0, f"ast_purity CLI failed on Wave-3 tree (rc={proc.returncode}):\n{out[-2000:]}"
    assert "[sota2028-residual]" not in out, f"residual counters must be zero, got:\n{out}"

    bad = (
        "def glue(h, tbl):\n"
        '    meta = dict(getattr(h, "metadata", getattr(h, "meta", {})) or {})\n'
        '    subj = getattr(h, "effective_subject", getattr(h, "subject", ""))\n'
        "    return meta, subj, tbl.to_pydict()\n"
    )
    rejected = analyzer.analyze_sota2028_source(bad, "runtime/negative_control.py")
    rules = {str(hit["rule"]) for hit in rejected}
    assert {"dict_getattr_glue", "domain_getattr_cascade", "row_materialization_export"} <= rules, (
        f"negative control must be rejected, got rules {rules}"
    )


def test_w3_t4_structural_purity_telemetry_runtime() -> None:
    assert not (_SRC / "runtime" / "duck_attrs.py").exists(), "runtime/duck_attrs.py must stay deleted"

    opt_attr_hits: list[str] = []
    pydict_hits: list[str] = []
    rpc_source = (_SRC / "runtime" / "rpc.py").read_text(encoding="utf-8")
    assert "model_dump(" not in rpc_source, "rpc.py must not round-trip RetrievalHit -> model_dump"
    assert "RetrievalHit.model_validate" not in rpc_source, "rpc.py must not re-validate typed RetrievalHit"

    for path in sorted(_SRC.rglob("*.py")):
        rel = str(path.relative_to(_SRC))
        source = path.read_text(encoding="utf-8")
        if "opt_attr(" in source:
            opt_attr_hits.append(rel)
        if ".to_pydict()" in source or ".to_pylist()" in source:
            if not rel.startswith("substrate/graph_store_io_parquet.py"):
                pydict_hits.append(rel)
    assert not opt_attr_hits, f"opt_attr calls remain in src/: {opt_attr_hits}"
    assert not pydict_hits, f"row materialization outside whitelist: {pydict_hits}"

    analyzer = _load_analyzer()
    telemetry_hits = _ring_hits(analyzer, "telemetry")
    runtime_hits = _ring_hits(analyzer, "runtime")
    assert len(telemetry_hits) < _BASELINE_TELEMETRY_HITS and not telemetry_hits
    assert len(runtime_hits) < _BASELINE_RUNTIME_HITS and not runtime_hits
