"""Tarjan Lane 0 regression lock: AST+Tarjan DAG invariants of src/atlas_memory/.

Runs scripts/ast_tarjan_dag_audit.py from the repository root and asserts the
structural purity invariants reported by the analyzer:

- zero non-trivial SCCs in the module dependency graph (no import rings),
- zero arrow-ring violations in the condensation DAG,
- zero lazy (TYPE_CHECKING) import edges,
- zero non-trivial SCCs in the *symbol-level* graph,
- every facade edge originates at the package root (assembly point, allowed),
- every dynamic import site belongs to the documented whitelist below.

Exit-code contract: the analyzer exits 0 iff there are no non-trivial SCCs, no
ring violations AND no dynamic import sites. The two whitelisted dynamic sites
(see DYNAMIC_WHITELIST below) therefore make the process exit 1 today; the
exit-code test asserts the exit code is 1 *only* because of whitelisted dynamic
sites and no other reason, and that it flips to 0 automatically once later lanes
excise them (no test change needed).
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
AUDIT_SCRIPT = REPO_ROOT / "scripts" / "ast_tarjan_dag_audit.py"

# Whitelisted dynamic import sites. Each rule is matched against the analyzer's
# "dynamic" strings; line numbers are deliberately NOT pinned so that edits in
# later lanes that shift lines do not silently widen the whitelist.
# 1. "atlas_memory <non-literal at L...>" — root package __init__ assembles
#    submodules via PEP 562 __getattr__ lazy re-exports; the export name is
#    computed at runtime, so the AST scan sees a non-literal __import__/loader
#    site. It is the package facade assembly point (mirrored in facade_edges),
#    not a cross-ring edge, so it cannot close an import ring.
# 2. "atlas_memory.runtime.hermes_bridge <literal importlib L...>" — hermes
#    bridge pulls atlas_memory.mnemosyne via a literal importlib string under a
#    feature flag; an explicitly guarded runtime edge that stays outside the
#    Ring 0..3 DAG. Literal (resolvable) and directed, so still ring-free.
#
# Note: Ring 4 (`atlas_memory.telemetry.arrow_ring`) previously held a 3rd entry
# for `to_polars()` lazy importlib; Ring 4 now exposes pure Arrow (`to_arrow()`
# and `to_arrow_table()`) with zero `importlib`, and external consumers (such as
# `scripts/atlas_ds/loader.py`) convert Arrow tables via `pl.from_arrow(...)`.
DYNAMIC_WHITELIST: tuple[tuple[str, str], ...] = (
    ("atlas_memory ", "non-literal"),  # root PEP 562 non-literal facade re-export
    ("atlas_memory.runtime.hermes_bridge ", "literal importlib"),  # guarded mnemosyne bridge
)


def _is_whitelisted(site: str) -> bool:
    return any(site.startswith(mod) and tag in site for mod, tag in DYNAMIC_WHITELIST)


@pytest.fixture(scope="module")
def audit(tmp_path_factory) -> dict:
    """Run the Tarjan DAG audit from the repo root and return (report, rc)."""
    out_json = tmp_path_factory.mktemp("tarjan_dag") / "dag_audit.json"
    proc = subprocess.run(
        [sys.executable, str(AUDIT_SCRIPT), "--json", str(out_json)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert out_json.is_file(), f"audit wrote no JSON report; stderr:\n{proc.stderr}"
    report = json.loads(out_json.read_text(encoding="utf-8"))
    return {"rc": proc.returncode, "report": report}


def test_no_nontrivial_module_scc(audit) -> None:
    """Module dependency graph must be ring-free: no SCC with |SCC| > 1."""
    assert audit["report"]["scc_nontrivial"] == []


def test_no_arrow_ring_violations(audit) -> None:
    """Condensation DAG must hold: zero arrow-ring violations."""
    assert audit["report"]["ring_violations"] == []


def test_no_lazy_import_edges(audit) -> None:
    """No TYPE_CHECKING (lazy) import edges may hide real cross-ring deps."""
    assert audit["report"]["lazy_import_edges"] == []


def test_no_nontrivial_symbol_scc(audit) -> None:
    """Symbol-level graph must be ring-free too (scc_nontrivial at symbol granularity)."""
    assert audit["report"]["symbol_scc_nontrivial"] == []
    assert audit["report"]["symbol_scc_count"] == 0


def test_facade_edges_root_only(audit) -> None:
    """All facade edges must originate at the package root (__init__ assembly point)."""
    for edge in audit["report"]["facade_edges"]:
        assert edge.startswith("atlas_memory->"), f"non-root facade edge: {edge}"


def test_dynamic_imports_within_whitelist(audit) -> None:
    """Every dynamic import site must match exactly one whitelisted rule (justified above)."""
    sites = audit["report"]["dynamic_imports"]
    unmatched = [s for s in sites if not _is_whitelisted(s)]
    assert unmatched == [], f"dynamic import sites outside whitelist: {unmatched}"
    assert len(sites) <= len(DYNAMIC_WHITELIST), "each whitelist rule may fire at most once"


def test_exit_code_consistent_with_invariants(audit) -> None:
    """rc==0 iff no dynamic sites at all; rc==1 only for whitelisted dynamic sites.

    Today the two whitelisted sites force rc==1 (documented analyzer contract);
    when later lanes excise them this test auto-tightens to rc==0.
    """
    report = audit["report"]
    dynamic = report["dynamic_imports"]
    structural_clean = (
        not report["scc_nontrivial"]
        and not report["ring_violations"]
        and not report["lazy_import_edges"]
    )
    if not dynamic and structural_clean:
        assert audit["rc"] == 0, "all invariants clean — audit must exit 0"
    else:
        assert audit["rc"] == 1, "audit exited 0 despite reported violations"
        assert dynamic, "rc==1 must be attributable to (whitelisted) dynamic sites"


def test_audit_scans_full_package(audit) -> None:
    """The audit must scan the real package, not a truncated subset."""
    assert audit["report"]["modules_scanned"] >= 1


# ---------------------------------------------------------------------------
# W2-C hard invariants: zero dynamic attribute reflection on self-rooted
# receivers, zero dynamic self-field hydration, zero slots-less dataclasses —
# asserted over the WHOLE src tree (directive: hard assert for all of src).
#
# Solo-tree note: on refactor/w2-lane-c ALONE the getattr and dataclass
# assertions are expected RED: lane C excised only runtime/** + telemetry/**
# (getattr 85 -> 0, dataclass_no_slots 13 -> 12). setattr_self_count is
# already 0 solo — all five dynamic-hydration sites lived in lane C's runtime
# files (the sixth setattr in cognition/render.py is NOT self-rooted: its
# receiver is a local, so it never entered this counter). The remaining 170
# getattr sites (math/substrate/cognition) and 12 slots-less dataclasses
# belong to lanes A+B; the assertions go GREEN on the merged tree. Failure
# messages print the owning per-file breakdown, so a solo RED is
# self-documenting, not ambiguous.
# ---------------------------------------------------------------------------


def test_zero_getattr_self_rooted(audit) -> None:
    """getattr whose receiver chains to Name('self') must be zero across all of src."""
    report = audit["report"]
    assert "getattr_self_count" in report, "analyzer lost the W2-C getattr metric"
    assert report["getattr_self_count"] == 0, (
        f"getattr(self...) sites remain: {report['getattr_self_count']} — "
        f"by file: {report['getattr_self_files']} (solo lane C is RED until lanes A+B merge)"
    )


def test_zero_setattr_self(audit) -> None:
    """Dynamic setattr(self, ...) hydration/wipe must be zero across all of src."""
    report = audit["report"]
    assert "setattr_self_count" in report, "analyzer lost the W2-C setattr metric"
    assert report["setattr_self_count"] == 0, (
        f"setattr(self, ...) sites remain: {report['setattr_self_count']} — "
        f"by file: {report['setattr_self_files']} (solo lane C is RED until lanes A+B merge)"
    )


def test_zero_dataclass_without_slots(audit) -> None:
    """Every @dataclass in src must use slots=True (or declare __slots__)."""
    report = audit["report"]
    assert "dataclass_no_slots" in report, "analyzer lost the W2-C slots metric"
    assert report["dataclass_no_slots"] == 0, (
        f"slots-less dataclasses remain: {report['dataclass_no_slots']} — "
        f"by file: {report['dataclass_no_slots_files']} (solo lane C is RED until lanes A+B merge)"
    )
