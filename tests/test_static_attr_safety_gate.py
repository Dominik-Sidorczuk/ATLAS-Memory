"""Static AST attribute-safety gate tests (negative & positive controls)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from scripts.check_attr_safety import scan_attribute_safety, scan_attribute_safety_source

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_negative_control_detects_missing_engine_and_self_attributes() -> None:
    """Checker MUST detect missing attributes on canonical subsystems and `self`."""
    bad_source = (
        "class DummyProbe:\n"
        "    def __init__(self) -> None:\n"
        "        self.known_ok = 1\n"
        "    def probe(self, engine) -> object:\n"
        "        _ = engine.nonexistent_attr_xyz\n"
        "        return self.missing_field_xyz\n"
    )
    violations = scan_attribute_safety_source(bad_source, rel="tests/_synthetic_probe.py")
    attrs = {(v.class_name, v.missing_attr) for v in violations}
    assert ("HybridMemoryEngine", "nonexistent_attr_xyz") in attrs
    assert ("DummyProbe", "missing_field_xyz") in attrs


def test_negative_control_detects_multi_hop_daemon_engine_missing_attr() -> None:
    """Checker MUST catch cross-file chained attribute bugs like `daemon.engine.<missing>`."""
    bad_chain = (
        "from atlas_memory.runtime.daemon import AtlasDaemon\n"
        "def inspect_daemon(daemon: AtlasDaemon) -> object:\n"
        "    return daemon.engine.missing_arbiter_xyz\n"
    )
    violations = scan_attribute_safety_source(bad_chain, rel="tests/_synthetic_chain.py")
    assert any(
        v.class_name == "HybridMemoryEngine" and v.missing_attr == "missing_arbiter_xyz"
        for v in violations
    ), f"Expected HybridMemoryEngine.missing_arbiter_xyz violation, got: {violations}"


def test_positive_control_src_atlas_memory_has_zero_violations_and_cli_passes() -> None:
    """Full `src/atlas_memory/` scan returns 0 violations and CLI exits 0."""
    violations = scan_attribute_safety(REPO_ROOT / "src" / "atlas_memory")
    assert violations == [], f"Unexpected static attribute violations: {[v.format_line() for v in violations]}"

    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "check_attr_safety.py")],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"check_attr_safety.py failed:\n{proc.stdout}\n{proc.stderr}"
    assert "ATTR-SAFETY PASS" in proc.stdout
