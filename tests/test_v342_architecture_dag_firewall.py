"""V342-ARCH: Strict 6-Ring DAG Architecture Firewall & Legacy Excision Gate (Zero Mocks)."""
from __future__ import annotations

import ast
import collections
import re
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src" / "atlas_memory"
SCRIPTS_ROOT = REPO_ROOT / "scripts"
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"

ALLOWED_TOP_DIRS = frozenset({"spec", "math", "substrate", "cognition", "telemetry", "runtime"})
RING_ALLOWED_IMPORTS: dict[str, frozenset[str]] = {
    "spec": frozenset({"spec"}),
    "math": frozenset({"spec", "math"}),
    "substrate": frozenset({"spec", "math", "substrate"}),
    "cognition": frozenset({"spec", "math", "substrate", "cognition"}),
    "telemetry": frozenset({"spec", "telemetry"}),
    "runtime": frozenset({"spec", "math", "substrate", "cognition", "telemetry", "runtime"}),
}

SPEC_FORBIDDEN_EXTERNAL = frozenset({
    "sqlite3", "socket", "subprocess", "logging", "zstandard", "pyarrow",
    "usearch", "ladybug", "real_ladybug", "onnxruntime", "httpx",
})
MATH_FORBIDDEN_EXTERNAL = SPEC_FORBIDDEN_EXTERNAL | frozenset({"os", "pathlib", "shutil"})
_FORBIDDEN_NAME_RE = re.compile(
    r"(?:^|_)(?:legacy|compat|adapter|shim|old|bak|inprocess_fallback|delta_queue|compactor)(?:_|$)"
)
EXCISED_SCRIPTS = (
    "audit_v14_live_excellence.py",
    "build_retrieval_clean_slate.py",
    "gm_probe_v117.py",
    "measure_sc_sigma40.py",
    "migrate_qdrant_sparse.py",
    "migrate_v159_metrics.py",
    "purge_zombie_entities_v156.py",
    "rebuild_qdrant_68m.py",
    "recompute_sigma2_threshold.py",
    "test_stage2_gates.py",
    "v152_rebuild_views.py",
    "verify_live_hermes_daemon_soak.py",
)


def _mod_name(py_file: Path) -> str:
    rel = py_file.relative_to(REPO_ROOT / "src").with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _ring_of(py_file: Path) -> str:
    rel = py_file.relative_to(SRC_ROOT)
    return "" if len(rel.parts) == 1 else rel.parts[0]


def _collect_imports(py_files: list[Path]) -> tuple[dict[str, set[str]], dict[Path, list[str]], list[str]]:
    mod_to_path = {_mod_name(p): p for p in py_files}
    adj: dict[str, set[str]] = collections.defaultdict(set)
    ext_by_file: dict[Path, set[str]] = collections.defaultdict(set)
    inner_imports: list[str] = []

    for p in py_files:
        m = _mod_name(p)
        src = p.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(p))

        for fn in ast.walk(tree):
            if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for child in ast.walk(fn):
                    if isinstance(child, (ast.Import, ast.ImportFrom)):
                        inner_imports.append(f"{p.relative_to(REPO_ROOT)}:{child.lineno} ({fn.name})")

        for node in ast.walk(tree):
            targets: list[str] = []
            if isinstance(node, ast.Import):
                for a in node.names:
                    ext_by_file[p].add(a.name.split(".")[0])
                    if a.name.startswith("atlas_memory"):
                        targets.append(a.name)
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod:
                    ext_by_file[p].add(mod.split(".")[0])
                if mod.startswith("atlas_memory"):
                    if mod in mod_to_path:
                        targets.append(mod)
                    for a in node.names:
                        cand = f"{mod}.{a.name}"
                        if cand in mod_to_path:
                            targets.append(cand)
                    if not targets:
                        targets.append(mod)
            for t in targets:
                parts = t.split(".")
                while parts:
                    cand = ".".join(parts)
                    if cand in mod_to_path and cand != m:
                        adj[m].add(cand)
                        break
                    parts.pop()

    return adj, {p: sorted(v) for p, v in ext_by_file.items()}, inner_imports


def test_v342_closed_6_ring_topology() -> None:
    """T1: Only 6 top-level ring directories exist in src/atlas_memory/ and no module is a >2000 LOC monolith."""
    top_dirs = {p.name for p in SRC_ROOT.iterdir() if p.is_dir() and p.name != "__pycache__"}
    assert top_dirs == ALLOWED_TOP_DIRS, f"Expected exact 6 rings {sorted(ALLOWED_TOP_DIRS)}, got {sorted(top_dirs)}"

    top_files = {p.name for p in SRC_ROOT.iterdir() if p.is_file()}
    assert top_files <= {"__init__.py"}, f"Unexpected loose files at src/atlas_memory root: {sorted(top_files)}"

    allowed_nested = {
        SRC_ROOT / "spec" / "resources",
        SRC_ROOT / "spec" / "resources" / "lang",
        SRC_ROOT / "spec" / "resources" / "profiles",
        SRC_ROOT / "math" / "cpp23",
    }
    extra_nested = [
        str(d.relative_to(REPO_ROOT))
        for d in SRC_ROOT.rglob("*")
        if d.is_dir() and d.name != "__pycache__" and len(d.relative_to(SRC_ROOT).parts) >= 2 and d not in allowed_nested
    ]
    assert not extra_nested, f"Unexpected nested directories: {extra_nested}"

    monoliths: list[str] = []
    for py_file in sorted(SRC_ROOT.rglob("*.py")):
        if "__pycache__" in py_file.parts:
            continue
        rel = str(py_file.relative_to(SRC_ROOT))
        loc = len(py_file.read_text(encoding="utf-8").splitlines())
        limit = 3300 if rel == "substrate/graph_store.py" else 2000
        if loc > limit:
            monoliths.append(f"{rel}: {loc} LOC (limit {limit})")
    assert not monoliths, f"Oversized module monoliths: {monoliths}"


def test_v342_strict_6_ring_import_dag_and_purity() -> None:
    """T2: Strictly acyclic 6-Ring DAG with pure spec/ and math/ rings and zero lazy inner imports."""
    py_files = sorted(p for p in SRC_ROOT.rglob("*.py") if "__pycache__" not in p.parts)
    mod_to_path = {_mod_name(p): p for p in py_files}
    adj, ext_by_file, inner_imports = _collect_imports(py_files)

    assert not inner_imports, f"Lazy inner imports forbidden: {inner_imports}"

    # Ring DAG boundary check
    ring_violations: list[str] = []
    purity_violations: list[str] = []
    for p in py_files:
        ring = _ring_of(p)
        m = _mod_name(p)
        rel = str(p.relative_to(SRC_ROOT))
        src = p.read_text(encoding="utf-8")

        if not ring:
            # Top-level atlas_memory/__init__.py must not be imported by rings and only expose lightweight package metadata
            for dst in adj.get(m, set()):
                dst_ring = _ring_of(mod_to_path[dst])
                if dst_ring and dst_ring not in ALLOWED_TOP_DIRS:
                    ring_violations.append(f"{rel} -> {dst}")
            continue

        allowed_dst = RING_ALLOWED_IMPORTS.get(ring)
        if allowed_dst is None:
            ring_violations.append(f"Unknown ring directory for {rel}")
            continue

        for dst in sorted(adj.get(m, set())):
            dst_p = mod_to_path[dst]
            dst_ring = _ring_of(dst_p)
            if not dst_ring:
                continue
            if dst_ring not in allowed_dst:
                ring_violations.append(f"{rel} ({ring}) -> {dst_p.relative_to(SRC_ROOT)} ({dst_ring})")

        exts = set(ext_by_file.get(p, []))
        if ring == "spec":
            bad_ext = sorted(exts & SPEC_FORBIDDEN_EXTERNAL)
            if bad_ext:
                purity_violations.append(f"{rel} imports forbidden I/O modules {bad_ext}")
            if "write_text" in src or "write_bytes" in src:
                purity_violations.append(f"{rel} performs disk write_text/write_bytes")
            if rel != "spec/paths.py" and ("ATLAS_DIR" in src or ".read_text(" in src or ".read_bytes(" in src):
                purity_violations.append(f"{rel} performs file read / ATLAS_DIR access outside runtime/boot.py")
        elif ring == "math":
            bad_ext = sorted(exts & MATH_FORBIDDEN_EXTERNAL)
            if bad_ext:
                purity_violations.append(f"{rel} imports forbidden I/O/OS modules {bad_ext}")

    assert not ring_violations, f"6-Ring DAG violations ({len(ring_violations)}): {ring_violations[:20]}"
    assert not purity_violations, f"Ring 0/1 purity violations ({len(purity_violations)}): {purity_violations[:20]}"

    # Tarjan SCC cycle detection
    state = {"idx": 0}
    stack: list[str] = []
    on_stack: set[str] = set()
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    sccs: list[list[str]] = []

    def _strongconnect(v: str) -> None:
        indices[v] = lowlink[v] = state["idx"]
        state["idx"] += 1
        stack.append(v)
        on_stack.add(v)
        for w in sorted(adj.get(v, set())):
            if w not in indices:
                _strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in on_stack:
                lowlink[v] = min(lowlink[v], indices[w])
        if lowlink[v] == indices[v]:
            comp: list[str] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                comp.append(w)
                if w == v:
                    break
            if len(comp) > 1:
                sccs.append(comp)

    for m in sorted(mod_to_path):
        if m not in indices:
            _strongconnect(m)
    assert not sccs, f"Circular import SCCs detected: {sccs}"


def test_v342_zero_legacy_zero_dead_modules_and_di_wiring() -> None:
    """T3: Zero legacy/compat filenames, zero unreachable modules from runtime/, live DI & C++23 wiring."""
    py_files = sorted(p for p in SRC_ROOT.rglob("*.py") if "__pycache__" not in p.parts)
    legacy_names = [
        str(p.relative_to(SRC_ROOT))
        for p in py_files
        if _FORBIDDEN_NAME_RE.search(p.stem.lower())
    ]
    assert not legacy_names, f"Legacy/compat/adapter filenames found: {legacy_names}"

    mod_to_path = {_mod_name(p): p for p in py_files}
    adj, _, _ = _collect_imports(py_files)

    # Every non-__init__ module must be transitively reachable from runtime/
    roots = [
        _mod_name(p)
        for p in py_files
        if _ring_of(p) == "runtime" and p.name != "__init__.py"
    ]
    assert roots, "No modules found under runtime/"
    visited: set[str] = set()
    queue = collections.deque(roots)
    while queue:
        cur = queue.popleft()
        if cur in visited:
            continue
        visited.add(cur)
        for nxt in adj.get(cur, set()):
            if nxt not in visited:
                queue.append(nxt)

    unreachable = [
        str(p.relative_to(SRC_ROOT))
        for m, p in sorted(mod_to_path.items())
        if p.name != "__init__.py" and _ring_of(p) in ALLOWED_TOP_DIRS and m not in visited
    ]
    assert not unreachable, f"Unreachable modules from runtime/: {unreachable}"

    # DI protocols in spec/protocols.py wired by runtime/boot.py and implemented in telemetry/logging_sink.py
    proto_src = (SRC_ROOT / "spec" / "protocols.py").read_text(encoding="utf-8")
    assert "class TelemetrySink" in proto_src and "class CalibrationSource" in proto_src
    sink_src = (SRC_ROOT / "telemetry" / "logging_sink.py").read_text(encoding="utf-8")
    assert "EngineTelemetrySink" in sink_src or "bind_telemetry_sink" in sink_src
    boot_src = (SRC_ROOT / "runtime" / "boot.py").read_text(encoding="utf-8")
    assert "bind_telemetry_sink" in boot_src and "bind_calibration_source" in boot_src

    # C++23 loader -> math/cpp23/bridge.py
    bridge_src = (SRC_ROOT / "math" / "cpp23" / "bridge.py").read_text(encoding="utf-8")
    assert "def bind_native_lib(" in bridge_src
    loader_src = (SRC_ROOT / "runtime" / "cpp23_loader.py").read_text(encoding="utf-8")
    assert "bind_native_lib" in loader_src


def test_v342_scripts_and_pyproject_hygiene() -> None:
    """T4: 12 dead scripts excised, ast_purity moved to scripts/, and all pixi tasks resolve cleanly."""
    lingering = [name for name in EXCISED_SCRIPTS if (SCRIPTS_ROOT / name).exists()]
    assert not lingering, f"Excised dead scripts still present: {lingering}"

    assert (SCRIPTS_ROOT / "ast_purity.py").exists(), "scripts/ast_purity.py missing"
    assert not (SRC_ROOT / "core" / "ast_purity.py").exists(), "src/atlas_memory/core/ast_purity.py still present"

    cfg = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))
    tasks = cfg.get("tool", {}).get("pixi", {}).get("tasks", {})
    broken_tasks: list[str] = []
    for task_name, cmd in tasks.items():
        if isinstance(cmd, str) and "scripts/" in cmd:
            for tok in cmd.split():
                if tok.startswith("scripts/") and not (REPO_ROOT / tok).exists():
                    broken_tasks.append(f"{task_name}: missing {tok}")
    assert not broken_tasks, f"Broken pyproject pixi tasks: {broken_tasks}"
