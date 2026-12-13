"""Permanent Zero-Backcompat AST Purity & Hygiene Scanner for src/atlas_memory/."""
from __future__ import annotations

import ast
import pathlib
import re
from typing import Dict, List, Tuple, cast

_VERSION_ID_RE = re.compile(r"^_?v\d{2,3}_", re.IGNORECASE)
_FORBIDDEN_NAME_RE = re.compile(r"(^(compat|legacy)|(_compat|_legacy|_v\d+)$)", re.IGNORECASE)
_BANNED_LEGACY_ALIASES: frozenset[str] = frozenset({
    "Qdrant" + "VectorStore",
    "qdrant" + "_location",
    "w_" + "ttt",
    "Retrieval" + "Pipeline",
    "build_envelope" + "_snapshot",
    "base_decay" + "_rate",
    "ttt" + "_energy",
})


def _rel_path(path: pathlib.Path, root: pathlib.Path) -> str:
    return str(path.relative_to(root))


def scan_versioned_identifiers(src_root: pathlib.Path) -> List[str]:
    """Rule 1: Ban version-tagged classes, functions, methods, and self.<attr>."""
    violations: List[str] = []
    for p in sorted(src_root.rglob("*.py")):
        rel = _rel_path(p, src_root)
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                if _VERSION_ID_RE.match(node.name):
                    violations.append(f"{rel}:{node.lineno} ({type(node).__name__} {node.name})")
            elif isinstance(node, ast.Attribute):
                if isinstance(node.value, ast.Name) and node.value.id == "self":
                    if _VERSION_ID_RE.match(node.attr):
                        violations.append(f"{rel}:{node.lineno} (self.{node.attr})")
    return violations


def scan_self_cls_attr_reflection(src_root: pathlib.Path) -> List[str]:
    """Rule 2: Ban getattr(self|cls, ...) and hasattr(self|cls, ...)."""
    violations: List[str] = []
    for p in sorted(src_root.rglob("*.py")):
        rel = _rel_path(p, src_root)
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if node.func.id in ("getattr", "hasattr") and node.args:
                    first = node.args[0]
                    if isinstance(first, ast.Name) and first.id in ("self", "cls"):
                        attr_repr = ast.unparse(node.args[1]) if len(node.args) > 1 else "?"
                        violations.append(f"{rel}:{node.lineno} ({node.func.id}({first.id}, {attr_repr}))")
    return violations


def scan_compat_legacy_modules_and_classes(src_root: pathlib.Path) -> List[str]:
    """Rule 3: Ban compat*/legacy*/*_vN modules and classes."""
    violations: List[str] = []
    for p in sorted(src_root.rglob("*.py")):
        rel = _rel_path(p, src_root)
        stem = p.stem
        if _FORBIDDEN_NAME_RE.search(stem):
            violations.append(f"{rel}:1 (module {stem})")
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and _FORBIDDEN_NAME_RE.search(node.name):
                violations.append(f"{rel}:{node.lineno} (class {node.name})")
    return violations


def scan_silent_exception_swallows(src_root: pathlib.Path) -> List[str]:
    """Rule 4: Ban unlogged, non-reraising exception swallows (single or tuple runtime/broad handlers)."""
    violations: List[str] = []
    for p in sorted(src_root.rglob("*.py")):
        rel = _rel_path(p, src_root)
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler):
                has_log = any(
                    isinstance(c, ast.Call)
                    and (
                        "log" in ast.unparse(c.func).lower()
                        or "record_swallow" in ast.unparse(c.func).lower()
                        or "warnings.warn" in ast.unparse(c.func).lower()
                        or "diagnosticnote" in ast.unparse(c.func).lower()
                    )
                    for c in ast.walk(node)
                )
                has_raise = any(isinstance(c, ast.Raise) for c in ast.walk(node))
                if has_log or has_raise:
                    continue
                exc_repr = ast.unparse(node.type) if node.type else "bare"
                is_broad_or_pass = (
                    (bool(node.body) and isinstance(node.body[0], ast.Pass))
                    or "Exception" in exc_repr
                    or "RuntimeError" in exc_repr
                    or "sqlite3.Error" in exc_repr
                    or node.type is None
                )
                if is_broad_or_pass:
                    violations.append(f"{rel}:{node.lineno} (except {exc_repr[:40]})")
    return violations


def scan_ghost_modules(src_root: pathlib.Path) -> List[str]:
    """Rule 5: Ban unimported ghost modules inside src/atlas_memory/."""
    repo_root = src_root.parents[1]
    imported: set[str] = set()
    scan_dirs = [src_root, repo_root / "tests", repo_root / "scripts"]
    for base in scan_dirs:
        if not base.exists():
            continue
        for p in sorted(base.rglob("*.py")):
            tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for a in node.names:
                        imported.add(a.name)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imported.add(node.module)
                    for a in node.names:
                        imported.add(f"{node.module}.{a.name}")
    ghosts: List[str] = []
    for p in sorted(src_root.rglob("*.py")):
        rel = _rel_path(p, src_root)
        if p.name in ("__init__.py", "__main__.py"):
            continue
        mod = "atlas_memory." + ".".join(p.relative_to(src_root).with_suffix("").parts)
        if mod not in imported and not any(imp.startswith(mod + ".") for imp in imported):
            ghosts.append(f"{rel}:1 (unimported module {mod})")
    return ghosts


def scan_banned_legacy_aliases(src_root: pathlib.Path) -> List[str]:
    """Rule 6: Ban hard-cutover removed legacy aliases & ambiguous field names in src/atlas_memory/."""
    violations: List[str] = []
    for p in sorted(src_root.rglob("*.py")):
        rel = _rel_path(p, src_root)
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        for node in ast.walk(tree):
            hit: str | None = None
            if isinstance(node, ast.Name) and node.id in _BANNED_LEGACY_ALIASES:
                hit = node.id
            elif isinstance(node, ast.Attribute) and node.attr in _BANNED_LEGACY_ALIASES:
                hit = node.attr
            elif isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in _BANNED_LEGACY_ALIASES:
                hit = node.name
            elif isinstance(node, (ast.arg, ast.keyword)) and node.arg in _BANNED_LEGACY_ALIASES:
                hit = node.arg
            elif isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in _BANNED_LEGACY_ALIASES:
                hit = node.value
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                for a in node.names:
                    if a.name in _BANNED_LEGACY_ALIASES or (a.asname and a.asname in _BANNED_LEGACY_ALIASES):
                        hit = a.name
                        break
            if hit is not None:
                violations.append(f"{rel}:{getattr(node, 'lineno', 1)} ({hit})")
    return violations


_CRITICAL_DEBUG_SWALLOW_MODULES: tuple[str, ...] = (
    "substrate/write_path.py",
    "substrate/kv_wal.py",
    "runtime/daemon.py",
)

_ALLOWED_TOP_DIRS = frozenset({"spec", "math", "substrate", "cognition", "telemetry", "runtime"})
_RING_ALLOWED_IMPORTS: dict[str, frozenset[str]] = {
    "spec": frozenset({"spec"}),
    "math": frozenset({"spec", "math"}),
    "substrate": frozenset({"spec", "math", "substrate"}),
    "cognition": frozenset({"spec", "math", "substrate", "cognition"}),
    "telemetry": frozenset({"spec", "telemetry"}),
    "runtime": frozenset({"spec", "math", "substrate", "cognition", "telemetry", "runtime"}),
}
_SPEC_FORBIDDEN_EXT = frozenset({"sqlite3", "socket", "subprocess", "logging", "zstandard", "pyarrow", "usearch", "ladybug", "real_ladybug", "onnxruntime", "httpx"})
_MATH_FORBIDDEN_EXT = _SPEC_FORBIDDEN_EXT | frozenset({"os", "pathlib", "shutil"})
_FORBIDDEN_STEM_RE = re.compile(r"(?:^|_)(?:legacy|compat|adapter|shim|old|bak|inprocess_fallback|delta_queue|compactor)(?:_|$)")


def _is_debug_log_call(call: ast.Call) -> bool:
    if isinstance(call.func, ast.Attribute) and call.func.attr == "debug":
        return True
    func_name = (
        call.func.id
        if isinstance(call.func, ast.Name)
        else (call.func.attr if isinstance(call.func, ast.Attribute) else "")
    )
    if func_name == "log_event":
        if len(call.args) >= 2 and isinstance(call.args[1], ast.Constant) and isinstance(call.args[1].value, str):
            if call.args[1].value.upper() == "DEBUG":
                return True
        for kw in call.keywords:
            if kw.arg == "level" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                if kw.value.value.upper() == "DEBUG":
                    return True
    return False


def scan_critical_debug_swallows(src_root: pathlib.Path) -> List[str]:
    """Rule 7: Ban non-reraising except handlers logging at DEBUG in critical write modules."""
    violations: List[str] = []
    for rel in _CRITICAL_DEBUG_SWALLOW_MODULES:
        p = src_root / rel
        if not p.is_file():
            continue
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ExceptHandler):
                continue
            if any(isinstance(c, ast.Raise) for c in ast.walk(node)):
                continue
            if any(isinstance(c, ast.Call) and _is_debug_log_call(c) for c in ast.walk(node)):
                exc_repr = ast.unparse(node.type) if node.type else "bare"
                violations.append(f"{rel}:{node.lineno} (except {exc_repr[:40]} -> DEBUG)")
    return violations


def scan_six_ring_dag_architecture(src_root: pathlib.Path) -> List[str]:
    """Rule 8 (V342 T1–T3): Enforces 6-Ring DAG topology, <=2000 LOC cap, pure spec/math, 0 SCCs, 0 inner imports, full runtime reachability."""
    import collections

    violations: List[str] = []
    top_dirs = {p.name for p in src_root.iterdir() if p.is_dir() and p.name != "__pycache__"}
    if top_dirs != _ALLOWED_TOP_DIRS:
        violations.append(f"6-Ring dirs mismatch: expected {sorted(_ALLOWED_TOP_DIRS)}, got {sorted(top_dirs)}")

    py_files = sorted(p for p in src_root.rglob("*.py") if "__pycache__" not in p.parts)
    mod_to_path: Dict[str, pathlib.Path] = {}
    for p in py_files:
        rel = p.relative_to(src_root.parent).with_suffix("")
        parts = list(rel.parts)
        if parts[-1] == "__init__":
            parts = parts[:-1]
        mod_to_path[".".join(parts)] = p

    adj: Dict[str, set[str]] = collections.defaultdict(set)
    for p in py_files:
        rel = _rel_path(p, src_root)
        rel_parts = p.relative_to(src_root).parts
        ring = "" if len(rel_parts) == 1 else rel_parts[0]
        src = p.read_text(encoding="utf-8")
        loc = len(src.splitlines())
        limit = 3300 if rel == "substrate/graph_store.py" else 2000
        if loc > limit:
            violations.append(f"{rel}:1 (LOC={loc} > {limit})")
        if _FORBIDDEN_STEM_RE.search(p.stem.lower()):
            violations.append(f"{rel}:1 (forbidden stem {p.stem})")

        tree = ast.parse(src, filename=str(p))
        for fn in ast.walk(tree):
            if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for ch in ast.walk(fn):
                    if isinstance(ch, (ast.Import, ast.ImportFrom)):
                        violations.append(f"{rel}:{ch.lineno} (inner import in {fn.name})")

        exts: set[str] = set()
        m_name = next(k for k, v in mod_to_path.items() if v == p)
        for node in ast.walk(tree):
            targets: List[str] = []
            if isinstance(node, ast.Import):
                for a in node.names:
                    exts.add(a.name.split(".")[0])
                    if a.name.startswith("atlas_memory"):
                        targets.append(a.name)
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod:
                    exts.add(mod.split(".")[0])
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
                    if cand in mod_to_path and cand != m_name:
                        adj[m_name].add(cand)
                        break
                    parts.pop()

        allowed_dst = _RING_ALLOWED_IMPORTS.get(ring)
        if ring and allowed_dst is not None:
            for dst in sorted(adj.get(m_name, set())):
                dp = mod_to_path[dst].relative_to(src_root).parts
                dst_ring = "" if len(dp) == 1 else dp[0]
                if dst_ring and dst_ring not in allowed_dst:
                    violations.append(f"{rel}:1 ({ring} -> {dst_ring} forbidden)")

        if ring == "spec" and (exts & _SPEC_FORBIDDEN_EXT):
            violations.append(f"{rel}:1 (spec forbidden ext {sorted(exts & _SPEC_FORBIDDEN_EXT)})")
        elif ring == "math" and (exts & _MATH_FORBIDDEN_EXT):
            violations.append(f"{rel}:1 (math forbidden ext {sorted(exts & _MATH_FORBIDDEN_EXT)})")

    # Reachability from runtime/
    roots = [m for m, p in mod_to_path.items() if p.relative_to(src_root).parts[0] == "runtime" and p.name != "__init__.py"]
    visited: set[str] = set()
    q = collections.deque(roots)
    while q:
        cur = q.popleft()
        if cur in visited:
            continue
        visited.add(cur)
        for nxt in adj.get(cur, set()):
            if nxt not in visited:
                q.append(nxt)
    for m, p in sorted(mod_to_path.items()):
        if p.name != "__init__.py" and m not in visited:
            violations.append(f"{_rel_path(p, src_root)}:1 (unreachable from runtime/)")

    return violations


_COLUMNAR_HOT_FUNCTIONS: frozenset[str] = frozenset({
    "fetch_hot_buffer_items",
    "_collect_hot_candidates",
    "_apply_hot_candidates",
    "_process_vector_hits",
    "_assemble_selection",
    "_lemma_bound_expansion",
    "_topup_underfill",
    "_max_cpof_severity",
})


def _is_dict_isinstance_call(node: ast.Call) -> bool:
    if not (isinstance(node.func, ast.Name) and node.func.id == "isinstance" and len(node.args) >= 2):
        return False
    arg1 = node.args[1]
    if isinstance(arg1, ast.Name) and arg1.id == "dict":
        return True
    if isinstance(arg1, ast.Tuple):
        return any(isinstance(el, ast.Name) and el.id == "dict" for el in arg1.elts)
    return False


def scan_columnar_purity_source(source: str, rel: str) -> List[str]:
    """Columnar Purity Gate on a single file source:
    1) Zero opt_attr(...) calls anywhere in src/
    2) Zero .to_pydict() / .to_pylist() calls outside substrate/graph_store_io_parquet.py
    3) Zero dict(getattr(...)) anywhere in candidates.py / read_pipeline.py, and zero getattr(...) inside columnar hot loops
    4) Zero isinstance(..., dict) inside columnar hot retrieval functions
    """
    violations: List[str] = []
    tree = ast.parse(source, filename=rel)
    rel_norm = rel.replace("\\", "/")
    allow_py_export = rel_norm.endswith("substrate/graph_store_io_parquet.py")
    in_hot_module = rel_norm.endswith(("cognition/candidates.py", "cognition/read_pipeline.py"))

    def _visit(node: ast.AST, active_fn: str | None) -> None:
        cur_fn = active_fn
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            cur_fn = node.name
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id == "opt_attr":
                    violations.append(f"{rel}:{node.lineno} (banned opt_attr call)")
                elif in_hot_module and node.func.id == "dict" and node.args:
                    arg0 = node.args[0]
                    is_getattr_call = isinstance(arg0, ast.Call) and isinstance(arg0.func, ast.Name) and arg0.func.id == "getattr"
                    is_or_getattr = (
                        isinstance(arg0, ast.BoolOp)
                        and any(isinstance(v, ast.Call) and isinstance(v.func, ast.Name) and v.func.id == "getattr" for v in arg0.values)
                    )
                    if is_getattr_call or is_or_getattr:
                        violations.append(f"{rel}:{node.lineno} (dict(getattr(...)) glue in {cur_fn or '<module>'})")
                elif in_hot_module and cur_fn in _COLUMNAR_HOT_FUNCTIONS:
                    if node.func.id == "getattr":
                        violations.append(f"{rel}:{node.lineno} (getattr() inside columnar hot function {cur_fn})")
                    elif _is_dict_isinstance_call(node):
                        violations.append(f"{rel}:{node.lineno} (isinstance(..., dict) inside columnar hot function {cur_fn})")
            elif isinstance(node.func, ast.Attribute) and node.func.attr in ("to_pydict", "to_pylist"):
                if not allow_py_export:
                    violations.append(f"{rel}:{node.lineno} (unauthorized .{node.func.attr}() outside graph_store_io_parquet.py)")
        for child in ast.iter_child_nodes(node):
            _visit(child, cur_fn)

    _visit(tree, None)
    return violations


def scan_columnar_purity(src_root: pathlib.Path) -> List[str]:
    """Rule 9: Enforce Parse-at-Boundary & Zero-Dict-Glue Columnar Purity across src/."""
    violations: List[str] = []
    for p in sorted(src_root.rglob("*.py")):
        rel = _rel_path(p, src_root)
        violations.extend(scan_columnar_purity_source(p.read_text(encoding="utf-8"), rel))
    return violations


# ---------------------------------------------------------------------------
# SOTA 2028 Wave 1 (Lane B): per-ring columnar / zero-backcompat enforcement
# ---------------------------------------------------------------------------
# This gate sweeps EVERY module under src/atlas_memory/ (tests/ is exempt by
# doctrine) and grades hits per ring via RING_ENFORCEMENT. Rings mapped to True
# fail the CLI with a non-zero exit; rings mapped to False only print a
# counter that later waves drive to zero. Promoting a ring to hard enforcement
# is a one-line change in RING_ENFORCEMENT below.
RESIDUAL_SAMPLE_LIMIT: int = 5
_EXEMPT_DIR_PARTS: frozenset[str] = frozenset({"tests", "__pycache__"})
_ROW_EXPORT_ATTRS: frozenset[str] = frozenset({"to_pydict", "to_pylist"})
# SOTA 2028 Fala 4: shotgun dict parsing. A surviving isinstance(x, dict) is legal only at a
# DECLARED parse boundary: a value coming straight out of a serializer decoder, or a statement
# carrying this marker on it or the line above (parameter annotations alone no longer exempt
# internal dict checks). Everything else is internal glue.
_BOUNDARY_MARKER: str = "# Boundary parse:"
_DECODER_FUNCS: frozenset[str] = frozenset({"loads", "load", "decode"})
RING_ENFORCEMENT: Dict[str, bool] = {
    "spec": True,
    "substrate": True,
    "cognition": True,
    "math": True,
    "telemetry": True,
    "runtime": True,
}
# SOTA 2028 Fala 3: the whole src/atlas_memory tree is under HARD FAIL (tests/ exempt by
# doctrine). An unknown/added ring must not silently slip through report-only mode.
DEFAULT_RING_HARD_FAIL: bool = True


def _ring_is_hard(ring: str) -> bool:
    return RING_ENFORCEMENT.get(ring, DEFAULT_RING_HARD_FAIL) is True


def _ring_mode(ring: str) -> str:
    return "hard" if _ring_is_hard(ring) else "residual"


# Structural whitelist: unlocks ONE construct in ONE enclosing function, never
# a whole file. Keyed on (relative path suffix, sub-rule, enclosing function).
_STRUCTURAL_WHITELIST: Tuple[Dict[str, str], ...] = (
    {
        "rel": "substrate/graph_store_io_parquet.py",
        "rule": "row_materialization_export",
        "function": "_unzip_rows",
        "reason": (
            "UNWIND $batch fallback: the Kuzu/Ladybug Cython QueryResult exposes no "
            "array binding, so the documented contract of the COPY FROM fallback "
            "(verified at HEAD 8928c24: _unzip_rows -> conn.execute(UNWIND $batch ...)) "
            "is a Python list[dict]. Row export is permitted only inside _unzip_rows; "
            "every other symbol in this module stays subject to the rule."
        ),
    },
)


def _iter_source_files(src_root: pathlib.Path) -> List[pathlib.Path]:
    """All *.py under src_root, excluding tests/ and __pycache__ anywhere in the path."""
    return sorted(
        p
        for p in src_root.rglob("*.py")
        if not (set(p.relative_to(src_root).parts) & _EXEMPT_DIR_PARTS)
    )


def _ring_of(rel: str) -> str:
    parts = rel.replace("\\", "/").split("/")
    return parts[0] if len(parts) > 1 else "<root>"


def _is_getattr_call(node: ast.AST) -> bool:
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr"


_DICT_TYPE_NAMES: frozenset[str] = frozenset({"dict", "Mapping", "MutableMapping"})
_MAPPING_ATTR_NAMES: frozenset[str] = frozenset({"Mapping", "MutableMapping"})


def _isinstance_dict_target(node: ast.Call) -> ast.AST | None:
    """Return the tested expression when `isinstance(<expr>, dict|Mapping|MutableMapping)` (also inside a tuple)."""
    if not (isinstance(node.func, ast.Name) and node.func.id == "isinstance" and len(node.args) >= 2):
        return None
    candidates = node.args[1].elts if isinstance(node.args[1], ast.Tuple) else [node.args[1]]
    for cand in candidates:
        if isinstance(cand, ast.Name) and cand.id in _DICT_TYPE_NAMES:
            return node.args[0]
        if isinstance(cand, ast.Attribute) and cand.attr in _MAPPING_ATTR_NAMES:
            return node.args[0]
    return None


def _type_is_dict_target(node: ast.Compare) -> ast.AST | None:
    """Return tested expression for `type(x) is dict` / `type(x) == dict` bypass patterns."""
    if len(node.ops) != 1 or len(node.comparators) != 1:
        return None
    if not isinstance(node.ops[0], (ast.Is, ast.IsNot, ast.Eq, ast.NotEq)):
        return None
    left, right = node.left, node.comparators[0]
    for call_side, dict_side in ((left, right), (right, left)):
        if (
            isinstance(dict_side, ast.Name)
            and dict_side.id == "dict"
            and isinstance(call_side, ast.Call)
            and isinstance(call_side.func, ast.Name)
            and call_side.func.id == "type"
            and len(call_side.args) == 1
        ):
            return call_side.args[0]
    return None


def _has_boundary_marker(lines: List[str], lineno: int) -> bool:
    return any(
        0 <= idx < len(lines) and _BOUNDARY_MARKER in lines[idx]
        for idx in (lineno - 1, lineno - 2)
    )


def _decoder_assigned_names(scope: ast.AST) -> set[str]:
    """Names assigned from a decoder call inside one function/module scope (nested defs excluded)."""
    names: set[str] = set()
    stack: list[ast.AST] = list(ast.iter_child_nodes(scope))
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            value = node.value
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if isinstance(value, ast.Call):
                func = value.func
                name = func.attr if isinstance(func, ast.Attribute) else (func.id if isinstance(func, ast.Name) else "")
                if name in _DECODER_FUNCS:
                    names.update(t.id for t in targets if isinstance(t, ast.Name))
        stack.extend(ast.iter_child_nodes(node))
    return names


def _dict_check_is_boundary(
    target: ast.AST,
    fn_node: ast.AST | None,
    node: ast.Call | ast.Compare,
    lines: List[str],
    decoder_names: set[str],
) -> bool:
    """True when the dict test sits on a declared parse boundary (not via param annotation alone)."""
    _ = fn_node
    if isinstance(target, ast.Name) and target.id in decoder_names:
        return True
    if isinstance(target, ast.Call):
        func = target.func
        name = func.attr if isinstance(func, ast.Attribute) else (func.id if isinstance(func, ast.Name) else "")
        if name in _DECODER_FUNCS:
            return True
    return _has_boundary_marker(lines, node.lineno)


def _contains_getattr_call(node: ast.AST) -> bool:
    return any(_is_getattr_call(child) for child in ast.walk(node))


def analyze_sota2028_source(source: str, rel: str) -> List[Dict[str, object]]:
    """String-level analyzer for the SOTA 2028 gate; importable without the CLI.

    Heuristic (AST only, so docstrings/comments never count):

    * ``opt_attr_call``: any ``opt_attr(...)`` call, banned tree-wide.
    * ``dict_getattr_glue``: ``dict(X)`` where X is ``getattr(...)`` itself or a
      BoolOp (``or`` chain) containing a ``getattr(...)`` operand, i.e. the
      ``dict(getattr(obj, "metadata", {}) or {})`` materialization idiom.
    * ``domain_getattr_cascade``: ``getattr(recv, "attr", default)`` where
      ``recv`` is a bare ``Name`` or an attribute chain rooted at one - this is
      the domain-object proxy, because AST cannot type-infer the receiver, so
      the receiver's *shape* (a bare name / dotted attribute, NOT ``self`` /
      ``cls``, which Rule 2 owns) is what identifies a domain object. The hit
      requires a *cascade*: the receiver is itself a ``getattr(...)`` call or
      the default argument contains a ``getattr(...)`` call. A nested fallback
      across two attribute names is a hidden runtime backcompat shim; a single
      probe with a literal default (an optional-field read) is legitimate.
      This is a conservative structural heuristic, not semantic type inference.
    * ``row_materialization_export``: ``.to_pydict()`` / ``.to_pylist()``
      attribute calls (row-wise Arrow/PyArrow export), outside the whitelist.
    * ``dict_shotgun_parse`` (Fala 4 / Vector 3): ``isinstance(x, dict)`` that is NOT on a
      declared boundary - boundary means ``x`` is the direct result of a decoder call
      (``json.loads`` / ``msgspec.json.decode`` / ``.load``) or the statement carries the
      ``# Boundary parse:`` marker (parameter annotations alone never exempt dict checks).
      Zero-ledger enforcement: ceiling is 0 across 100% of ``src/atlas_memory/``.
    """
    hits: List[Dict[str, object]] = []
    ring = _ring_of(rel)
    tree = ast.parse(source, filename=rel)
    lines: List[str] = source.splitlines()
    module_decoder_names = _decoder_assigned_names(tree)
    decoder_by_fn = {
        id(fn): _decoder_assigned_names(fn)
        for fn in ast.walk(tree)
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef))
    }

    def _visit(node: ast.AST, active_fn: str | None, fn_node: ast.AST | None) -> None:
        cur_fn = active_fn
        cur_fn_node = fn_node
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            cur_fn = node.name
            cur_fn_node = node
        if isinstance(node, ast.Compare):
            cmp_target = _type_is_dict_target(node)
            if cmp_target is not None:
                decoder_names = decoder_by_fn.get(id(cur_fn_node), module_decoder_names) if cur_fn_node is not None else module_decoder_names
                if not _dict_check_is_boundary(cmp_target, cur_fn_node, node, lines, decoder_names):
                    hits.append(
                        _hit(
                            "dict_shotgun_parse",
                            rel,
                            ring,
                            node,
                            cur_fn,
                            f"type({ast.unparse(cmp_target)[:48]}) == dict outside a declared boundary",
                        )
                    )
        if isinstance(node, ast.Call):
            func = node.func
            dict_target = _isinstance_dict_target(node) if isinstance(func, ast.Name) else None
            if dict_target is not None:
                decoder_names = decoder_by_fn.get(id(cur_fn_node), module_decoder_names) if cur_fn_node is not None else module_decoder_names
                if not _dict_check_is_boundary(dict_target, cur_fn_node, node, lines, decoder_names):
                    hits.append(
                        _hit(
                            "dict_shotgun_parse",
                            rel,
                            ring,
                            node,
                            cur_fn,
                            f"isinstance({ast.unparse(dict_target)[:48]}, dict) outside a declared boundary",
                        )
                    )
            if isinstance(func, ast.Name):
                if func.id == "opt_attr":
                    hits.append(_hit("opt_attr_call", rel, ring, node, cur_fn, "opt_attr(...) call"))
                elif func.id == "dict" and node.args:
                    arg0 = node.args[0]
                    is_ga = _is_getattr_call(arg0)
                    is_or_ga = isinstance(arg0, ast.BoolOp) and any(
                        _is_getattr_call(v) for v in arg0.values
                    )
                    if is_ga or is_or_ga:
                        hits.append(
                            _hit("dict_getattr_glue", rel, ring, node, cur_fn, "dict(getattr(...)) glue")
                        )
                elif func.id == "getattr" and len(node.args) >= 3:
                    recv = node.args[0]
                    recv_is_domain = isinstance(recv, (ast.Name, ast.Attribute)) and not (
                        isinstance(recv, ast.Name) and recv.id in ("self", "cls")
                    )
                    if recv_is_domain and (
                        _is_getattr_call(recv)
                        or any(_contains_getattr_call(a) for a in node.args[1:])
                    ):
                        hits.append(
                            _hit(
                                "domain_getattr_cascade",
                                rel,
                                ring,
                                node,
                                cur_fn,
                                "nested getattr fallback probe",
                            )
                        )
            elif isinstance(func, ast.Attribute) and func.attr in _ROW_EXPORT_ATTRS:
                hits.append(
                    _hit("row_materialization_export", rel, ring, node, cur_fn, f".{func.attr}() row export")
                )
        for child in ast.iter_child_nodes(node):
            _visit(child, cur_fn, cur_fn_node)

    _visit(tree, None, None)
    return hits


def _hit(rule: str, rel: str, ring: str, node: ast.AST, fn: str | None, detail: str) -> Dict[str, object]:
    return {
        "rule": rule,
        "rel": rel,
        "ring": ring,
        "lineno": node.lineno,
        "function": fn or "<module>",
        "expr": ast.unparse(node)[:120],
        "detail": detail,
    }


def _whitelist_reason(hit: Dict[str, object]) -> str | None:
    for entry in _STRUCTURAL_WHITELIST:
        if (
            str(hit["rel"]).replace("\\", "/").endswith(entry["rel"])
            and hit["rule"] == entry["rule"]
            and hit["function"] == entry["function"]
        ):
            return entry["reason"]
    return None


def collect_sota2028_report(src_root: pathlib.Path) -> Dict[str, object]:
    """Scan every non-test module; grade each hit by its ring's enforcement mode (zero ledger)."""
    hard: List[str] = []
    residual: Dict[Tuple[str, str], List[str]] = {}
    whitelisted: List[str] = []
    for p in _iter_source_files(src_root):
        rel = _rel_path(p, src_root)
        for hit in analyze_sota2028_source(p.read_text(encoding="utf-8"), rel):
            reason = _whitelist_reason(hit)
            if reason is not None:
                whitelisted.append(
                    f'{hit["rel"]}:{hit["lineno"]} rule={hit["rule"]} fn={hit["function"]} :: reason: {reason}'
                )
                continue
            mode = _ring_mode(str(hit["ring"]))
            line = f'{hit["rel"]}:{hit["lineno"]} ({hit["rule"]}) {hit["detail"]}: {hit["expr"]}'
            if mode == "hard":
                hard.append(line)
            else:
                residual.setdefault((str(hit["rule"]), str(hit["ring"])), []).append(
                    f'{hit["rel"]}:{hit["lineno"]}'
                )
    return {"hard": hard, "residual": residual, "whitelisted": whitelisted, "ledger_counts": {}}


def format_sota2028_residual(report: Dict[str, object]) -> List[str]:
    """Per-ring residual counter lines: rule name, ring, count, first few hits."""
    lines = [
        "[sota2028] enforcement: "
        + ", ".join(f"{r}={_ring_mode(r)}" for r in sorted(RING_ENFORCEMENT))
    ]
    residual = cast(Dict[Tuple[str, str], List[str]], report.get("residual") or {})
    whitelisted = cast(List[str], report.get("whitelisted") or [])
    for (rule, ring), hits in sorted(residual.items()):
        samples = ", ".join(hits[:RESIDUAL_SAMPLE_LIMIT])
        more = "" if len(hits) <= RESIDUAL_SAMPLE_LIMIT else f" (+{len(hits) - RESIDUAL_SAMPLE_LIMIT} more)"
        lines.append(f"[sota2028-residual] rule={rule} ring={ring} count={len(hits)} :: {samples}{more}")
    for note in whitelisted:
        lines.append(f"[sota2028-whitelist] {note}")
    return lines


def scan_sota2028_enforcement(src_root: pathlib.Path) -> List[str]:
    """Rule 10: SOTA 2028 per-ring enforcement over src/atlas_memory (tests/ exempt)."""
    return cast(List[str], collect_sota2028_report(src_root)["hard"])


_STATUS_BYPASS_RINGS: tuple[str, ...] = ("math/", "substrate/", "cognition/")
_STATUS_BYPASS_EXEMPT: frozenset[str] = frozenset({
    "substrate/state_repo.py",
    "substrate/arrow_causal.py",
})
_STATUS_VALUE_LITERALS: frozenset[str] = frozenset({
    "active",
    "suspended",
    "superseded",
    "falsified",
    "NEEDS_REVERIFICATION",
    "needs_reverification",
})
_STATUS_KEY_LITERALS: frozenset[str] = frozenset({
    "epistemic_status",
    "is_superseded",
})
_STATUS_ALL_LITERALS: frozenset[str] = _STATUS_VALUE_LITERALS | _STATUS_KEY_LITERALS
_BUS_EXPORT_MODULES: tuple[str, ...] = ("spec/bus.py", "substrate/arrow_causal.py")


def scan_status_string_bypass_source(source: str, rel: str) -> List[str]:
    """Rule 11: Ban raw status-string comparisons & dict key lookups in domain rings."""
    rel_norm = rel.replace("\\", "/")
    if not rel_norm.startswith(_STATUS_BYPASS_RINGS) or rel_norm in _STATUS_BYPASS_EXEMPT:
        return []
    violations: List[str] = []
    tree = ast.parse(source, filename=rel)
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare):
            operands = [node.left, *node.comparators]
            for op in operands:
                if isinstance(op, ast.Constant) and isinstance(op.value, str) and op.value in _STATUS_ALL_LITERALS:
                    violations.append(f"{rel}:{node.lineno} (status string compare {op.value!r})")
        elif isinstance(node, ast.Subscript):
            sl = node.slice
            if isinstance(sl, ast.Constant) and isinstance(sl.value, str) and sl.value in _STATUS_KEY_LITERALS:
                violations.append(f"{rel}:{node.lineno} (status subscript [{sl.value!r}])")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in ("get", "setdefault", "pop") and node.args:
                arg0 = node.args[0]
                if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str) and arg0.value in _STATUS_KEY_LITERALS:
                    violations.append(f"{rel}:{node.lineno} (status .{node.func.attr}({arg0.value!r}))")
        elif isinstance(node, ast.Dict):
            for key in node.keys:
                if isinstance(key, ast.Constant) and isinstance(key.value, str) and key.value in _STATUS_KEY_LITERALS:
                    violations.append(f"{rel}:{node.lineno} (status dict literal key {key.value!r})")
    return violations


def scan_status_string_bypass(src_root: pathlib.Path) -> List[str]:
    """Rule 11: Enforce EpistemicStatus / bus helpers across math/, substrate/, and cognition/."""
    violations: List[str] = []
    for p in _iter_source_files(src_root):
        rel = _rel_path(p, src_root)
        violations.extend(scan_status_string_bypass_source(p.read_text(encoding="utf-8"), rel))
    return violations


def scan_untyped_edge_tuple_source(source: str, rel: str) -> List[str]:
    """Rule 12: Ban legacy 4-tuple edge annotations tuple[str, str, str, float]."""
    violations: List[str] = []
    tree = ast.parse(source, filename=rel)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Subscript):
            continue
        base = node.value
        base_name = base.id if isinstance(base, ast.Name) else (base.attr if isinstance(base, ast.Attribute) else "")
        if base_name not in ("tuple", "Tuple"):
            continue
        if isinstance(node.slice, ast.Tuple) and len(node.slice.elts) == 4:
            elems = tuple(ast.unparse(el).strip() for el in node.slice.elts)
            if elems == ("str", "str", "str", "float"):
                violations.append(f"{rel}:{node.lineno} (untyped 4-tuple edge annotation)")
    return violations


def scan_untyped_edge_tuple(src_root: pathlib.Path) -> List[str]:
    """Rule 12: Enforce CausalEdge / pa.Table instead of tuple[str, str, str, float] in src/."""
    violations: List[str] = []
    for p in _iter_source_files(src_root):
        rel = _rel_path(p, src_root)
        violations.extend(scan_untyped_edge_tuple_source(p.read_text(encoding="utf-8"), rel))
    return violations


def _extract_dunder_all(tree: ast.Module) -> List[str]:
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets
        ):
            val = ast.literal_eval(node.value)
            if isinstance(val, (list, tuple)):
                return [str(x) for x in val]
    return []


def _collect_referenced_identifiers(tree: ast.AST) -> set[str]:
    refs: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            refs.add(node.id)
        elif isinstance(node, ast.Attribute):
            refs.add(node.attr)
        elif isinstance(node, ast.alias):
            refs.add(node.name)
    return refs


def scan_dead_bus_symbols(src_root: pathlib.Path) -> List[str]:
    """Rule 16: Ban exported symbols in spec/bus.py and substrate/arrow_causal.py with 0 src/ usages."""
    src_files = _iter_source_files(src_root)
    refs_by_rel: Dict[str, set[str]] = {}
    parsed_by_rel: Dict[str, ast.Module] = {}
    for p in src_files:
        rel = _rel_path(p, src_root).replace("\\", "/")
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        parsed_by_rel[rel] = tree
        refs_by_rel[rel] = _collect_referenced_identifiers(tree)

    violations: List[str] = []
    for mod_rel in _BUS_EXPORT_MODULES:
        tree = parsed_by_rel.get(mod_rel)
        if tree is None:
            continue
        exports = _extract_dunder_all(tree)
        external_refs: set[str] = set()
        for other_rel, other_refs in refs_by_rel.items():
            if other_rel != mod_rel:
                external_refs |= other_refs
        for sym in exports:
            if sym not in external_refs:
                violations.append(f"{mod_rel}:1 (dead bus export {sym} has 0 usages in src/)")
    return violations


_PINGPONG_METHOD_ATTRS: frozenset[str] = frozenset({"tolist", "to_pylist", "model_dump", "to_dict"})


def scan_hot_path_pingpong_source(source: str, rel: str) -> List[str]:
    """Rule 13: Ban non-boundary .tolist()/.to_pylist()/.model_dump()/.to_dict()/asdict() in math/substrate/cognition."""
    rel_norm = rel.replace("\\", "/")
    if not rel_norm.startswith(_STATUS_BYPASS_RINGS):
        return []
    lines = source.splitlines()
    violations: List[str] = []
    tree = ast.parse(source, filename=rel)

    def _visit(node: ast.AST, cur_fn: str | None) -> None:
        next_fn = node.name if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) else cur_fn
        if isinstance(node, ast.Call) and next_fn not in ("to_dict", "model_dump"):
            ln = getattr(node, "lineno", 1)
            line_txt = lines[ln - 1] if 0 < ln <= len(lines) else ""
            if "# Boundary serialize:" not in line_txt:
                func = node.func
                hit: str | None = None
                if isinstance(func, ast.Attribute) and func.attr in _PINGPONG_METHOD_ATTRS:
                    hit = f".{func.attr}()"
                elif (isinstance(func, ast.Name) and func.id == "asdict") or (
                    isinstance(func, ast.Attribute) and func.attr == "asdict"
                ):
                    hit = "asdict()"
                if hit is not None:
                    violations.append(f"{rel}:{ln} ({hit} ping-pong in {next_fn or '<module>'})")
        for child in ast.iter_child_nodes(node):
            _visit(child, next_fn)

    _visit(tree, None)
    return violations


def scan_hot_path_pingpong(src_root: pathlib.Path) -> List[str]:
    """Rule 13: Enforce zero-copy arrays/structs across math/, substrate/, and cognition/."""
    violations: List[str] = []
    for p in _iter_source_files(src_root):
        rel = _rel_path(p, src_root)
        violations.extend(scan_hot_path_pingpong_source(p.read_text(encoding="utf-8"), rel))
    return violations


def scan_raw_vector_truncation_source(source: str, rel: str) -> List[str]:
    """Rule 14: Ban raw [:32] / [:64] truncations instead of Stiefel projection in domain rings."""
    rel_norm = rel.replace("\\", "/")
    if not rel_norm.startswith(_STATUS_BYPASS_RINGS):
        return []
    lines = source.splitlines()
    violations: List[str] = []
    tree = ast.parse(source, filename=rel)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Subscript) or not isinstance(node.slice, ast.Slice):
            continue
        sl = node.slice
        if (
            sl.lower is None
            and sl.step is None
            and isinstance(sl.upper, ast.Constant)
            and sl.upper.value in (32, 64)
            and not isinstance(sl.upper.value, bool)
        ):
            if (
                isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Attribute)
                and node.value.func.attr == "hexdigest"
            ):
                continue
            ln = getattr(node, "lineno", 1)
            line_txt = lines[ln - 1] if 0 < ln <= len(lines) else ""
            if "# Non-vector slice:" in line_txt:
                continue
            violations.append(f"{rel}:{ln} (raw [:{sl.upper.value}] slice without projection)")
    return violations


def scan_raw_vector_truncation(src_root: pathlib.Path) -> List[str]:
    """Rule 14: Enforce manifold projection instead of raw [:32]/[:64] truncation in math/substrate/cognition."""
    violations: List[str] = []
    for p in _iter_source_files(src_root):
        rel = _rel_path(p, src_root)
        violations.extend(scan_raw_vector_truncation_source(p.read_text(encoding="utf-8"), rel))
    return violations


_CONTRACT_RINGS: tuple[str, ...] = ("spec/bus.py", "math/", "substrate/", "cognition/")
_BOUNDARY_IO_MARKER: str = "# Boundary I/O:"
_WIRE_ADAPTER_NAMES: frozenset[str] = frozenset({"to_wire", "from_wire"})
_WIRE_ADAPTER_SUFFIXES: tuple[str, ...] = ("_to_wire", "_from_wire")


def _is_any_node(node: ast.AST) -> bool:
    return (isinstance(node, ast.Name) and node.id == "Any") or (
        isinstance(node, ast.Attribute) and node.attr == "Any"
    )


def _find_forbidden_contract_types(ann: ast.AST | None) -> list[str]:
    """Finds `dict[str, Any]` / `Dict[str, Any]` / `tuple[Any, ...]` / `Tuple[Any, ...]` inside an annotation AST."""
    if ann is None:
        return []
    hits: list[str] = []
    nodes_to_check: list[ast.AST] = [ann]
    while nodes_to_check:
        cur = nodes_to_check.pop()
        if isinstance(cur, ast.Constant) and isinstance(cur.value, str):
            try:
                nodes_to_check.append(ast.parse(cur.value, mode="eval").body)
            except SyntaxError:
                pass
            continue
        for sub in ast.walk(cur):
            if not isinstance(sub, ast.Subscript):
                continue
            base_id = (
                sub.value.id if isinstance(sub.value, ast.Name)
                else (sub.value.attr if isinstance(sub.value, ast.Attribute) else "")
            )
            if base_id in ("dict", "Dict", "Mapping", "MutableMapping") and isinstance(sub.slice, ast.Tuple):
                elts = sub.slice.elts
                if len(elts) == 2 and _is_any_node(elts[1]):
                    hits.append(ast.unparse(sub))
            elif base_id in ("tuple", "Tuple") and isinstance(sub.slice, ast.Tuple):
                elts = sub.slice.elts
                if len(elts) == 2 and _is_any_node(elts[0]) and isinstance(elts[1], ast.Constant) and elts[1].value is Ellipsis:
                    hits.append(ast.unparse(sub))
    return hits


def _iter_public_contract_funcs(tree: ast.Module) -> list[ast.FunctionDef | ast.AsyncFunctionDef]:
    out: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out.append(node)
        elif isinstance(node, ast.ClassDef):
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    out.append(child)
    return out


def scan_domain_dict_contract_source(source: str, rel: str) -> List[str]:
    """Rule 15: Ban `dict[str, Any]` and `tuple[Any, ...]` in public spec/bus, math, substrate, cognition APIs."""
    rel_norm = rel.replace("\\", "/")
    if rel_norm != "spec/bus.py" and not rel_norm.startswith(_CONTRACT_RINGS[1:]):
        return []
    lines = source.splitlines()
    tree = ast.parse(source, filename=rel)
    violations: List[str] = []
    for fn in _iter_public_contract_funcs(tree):
        if fn.name.startswith("_"):
            continue
        if fn.name in _WIRE_ADAPTER_NAMES or fn.name.endswith(_WIRE_ADAPTER_SUFFIXES):
            continue
        header_end = fn.body[0].lineno - 1 if fn.body else fn.lineno
        header_lo = max(1, fn.lineno - 1)
        header_hi = min(len(lines), max(fn.lineno, header_end))
        if any(_BOUNDARY_IO_MARKER in lines[idx - 1] for idx in range(header_lo, header_hi + 1)):
            continue
        anns: list[tuple[str, ast.AST | None]] = [
            (arg.arg, arg.annotation)
            for arg in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs)
        ]
        if fn.args.vararg is not None:
            anns.append((f"*{fn.args.vararg.arg}", fn.args.vararg.annotation))
        if fn.args.kwarg is not None:
            anns.append((f"**{fn.args.kwarg.arg}", fn.args.kwarg.annotation))
        anns.append(("return", fn.returns))
        bad: list[str] = []
        for slot, ann in anns:
            for h in _find_forbidden_contract_types(ann):
                bad.append(f"{slot}:{h}")
        if bad:
            violations.append(f"{rel}:{fn.lineno} ({fn.name}) loose contract [{', '.join(bad)}]")
    return violations


def scan_domain_dict_contract(src_root: pathlib.Path) -> List[str]:
    """Rule 15: Enforce typed bus contracts across spec/bus.py, math/, substrate/, cognition/."""
    violations: List[str] = []
    for p in _iter_source_files(src_root):
        rel = _rel_path(p, src_root)
        violations.extend(scan_domain_dict_contract_source(p.read_text(encoding="utf-8"), rel))
    return violations


def run_all_ast_purity_gates(src_root: pathlib.Path, sota_report: Dict[str, object] | None = None) -> Dict[str, List[str]]:
    """Runs all AST purity gates and returns `{rule_name: [violations]}`."""
    report = sota_report if sota_report is not None else collect_sota2028_report(src_root)
    return {
        "versioned_identifiers": scan_versioned_identifiers(src_root),
        "self_cls_attr_reflection": scan_self_cls_attr_reflection(src_root),
        "compat_legacy_names": scan_compat_legacy_modules_and_classes(src_root),
        "silent_exception_swallows": scan_silent_exception_swallows(src_root),
        "ghost_modules": scan_ghost_modules(src_root),
        "banned_legacy_aliases": scan_banned_legacy_aliases(src_root),
        "critical_debug_swallows": scan_critical_debug_swallows(src_root),
        "six_ring_dag": scan_six_ring_dag_architecture(src_root),
        "columnar_purity": scan_columnar_purity(src_root),
        "sota2028_columnar_enforcement": cast(List[str], report["hard"]),
        "status_string_bypass": scan_status_string_bypass(src_root),
        "untyped_edge_tuple": scan_untyped_edge_tuple(src_root),
        "hot_path_pingpong": scan_hot_path_pingpong(src_root),
        "raw_vector_truncation": scan_raw_vector_truncation(src_root),
        "domain_dict_contract": scan_domain_dict_contract(src_root),
        "dead_bus_symbol": scan_dead_bus_symbols(src_root),
    }


if __name__ == "__main__":
    import sys

    src_dir = pathlib.Path(__file__).resolve().parents[1] / "src" / "atlas_memory"
    sota = collect_sota2028_report(src_dir)
    for line in format_sota2028_residual(sota):
        print(line)
    results = run_all_ast_purity_gates(src_dir, sota_report=sota)
    failed = {k: v for k, v in results.items() if v}
    if failed:
        for rule, errs in failed.items():
            for err in errs:
                print(f"[{rule}] {err}")
        sys.exit(1)
    print(f"AST Purity PASS ({len(results)} rules, 0 violations)")
