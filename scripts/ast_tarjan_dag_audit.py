#!/usr/bin/env python3
"""AST + Tarjan SCC audit for the strict 6-Ring DAG of atlas_memory (V363-TARJAN).

Builds two directed graphs from 100% of src/atlas_memory/**/*.py:
  * MODULE graph: edges from top-level imports, function/class-body (lazy) imports,
    TYPE_CHECKING imports and dynamic importlib/__import__ sites (flagged).
  * SYMBOL graph: nodes are qualified defs (module::Class[.method] / module::func);
    edges are name/attribute references resolved to local defs or imported symbols.

Tarjan SCC (iterative) runs on both graphs; condensation is topologically ordered.
Ring order (low -> high): spec(0) -> math(1) -> substrate(2) -> cognition(3) ->
telemetry(4) -> runtime(5). Any edge to a HIGHER ring is a P0 violation.
Exit 0 iff no non-trivial SCC (|SCC|>1), no ring violations, no dynamic imports.

W2-C dynamic-field metrics (whole-package counters, enforced by
tests/test_ast_tarjan_dag_invariants.py, not by the exit code):

- getattr_self_count: Call(getattr) whose args[0] is Name 'self' OR an
  Attribute chain rooted at Name 'self' (receiver derived from self, e.g.
  getattr(self.engine, "kv", None)). Must match rg -o "getattr\\(self" over
  src/ one-to-one; target 0.
- setattr_self_count: Call(setattr) with the same receiver rule (dynamic
  hydration of self fields); target 0.
- dataclass_no_slots: @dataclass classes without slots=True (decorator kwarg
  or __slots__ class attribute); target 0.
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
from collections import defaultdict
from pathlib import Path

RING_ORDER = {
    "spec": 0,
    "math": 1,
    "substrate": 2,
    "cognition": 3,
    "telemetry": 4,
    "runtime": 5,
}
PKG = "atlas_memory"


def module_name(path: Path, root: Path) -> str:
    rel = path.relative_to(root.parent)
    parts = list(rel.with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def canon(mod: str) -> str:
    return mod if not mod.endswith(".__init__") else mod[: -len(".__init__")]


def ring_of(mod: str) -> int | None:
    parts = mod.split(".")
    if len(parts) < 2 or parts[0] != PKG:
        return None
    return RING_ORDER.get(parts[1])


def resolve_relative(name: str, current: str, level: int, is_module_pkg: bool) -> str:
    base = current.split(".")
    if not is_module_pkg:
        base = base[:-1]
    if level > 0:
        base = base[: len(base) - level] if level <= len(base) else [PKG]
    return canon(".".join(base + ([name] if name else [])))


def tarjan_scc(graph: dict[str, set[str]]) -> list[list[str]]:
    index: dict[str, int] = {}
    low: dict[str, int] = {}
    on_stack: dict[str, bool] = {}
    stack: list[str] = []
    out: list[list[str]] = []
    counter = [0]

    for start in list(graph):
        if start in index:
            continue
        work: list[tuple[str, iter]] = [(start, iter(sorted(graph.get(start, ()))))]
        index[start] = low[start] = counter[0]
        counter[0] += 1
        stack.append(start)
        on_stack[start] = True
        while work:
            node, it = work[-1]
            advanced = False
            for nxt in it:
                if nxt not in graph:
                    graph[nxt] = set()
                if nxt not in index:
                    index[nxt] = low[nxt] = counter[0]
                    counter[0] += 1
                    stack.append(nxt)
                    on_stack[nxt] = True
                    work.append((nxt, iter(sorted(graph.get(nxt, ())))))
                    advanced = True
                    break
                elif on_stack.get(nxt):
                    low[node] = min(low[node], index[nxt])
            if advanced:
                continue
            work.pop()
            if work:
                parent = work[-1][0]
                low[parent] = min(low[parent], low[node])
            if low[node] == index[node]:
                comp: list[str] = []
                while True:
                    w = stack.pop()
                    on_stack[w] = False
                    comp.append(w)
                    if w == node:
                        break
                out.append(sorted(comp))
    return out


def topo_condensation(sccs: list[list[str]], edges: set[tuple[str, str]], cid: dict[str, int]) -> list[int]:
    indeg = {i: 0 for i in range(len(sccs))}
    cadj: dict[int, set[int]] = defaultdict(set)
    for s, t in edges:
        a, b = cid[s], cid[t]
        if a != b and b not in cadj[a]:
            cadj[a].add(b)
            indeg[b] += 1
    order: list[int] = []
    ready = [n for n, d in indeg.items() if d == 0]
    while ready:
        n = min(ready)
        ready.remove(n)
        order.append(n)
        for m in sorted(cadj.get(n, ())):
            indeg[m] -= 1
            if indeg[m] == 0:
                ready.append(m)
    return order


class ModuleVisitor(ast.NodeVisitor):
    def __init__(self, modname: str) -> None:
        self.mod = modname
        self.edges: list[tuple[str, str, str]] = []  # (dst, origin_tag, detail)
        self.dynamic: list[str] = []
        self._fn_depth = 0
        self.top_defs: dict[str, str] = {}  # local name -> "Class" | "Class.method" | "func"

    def _add(self, dst: str, tag: str, node: ast.AST) -> None:
        self.edges.append((canon(dst), tag, f"L{getattr(node, 'lineno', 0)}"))

    def visit_Import(self, node: ast.Import) -> None:
        tag = "top" if self._fn_depth == 0 else "lazy"
        for a in node.names:
            self._add(a.name, tag, node)
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        tag = "top" if self._fn_depth == 0 else "lazy"
        if any(
            isinstance(p, ast.With) or isinstance(p, ast.If) for p in ()
        ):
            tag = tag
        if getattr(node, "_type_checking", False):
            tag = "type_checking"
        if node.level and node.level > 0:
            dst = resolve_relative(node.module or "", self.mod, node.level, False)
        else:
            dst = canon(node.module or "")
        self._add(dst, tag, node)
        self.generic_visit(node)

    def _dyn_target(self, node: ast.Call) -> tuple[str | None, bool]:
        fn = node.func
        fname = ""
        if isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name):
            fname = f"{fn.value.id}.{fn.attr}"
        elif isinstance(fn, ast.Name):
            fname = fn.id
        if fname in ("__import__",) or fname.endswith(".import_module"):
            if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                return node.args[0].value, False
            return "<dynamic-nonliteral>", True
        return None, False

    def visit_Call(self, node: ast.Call) -> None:
        tgt, suspicious = self._dyn_target(node)
        if tgt is not None:
            if suspicious:
                self.dynamic.append(f"{self.mod} non-literal at L{node.lineno}")
            else:
                self._add(tgt, "dynamic", node)
                self.dynamic.append(f"{self.mod} literal importlib L{node.lineno}")
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self._fn_depth += 1
        self.generic_visit(node)
        self._fn_depth -= 1

    visit_AsyncFunctionDef = visit_FunctionDef


def mark_type_checking(tree: ast.Module) -> None:
    for node in ast.walk(tree):
        if isinstance(node, ast.If):
            t = node.test
            is_tc = (isinstance(t, ast.Name) and t.id == "TYPE_CHECKING") or (
                isinstance(t, ast.Attribute) and t.attr == "TYPE_CHECKING"
            )
            if is_tc:
                for sub in ast.walk(node):
                    if isinstance(sub, ast.ImportFrom):
                        sub._type_checking = True


def scan(root: Path) -> dict:
    mod_edges: dict[str, set[str]] = {}
    edge_tags: dict[tuple[str, str], set[str]] = defaultdict(set)
    edge_detail: dict[tuple[str, str], list[str]] = defaultdict(list)
    dynamic: list[str] = []
    files: dict[str, int] = {}
    for py in sorted(root.rglob("*.py")):
        mod = module_name(py, root)
        try:
            tree = ast.parse(py.read_text(encoding="utf-8"))
        except SyntaxError as exc:
            dynamic.append(f"{mod} SYNTAX-ERROR {exc}")
            continue
        files[mod] = len(py.read_text(encoding="utf-8").splitlines())
        mark_type_checking(tree)
        v = ModuleVisitor(mod)
        v.visit(tree)
        mod_edges.setdefault(mod, set())
        for dst, tag, detail in v.edges:
            if dst == mod or not dst.startswith(PKG):
                continue
            mod_edges[mod].add(dst)
            mod_edges.setdefault(dst, set())
            edge_tags[(mod, dst)].add(tag)
            edge_detail[(mod, dst)].append(f"{py.relative_to(root.parent)}:{detail}:{tag}")
        dynamic.extend(v.dynamic)
    return {"files": files, "mod_edges": mod_edges, "edge_tags": {f"{a}|{b}": sorted(t) for (a, b), t in edge_tags.items()}, "edge_detail": {f"{a}|{b}": d for (a, b), d in edge_detail.items()}, "dynamic": dynamic}


def symbol_graph(root: Path) -> dict[str, set[str]]:
    """Nodes: module::Class, module::Class.method, module::func. Edges: resolved references."""
    graph: dict[str, set[str]] = {}
    for py in sorted(root.rglob("*.py")):
        mod = module_name(py, root)
        try:
            tree = ast.parse(py.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        imports: dict[str, str] = {}
        local_defs: dict[str, str] = {}
        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                for a in node.names:
                    local = a.asname or a.name.split(".")[0]
                    if isinstance(node, ast.ImportFrom) and node.module:
                        base = resolve_relative(node.module, mod, node.level or 0, False) if node.level else canon(node.module)
                        imports[local] = base if a.asname else (f"{base}.{a.name}" if "." not in a.name else base)
                    else:
                        imports[local] = a.name
            elif isinstance(node, ast.ClassDef):
                local_defs[node.name] = f"{mod}::{node.name}"
                for sub in node.body:
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        local_defs[sub.name] = f"{mod}::{node.name}.{sub.name}"
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                local_defs[node.name] = f"{mod}::{node.name}"
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            owner = local_defs.get(fn.name, f"{mod}::{fn.name}")
            graph.setdefault(owner, set())
            for ref in ast.walk(fn):
                if isinstance(ref, ast.Name) and isinstance(ref.ctx, ast.Load):
                    if ref.id in local_defs and local_defs[ref.id] != owner:
                        graph[owner].add(local_defs[ref.id])
                    elif ref.id in imports:
                        graph[owner].add(imports[ref.id])
                elif isinstance(ref, ast.Attribute):
                    chain: list[str] = []
                    cur: ast.expr = ref
                    while isinstance(cur, ast.Attribute):
                        chain.append(cur.attr)
                        cur = cur.value
                    if isinstance(cur, ast.Name):
                        root_name = cur.id
                        if root_name in imports:
                            q = imports[root_name]
                            graph[owner].add(f"{q}.{'.'.join(reversed(chain))}" if chain else q)
                        elif root_name in local_defs and local_defs[root_name] != owner:
                            graph[owner].add(local_defs[root_name])
    return graph


def _receiver_chains_to_self(node: ast.expr) -> bool:
    """True iff the expression is Name('self') or an Attribute chain rooted at Name('self')."""
    while isinstance(node, ast.Attribute):
        node = node.value
    return isinstance(node, ast.Name) and node.id == "self"


def dynamic_field_metrics(root: Path) -> dict:
    """W2-C dynamic-reflection counters over the whole package (target: all zero).

    - getattr_self_count: every Call(getattr) whose args[0] is Name 'self' or an
      Attribute chain rooted at Name 'self' (receiver derived from self), e.g.
      getattr(self.engine, "kv", None). Calibrated 1:1 against
      rg -o "getattr\\(self" over src/.
    - setattr_self_count: same receiver rule for Call(setattr) — dynamic
      hydration/wipe of self fields is banned; explicit assignments only.
    - dataclass_no_slots: @dataclass classes lacking slots=True (decorator kwarg)
      and lacking a __slots__ class attribute.
    Per-file breakdowns are reported alongside each counter for triage.
    """
    getattr_self = 0
    setattr_self = 0
    dataclass_no_slots = 0
    getattr_files: dict[str, int] = {}
    setattr_files: dict[str, int] = {}
    no_slots_files: dict[str, int] = {}
    for py in sorted(root.rglob("*.py")):
        try:
            tree = ast.parse(py.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        rel = str(py.relative_to(root.parent))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.args:
                if node.func.id == "getattr" and _receiver_chains_to_self(node.args[0]):
                    getattr_self += 1
                    getattr_files[rel] = getattr_files.get(rel, 0) + 1
                elif node.func.id == "setattr" and len(node.args) >= 2 and _receiver_chains_to_self(node.args[0]):
                    setattr_self += 1
                    setattr_files[rel] = setattr_files.get(rel, 0) + 1
            if isinstance(node, ast.ClassDef):
                is_dataclass = any(
                    (isinstance(d, ast.Name) and d.id == "dataclass")
                    or (isinstance(d, ast.Call) and isinstance(d.func, ast.Name) and d.func.id == "dataclass")
                    for d in node.decorator_list
                )
                if not is_dataclass:
                    continue
                slots_kwarg = any(
                    isinstance(d, ast.Call)
                    and any(kw.arg == "slots" and isinstance(kw.value, ast.Constant) and kw.value.value is True
                            for kw in d.keywords)
                    for d in node.decorator_list
                )
                slots_attr = any(
                    isinstance(stmt, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == "__slots__" for t in stmt.targets)
                    for stmt in node.body
                )
                if not (slots_kwarg or slots_attr):
                    dataclass_no_slots += 1
                    no_slots_files[rel] = no_slots_files.get(rel, 0) + 1
    return {
        "getattr_self_count": getattr_self,
        "setattr_self_count": setattr_self,
        "dataclass_no_slots": dataclass_no_slots,
        "getattr_self_files": getattr_files,
        "setattr_self_files": setattr_files,
        "dataclass_no_slots_files": no_slots_files,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=None)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    here = Path(args.root) if args.root else Path(__file__).resolve().parent.parent / "src" / PKG
    if not here.is_dir():
        print(f"root not found: {here}", file=sys.stderr)
        return 2
    data = scan(here)
    mod_edges: dict[str, set[str]] = data["mod_edges"]
    edge_tags = {}
    for k, v in data["edge_tags"].items():
        a, b = k.split("|")
        edge_tags[(a, b)] = v
    sccs = tarjan_scc(mod_edges)
    big = [c for c in sccs if len(c) > 1]
    flat_edges = {(a, b) for a, s in mod_edges.items() for b in s}
    cid = {m: i for i, c in enumerate(sccs) for m in c}
    order = topo_condensation(sccs, flat_edges, cid)
    violations = []
    facade: list[str] = []
    for (a, b), tags in sorted(edge_tags.items()):
        if a == PKG:  # package facade (__init__): assembly point, not a ring
            facade.append(f"{a}->{b}")
            continue
        ra, rb = ring_of(a), ring_of(b)
        if ra is None or rb is None:
            violations.append({"edge": f"{a}->{b}", "kind": "unknown-ring", "tags": tags})
        elif rb > ra:
            violations.append({"edge": f"{a}->{b}", "kind": "ring-back-edge", "rings": f"{ra}->{rb}", "tags": tags,
                               "sites": data["edge_detail"][f"{a}|{b}"][:4]})
    lazy = [f"{a}->{b}" for (a, b), t in edge_tags.items() if "lazy" in t]
    sym_graph = symbol_graph(here)
    sym_sccs = [c for c in tarjan_scc(sym_graph) if len(c) > 1]
    report = {
        "modules_scanned": len(data["files"]),
        "scc_total": len(sccs),
        "scc_nontrivial": big,
        "condensation_topo": [[sccs[i][0]] + (["... +%d" % (len(sccs[i]) - 1)] if len(sccs[i]) > 1 else []) for i in order],
        "condensation_order_n": len(order),
        "ring_violations": violations,
        "facade_edges": facade,
        "lazy_import_edges": sorted(lazy),
        "dynamic_imports": sorted(set(data["dynamic"])),
        "symbol_scc_nontrivial": sym_sccs[:20],
        "symbol_scc_count": len(sym_sccs),
        "max_file_locs": sorted(((v, k) for k, v in data["files"].items()), reverse=True)[:8],
        **dynamic_field_metrics(here),
    }
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    print(json.dumps(report, indent=1, default=str))
    ok = not big and not violations and not data["dynamic"]
    print(f"VERDICT: {'PASS' if ok else 'FAIL'} (nontrivial SCC={len(big)}, ring violations={len(violations)}, dynamic sites={len(set(data['dynamic']))})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
