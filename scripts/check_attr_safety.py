"""Deterministic cross-file AST static attribute-safety checker for src/atlas_memory.

Detects reads/calls (`obj.attr`) on resolved internal subsystem classes where
``attr`` is not defined on the class, its base classes, or known runtime bases.
"""

from __future__ import annotations

import ast
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src" / "atlas_memory"

_LOGGING_HANDLER_ATTRS: set[str] = {
    "baseFilename",
    "delay",
    "encoding",
    "errors",
    "filters",
    "formatter",
    "level",
    "lock",
    "mode",
    "name",
    "stream",
    "terminator",
    "_open",
    "acquire",
    "addFilter",
    "close",
    "createLock",
    "emit",
    "filter",
    "flush",
    "format",
    "get_name",
    "handle",
    "handleError",
    "release",
    "removeFilter",
    "setFormatter",
    "setLevel",
    "setStream",
    "set_name",
}

_ENUM_EXTRA_ATTRS: set[str] = {
    "name",
    "value",
    "_value2member_map_",
    "_member_names_",
    "_member_map_",
    "_name_",
    "_value_",
}

_STR_ATTRS: set[str] = {
    "capitalize",
    "casefold",
    "center",
    "count",
    "encode",
    "endswith",
    "expandtabs",
    "find",
    "format",
    "format_map",
    "index",
    "isalnum",
    "isalpha",
    "isascii",
    "isdecimal",
    "isdigit",
    "isidentifier",
    "islower",
    "isnumeric",
    "isprintable",
    "isspace",
    "istitle",
    "isupper",
    "join",
    "ljust",
    "lower",
    "lstrip",
    "maketrans",
    "partition",
    "removeprefix",
    "removesuffix",
    "replace",
    "rfind",
    "rindex",
    "rjust",
    "rpartition",
    "rsplit",
    "rstrip",
    "split",
    "splitlines",
    "startswith",
    "strip",
    "swapcase",
    "title",
    "translate",
    "upper",
    "zfill",
}

KNOWN_EXTERNAL_BASE_ATTRS: dict[str, set[str]] = {
    "BaseModel": {
        "model_config",
        "model_copy",
        "model_dump",
        "model_dump_json",
        "model_extra",
        "model_fields",
        "model_fields_set",
        "model_json_schema",
        "model_parametrized_name",
        "model_post_init",
        "model_rebuild",
        "model_validate",
        "model_validate_json",
        "model_validate_strings",
        "copy",
        "dict",
        "json",
        "schema",
        "schema_json",
        "update_forward_refs",
    },
    "Struct": {
        "__struct_config__",
        "__struct_defaults__",
        "__struct_encode_fields__",
        "__struct_fields__",
    },
    "Enum": _ENUM_EXTRA_ATTRS,
    "IntEnum": _ENUM_EXTRA_ATTRS | {"bit_length", "to_bytes", "from_bytes"},
    "StrEnum": _ENUM_EXTRA_ATTRS | _STR_ATTRS,
    "str": _STR_ATTRS,
    "Exception": {"args", "with_traceback", "add_note"},
    "BaseException": {"args", "with_traceback", "add_note"},
    "dict": {"clear", "copy", "fromkeys", "get", "items", "keys", "pop", "popitem", "setdefault", "update", "values"},
    "Mapping": {"get", "items", "keys", "values"},
    "list": {"append", "clear", "copy", "count", "extend", "index", "insert", "pop", "remove", "reverse", "sort"},
    "set": {"add", "clear", "copy", "difference", "discard", "intersection", "issubset", "issuperset", "pop", "remove", "union", "update"},
    "Thread": {"start", "join", "run", "is_alive", "name", "ident", "native_id", "daemon"},
    "Process": {"start", "join", "run", "is_alive", "terminate", "kill", "close", "pid", "exitcode"},
    "OrderedDict": {"clear", "copy", "fromkeys", "get", "items", "keys", "move_to_end", "pop", "popitem", "setdefault", "update", "values"},
    "Handler": _LOGGING_HANDLER_ATTRS,
    "StreamHandler": _LOGGING_HANDLER_ATTRS,
    "FileHandler": _LOGGING_HANDLER_ATTRS,
    "WatchedFileHandler": _LOGGING_HANDLER_ATTRS,
}

CANONICAL_NAME_CLASSES: dict[str, str] = {
    "engine": "HybridMemoryEngine",
    "daemon": "AtlasDaemon",
    "orchestrator": "MemoryOrchestrator",
    "write_path": "EpistemicWritePath",
    "read_pipeline": "ReadPipeline",
    "shadow_worker": "OmniRouteShadowWorker",
    "conflict_arbiter": "ConflictArbiter",
    "kv": "VerifiedKVStore",
    "kv_store": "VerifiedKVStore",
    "vector": "USearchVectorStore",
    "vec_store": "USearchVectorStore",
    "vector_store": "USearchVectorStore",
    "graph": "LadybugGraphStore",
    "graph_store": "LadybugGraphStore",
}


@dataclass(slots=True)
class ClassInfo:
    """Indexed class metadata from Pass 1."""

    key: str
    name: str
    rel: str
    module: str
    lineno: int
    bases: list[str] = field(default_factory=list)
    own_attrs: set[str] = field(default_factory=set)
    field_type_exprs: dict[str, list[ast.expr]] = field(default_factory=dict)
    method_return_exprs: dict[str, list[ast.expr]] = field(default_factory=dict)
    has_dynamic_getattr: bool = False
    is_protocol: bool = False


@dataclass(frozen=True, slots=True)
class AttrViolation:
    """Single static missing-attribute violation."""

    rel: str
    lineno: int
    class_name: str
    missing_attr: str
    expr: str

    def format_line(self) -> str:
        return f"{self.rel}:{self.lineno} | {self.class_name} | {self.missing_attr} ({self.expr})"


def _module_name_for_path(path: Path, root: Path) -> str:
    try:
        rel = path.relative_to(root)
    except ValueError:
        return path.stem
    parts = list(rel.with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(["atlas_memory", *parts]) if parts else "atlas_memory"


def _extract_name(node: ast.AST | None) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Subscript):
        return _extract_name(node.value)
    return None


def _extract_attr_chain(node: ast.AST) -> str:
    try:
        return ast.unparse(node)
    except Exception:
        return "<expr>"


def _unpack_target_names(target: ast.AST, attr_set: set[str], owner_names: set[str]) -> None:
    """Collect `self.x` / `cls.x` assignment targets including tuple/list unpacking."""
    if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name) and target.value.id in owner_names:
        attr_set.add(target.attr)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            _unpack_target_names(elt, attr_set, owner_names)
    elif isinstance(target, ast.Starred):
        _unpack_target_names(target.value, attr_set, owner_names)


def _extract_slots(value: ast.AST) -> set[str]:
    names: set[str] = set()
    if isinstance(value, ast.Constant) and isinstance(value.value, str):
        names.add(value.value)
    elif isinstance(value, (ast.Tuple, ast.List, ast.Set)):
        for elt in value.elts:
            if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                names.add(elt.value)
    return names


def _resolve_annotation_names(ann: ast.AST | None) -> list[str]:
    """Extract candidate class names from a type annotation AST."""
    if ann is None:
        return []
    if isinstance(ann, ast.Constant):
        if isinstance(ann.value, str):
            try:
                parsed = ast.parse(ann.value, mode="eval").body
            except SyntaxError:
                return []
            return _resolve_annotation_names(parsed)
        return []
    if isinstance(ann, ast.Name):
        if ann.id in {"Any", "object", "None", "Self"}:
            return []
        return [ann.id]
    if isinstance(ann, ast.Attribute):
        return [ann.attr]
    if isinstance(ann, ast.BinOp) and isinstance(ann.op, ast.BitOr):
        return _resolve_annotation_names(ann.left) + _resolve_annotation_names(ann.right)
    if isinstance(ann, ast.Subscript):
        base = _extract_name(ann.value)
        if base in {"Optional", "Union", "Annotated", "ClassVar", "Final"}:
            if isinstance(ann.slice, ast.Tuple):
                out: list[str] = []
                for idx, elt in enumerate(ann.slice.elts):
                    if base == "Annotated" and idx > 0:
                        continue
                    out.extend(_resolve_annotation_names(elt))
                return out
            return _resolve_annotation_names(ann.slice)
        return []
    return []


def _parse_imports(tree: ast.Module, module: str) -> dict[str, str]:
    """Map local imported symbol name -> best-effort target module path or class name."""
    imports: dict[str, str] = {}
    mod_parts = module.split(".")
    for stmt in tree.body:
        if isinstance(stmt, ast.ImportFrom):
            base_mod = stmt.module or ""
            if stmt.level > 0:
                prefix = mod_parts[: max(0, len(mod_parts) - stmt.level + 1)]
                full_mod = ".".join([*prefix, base_mod]) if base_mod else ".".join(prefix)
            else:
                full_mod = base_mod
            for alias in stmt.names:
                local = alias.asname or alias.name
                imports[local] = f"{full_mod}.{alias.name}" if full_mod else alias.name
        elif isinstance(stmt, ast.Import):
            for alias in stmt.names:
                local = alias.asname or alias.name.split(".")[0]
                imports[local] = alias.name
    return imports


class _MethodSelfScanner(ast.NodeVisitor):
    """Collect `self.x` / `cls.x` writes and attribute type clues inside a class."""

    def __init__(self, info: ClassInfo) -> None:
        self.info = info
        self.owner_names = {"self", "cls"}

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        return

    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            _unpack_target_names(target, self.info.own_attrs, self.owner_names)
            if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name) and target.value.id == "self":
                self.info.field_type_exprs.setdefault(target.attr, []).append(node.value)
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        _unpack_target_names(node.target, self.info.own_attrs, self.owner_names)
        if isinstance(node.target, ast.Attribute) and isinstance(node.target.value, ast.Name) and node.target.value.id == "self":
            self.info.field_type_exprs.setdefault(node.target.attr, []).append(node.annotation)
            if node.value is not None:
                self.info.field_type_exprs[node.target.attr].append(node.value)
        self.generic_visit(node)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        _unpack_target_names(node.target, self.info.own_attrs, self.owner_names)
        self.generic_visit(node)

    def visit_For(self, node: ast.For) -> None:
        _unpack_target_names(node.target, self.info.own_attrs, self.owner_names)
        self.generic_visit(node)

    def visit_AsyncFor(self, node: ast.AsyncFor) -> None:
        _unpack_target_names(node.target, self.info.own_attrs, self.owner_names)
        self.generic_visit(node)

    def visit_With(self, node: ast.With) -> None:
        for item in node.items:
            if item.optional_vars is not None:
                _unpack_target_names(item.optional_vars, self.info.own_attrs, self.owner_names)
        self.generic_visit(node)

    def visit_AsyncWith(self, node: ast.AsyncWith) -> None:
        for item in node.items:
            if item.optional_vars is not None:
                _unpack_target_names(item.optional_vars, self.info.own_attrs, self.owner_names)
        self.generic_visit(node)

    def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
        _unpack_target_names(node.target, self.info.own_attrs, self.owner_names)
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        if (
            isinstance(node.func, ast.Name)
            and node.func.id == "setattr"
            and len(node.args) >= 2
            and isinstance(node.args[0], ast.Name)
            and node.args[0].id in self.owner_names
            and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, str)
        ):
            self.info.own_attrs.add(node.args[1].value)
        self.generic_visit(node)


def _index_class(node: ast.ClassDef, rel: str, module: str) -> ClassInfo:
    key = f"{module}.{node.name}"
    bases = [b for b in (_extract_name(base) for base in node.bases) if b]
    info = ClassInfo(
        key=key,
        name=node.name,
        rel=rel,
        module=module,
        lineno=node.lineno,
        bases=bases,
        is_protocol=("Protocol" in bases),
    )

    for stmt in node.body:
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            info.own_attrs.add(stmt.target.id)
            info.field_type_exprs.setdefault(stmt.target.id, []).append(stmt.annotation)
            if stmt.value is not None:
                info.field_type_exprs[stmt.target.id].append(stmt.value)
        elif isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name):
                    if target.id == "__slots__":
                        info.own_attrs.update(_extract_slots(stmt.value))
                    else:
                        info.own_attrs.add(target.id)
                        info.field_type_exprs.setdefault(target.id, []).append(stmt.value)
        elif isinstance(stmt, ast.ClassDef):
            info.own_attrs.add(stmt.name)
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            info.own_attrs.add(stmt.name)
            if stmt.name in {"__getattr__", "__getattribute__"}:
                info.has_dynamic_getattr = True
            if stmt.returns is not None:
                info.method_return_exprs.setdefault(stmt.name, []).append(stmt.returns)
            if stmt.name == "__init__":
                param_anns: dict[str, ast.expr] = {}
                for arg in [*stmt.args.posonlyargs, *stmt.args.args, *stmt.args.kwonlyargs]:
                    if arg.arg != "self" and arg.annotation is not None:
                        param_anns[arg.arg] = arg.annotation
                for sub in ast.walk(stmt):
                    if isinstance(sub, ast.Assign):
                        for tgt in sub.targets:
                            if (
                                isinstance(tgt, ast.Attribute)
                                and isinstance(tgt.value, ast.Name)
                                and tgt.value.id == "self"
                                and isinstance(sub.value, ast.Name)
                                and sub.value.id in param_anns
                            ):
                                info.field_type_exprs.setdefault(tgt.attr, []).append(param_anns[sub.value.id])
            scanner = _MethodSelfScanner(info)
            scanner.visit(stmt)
    return info


@dataclass(slots=True)
class IndexDB:
    """Global symbol, function return, and class attribute index."""

    classes_by_key: dict[str, ClassInfo] = field(default_factory=dict)
    classes_by_name: dict[str, list[ClassInfo]] = field(default_factory=lambda: defaultdict(list))
    module_imports: dict[str, dict[str, str]] = field(default_factory=dict)
    func_returns_by_key: dict[str, tuple[str, ast.expr]] = field(default_factory=dict)
    parsed_files: list[tuple[str, str, ast.Module]] = field(default_factory=list)
    _resolved_attrs_cache: dict[str, set[str]] = field(default_factory=dict)
    _resolved_dynamic_cache: dict[str, bool] = field(default_factory=dict)

    def resolve_class_candidates(self, name: str, current_module: str | None = None) -> list[ClassInfo]:
        if current_module is not None:
            imp = self.module_imports.get(current_module, {})
            if name in imp:
                fqn = imp[name]
                if fqn in self.classes_by_key:
                    return [self.classes_by_key[fqn]]
            local_key = f"{current_module}.{name}"
            if local_key in self.classes_by_key:
                return [self.classes_by_key[local_key]]
        return list(self.classes_by_name.get(name, []))

    def has_dynamic_getattr(self, info: ClassInfo, seen: set[str] | None = None) -> bool:
        if info.key in self._resolved_dynamic_cache:
            return self._resolved_dynamic_cache[info.key]
        if seen is None:
            seen = set()
        if info.key in seen:
            return False
        seen.add(info.key)
        if info.has_dynamic_getattr:
            self._resolved_dynamic_cache[info.key] = True
            return True
        for base_name in info.bases:
            for base_info in self.resolve_class_candidates(base_name, info.module):
                if self.has_dynamic_getattr(base_info, seen):
                    self._resolved_dynamic_cache[info.key] = True
                    return True
        self._resolved_dynamic_cache[info.key] = False
        return False

    def all_attrs(self, info: ClassInfo, seen: set[str] | None = None) -> set[str]:
        if info.key in self._resolved_attrs_cache:
            return self._resolved_attrs_cache[info.key]
        if seen is None:
            seen = set()
        if info.key in seen:
            return set()
        seen.add(info.key)
        attrs = set(info.own_attrs)
        for base_name in info.bases:
            if base_name in KNOWN_EXTERNAL_BASE_ATTRS:
                attrs.update(KNOWN_EXTERNAL_BASE_ATTRS[base_name])
            for base_info in self.resolve_class_candidates(base_name, info.module):
                attrs.update(self.all_attrs(base_info, seen))
        self._resolved_attrs_cache[info.key] = attrs
        return attrs


def _hasattr_guards_in_expr(test: ast.AST) -> set[tuple[str, str]]:
    """Extract `(recv_unparsed, attr_name)` guaranteed by positive `hasattr` checks."""
    guards: set[tuple[str, str]] = set()
    if isinstance(test, ast.Call):
        if (
            isinstance(test.func, ast.Name)
            and test.func.id in {"hasattr", "getattr"}
            and len(test.args) >= 2
            and isinstance(test.args[1], ast.Constant)
            and isinstance(test.args[1].value, str)
        ):
            guards.add((_extract_attr_chain(test.args[0]), test.args[1].value))
        elif (
            isinstance(test.func, ast.Name)
            and test.func.id == "callable"
            and len(test.args) == 1
            and isinstance(test.args[0], ast.Call)
        ):
            guards.update(_hasattr_guards_in_expr(test.args[0]))
    elif isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
        for val in test.values:
            guards.update(_hasattr_guards_in_expr(val))
    elif isinstance(test, ast.Compare):
        guards.update(_hasattr_guards_in_expr(test.left))
    return guards


def _type_narrowings_in_expr(test: ast.AST) -> dict[str, list[str]]:
    """Extract positive type narrowings from `isinstance(x, T)` / `type(x).__name__ == 'T'`."""
    out: dict[str, list[str]] = defaultdict(list)

    def _collect_types(type_arg: ast.AST) -> list[str]:
        if isinstance(type_arg, ast.Name):
            return [type_arg.id]
        if isinstance(type_arg, ast.Attribute):
            return [type_arg.attr]
        if isinstance(type_arg, ast.Tuple):
            res: list[str] = []
            for elt in type_arg.elts:
                res.extend(_collect_types(elt))
            return res
        return []

    def _visit(node: ast.AST) -> None:
        if isinstance(node, ast.NamedExpr):
            _visit(node.value)
            if isinstance(node.target, ast.Name):
                # e.g. `if is_row := isinstance(state, dict):` -> track flag name too
                vals = _type_narrowings_in_expr(node.value)
                for k, v in vals.items():
                    out[k].extend(v)
                    out[f"__flag__:{node.target.id}"].append(k)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "isinstance" and len(node.args) >= 2:
            t_names = _collect_types(node.args[1])
            if t_names:
                out[_extract_attr_chain(node.args[0])].extend(t_names)
        elif isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], ast.Eq) and len(node.comparators) == 1:
            if (
                isinstance(node.left, ast.Attribute)
                and node.left.attr == "__name__"
                and isinstance(node.left.value, ast.Call)
                and isinstance(node.left.value.func, ast.Name)
                and node.left.value.func.id == "type"
                and len(node.left.value.args) == 1
                and isinstance(node.comparators[0], ast.Constant)
                and isinstance(node.comparators[0].value, str)
            ):
                out[_extract_attr_chain(node.left.value.args[0])].append(node.comparators[0].value)
        elif isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And):
            for val in node.values:
                _visit(val)

    _visit(test)
    return out


class _FunctionAttrChecker(ast.NodeVisitor):
    """Resolve variable/attribute types and verify `.attr` reads inside one scope."""

    def __init__(
        self,
        db: IndexDB,
        rel: str,
        module: str,
        current_class: ClassInfo | None,
        violations: list[AttrViolation],
    ) -> None:
        self.db = db
        self.rel = rel
        self.module = module
        self.current_class = current_class
        self.violations = violations
        self.env: dict[str, list[ClassInfo]] = {}
        self.guarded_attrs: set[tuple[str, str]] = set()
        # Narrowed types: expr_chain -> list[ClassInfo | ExternalTypeName]
        self.narrowed_internal: dict[str, list[ClassInfo]] = {}
        self.narrowed_external: dict[str, set[str]] = {}
        self.flag_narrowings: dict[str, tuple[str, list[str]]] = {}

    def _resolve_type_expr(self, expr: ast.AST | None, seen_module: str) -> list[ClassInfo]:
        names = _resolve_annotation_names(expr)
        out: list[ClassInfo] = []
        seen_keys: set[str] = set()
        for nm in names:
            for c in self.db.resolve_class_candidates(nm, seen_module):
                if c.key not in seen_keys:
                    seen_keys.add(c.key)
                    out.append(c)
        return out

    def _resolve_call_return(self, call: ast.Call) -> list[ClassInfo]:
        if isinstance(call.func, ast.Name):
            cands = self.db.resolve_class_candidates(call.func.id, self.module)
            if cands:
                return cands
            # Top-level function return type lookup
            imp = self.db.module_imports.get(self.module, {})
            fqn = imp.get(call.func.id) or f"{self.module}.{call.func.id}"
            if fqn in self.db.func_returns_by_key:
                fn_mod, ret_expr = self.db.func_returns_by_key[fqn]
                return self._resolve_type_expr(ret_expr, fn_mod)
        elif isinstance(call.func, ast.Attribute):
            recv_classes = self._resolve_expr(call.func.value)
            out: list[ClassInfo] = []
            seen_keys: set[str] = set()
            for cls_info in recv_classes:
                for ret_expr in cls_info.method_return_exprs.get(call.func.attr, []):
                    ret_names = _resolve_annotation_names(ret_expr)
                    for nm in ret_names:
                        resolved = (
                            [cls_info]
                            if nm == cls_info.name
                            else self.db.resolve_class_candidates(nm, cls_info.module)
                        )
                        for r in resolved:
                            if r.key not in seen_keys:
                                seen_keys.add(r.key)
                                out.append(r)
                if call.func.attr.startswith(("from_", "create", "build", "open")) and not out:
                    out.append(cls_info)
            if out:
                return out
            if isinstance(call.func.value, ast.Name):
                cands = self.db.resolve_class_candidates(call.func.value.id, self.module)
                for cls_info in cands:
                    for ret_expr in cls_info.method_return_exprs.get(call.func.attr, []):
                        out.extend(self._resolve_type_expr(ret_expr, cls_info.module))
                if out:
                    return out
        return []

    def _canonical_by_name(self, var_name: str) -> list[ClassInfo]:
        cls_name = CANONICAL_NAME_CLASSES.get(var_name)
        if not cls_name:
            return []
        cands = self.db.resolve_class_candidates(cls_name, self.module)
        return cands if len(cands) == 1 else []

    def _resolve_field_of_class(self, cls_info: ClassInfo, attr: str, depth: int) -> list[ClassInfo]:
        if depth > 4:
            return []
        out: list[ClassInfo] = []
        seen_keys: set[str] = set()
        queue: list[ClassInfo] = [cls_info]
        visited: set[str] = set()
        while queue:
            cur = queue.pop(0)
            if cur.key in visited:
                continue
            visited.add(cur.key)
            for expr in cur.field_type_exprs.get(attr, []):
                for c in self._resolve_type_expr(expr, cur.module):
                    if c.key not in seen_keys:
                        seen_keys.add(c.key)
                        out.append(c)
                if isinstance(expr, ast.Call):
                    if isinstance(expr.func, ast.Name):
                        for c in self.db.resolve_class_candidates(expr.func.id, cur.module):
                            if c.key not in seen_keys:
                                seen_keys.add(c.key)
                                out.append(c)
                    elif isinstance(expr.func, ast.Attribute) and isinstance(expr.func.value, ast.Name):
                        for c in self.db.resolve_class_candidates(expr.func.value.id, cur.module):
                            for ret_expr in c.method_return_exprs.get(expr.func.attr, []):
                                for rc in self._resolve_type_expr(ret_expr, c.module):
                                    if rc.key not in seen_keys:
                                        seen_keys.add(rc.key)
                                        out.append(rc)
                elif isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name) and expr.value.id == "self":
                    for sub_cls in self._resolve_field_of_class(cur, expr.attr, depth + 1):
                        if sub_cls.key not in seen_keys:
                            seen_keys.add(sub_cls.key)
                            out.append(sub_cls)
            for base_name in cur.bases:
                queue.extend(self.db.resolve_class_candidates(base_name, cur.module))
        if not out and attr in self.db.all_attrs(cls_info):
            out.extend(self._canonical_by_name(attr))
        return out

    def _resolve_expr(self, expr: ast.AST, depth: int = 0) -> list[ClassInfo]:
        if depth > 4:
            return []
        chain = _extract_attr_chain(expr)
        if chain in self.narrowed_internal:
            return self.narrowed_internal[chain]
        if chain in self.narrowed_external:
            return []
        if isinstance(expr, ast.Name):
            if expr.id in self.env:
                return self.env[expr.id]
            if expr.id in {"self", "cls"} and self.current_class is not None:
                return [self.current_class]
            return self.db.resolve_class_candidates(expr.id, self.module)
        if isinstance(expr, ast.Call):
            return self._resolve_call_return(expr)
        if isinstance(expr, ast.Attribute):
            recv_classes = self._resolve_expr(expr.value, depth + 1)
            out: list[ClassInfo] = []
            seen_keys: set[str] = set()
            for cls_info in recv_classes:
                if expr.attr in self.db.all_attrs(cls_info):
                    for resolved in self._resolve_field_of_class(cls_info, expr.attr, depth + 1):
                        if resolved.key not in seen_keys:
                            seen_keys.add(resolved.key)
                            out.append(resolved)
            return out
        return []

    def _bind_arg(self, arg: ast.arg) -> None:
        if arg.arg in {"self", "cls"} and self.current_class is not None:
            self.env[arg.arg] = [self.current_class]
            return
        if arg.annotation is not None:
            resolved = self._resolve_type_expr(arg.annotation, self.module)
            if resolved:
                self.env[arg.arg] = resolved
            return
        canonical = self._canonical_by_name(arg.arg)
        if canonical:
            self.env[arg.arg] = canonical

    def _visit_fn(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        saved_env = dict(self.env)
        for arg in [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]:
            self._bind_arg(arg)
        for stmt in node.body:
            self.visit(stmt)
        self.env = saved_env

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        nested = _FunctionAttrChecker(self.db, self.rel, self.module, self.current_class, self.violations)
        nested.env = dict(self.env)
        nested._visit_fn(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        nested = _FunctionAttrChecker(self.db, self.rel, self.module, self.current_class, self.violations)
        nested.env = dict(self.env)
        nested._visit_fn(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        local_key = f"{self.module}.{node.name}"
        cls_info = self.db.classes_by_key.get(local_key)
        for stmt in node.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                method_checker = _FunctionAttrChecker(self.db, self.rel, self.module, cls_info, self.violations)
                method_checker._visit_fn(stmt)
            elif isinstance(stmt, ast.ClassDef):
                self.visit_ClassDef(stmt)

    def _apply_narrowings(self, narrowings: dict[str, list[str]]) -> tuple[dict[str, list[ClassInfo]], dict[str, set[str]]]:
        new_int = dict(self.narrowed_internal)
        new_ext = {k: set(v) for k, v in self.narrowed_external.items()}
        for target_chain, type_names in narrowings.items():
            if target_chain.startswith("__flag__:"):
                flag_name = target_chain.split(":", 1)[1]
                for orig_chain in type_names:
                    self.flag_narrowings[flag_name] = (orig_chain, narrowings.get(orig_chain, []))
                continue
            internal_matches: list[ClassInfo] = []
            external_matches: set[str] = set()
            for tn in type_names:
                cands = self.db.resolve_class_candidates(tn, self.module)
                if cands:
                    internal_matches.extend(cands)
                elif tn in KNOWN_EXTERNAL_BASE_ATTRS or tn in {"dict", "list", "set", "str", "int", "float", "bool", "Mapping", "Sequence"}:
                    external_matches.add(tn)
            if internal_matches:
                new_int[target_chain] = internal_matches
            elif external_matches:
                new_ext[target_chain] = external_matches
        return new_int, new_ext

    def _flag_narrowings_in_expr(self, expr: ast.AST) -> dict[str, list[str]]:
        out: dict[str, list[str]] = defaultdict(list)
        if isinstance(expr, ast.Name) and expr.id in self.flag_narrowings:
            orig_chain, type_names = self.flag_narrowings[expr.id]
            out[orig_chain].extend(type_names)
        elif isinstance(expr, ast.BoolOp) and isinstance(expr.op, ast.And):
            for val in expr.values:
                for k, v in self._flag_narrowings_in_expr(val).items():
                    out[k].extend(v)
        return out

    def visit_Assign(self, node: ast.Assign) -> None:
        self.visit(node.value)
        rhs_classes = self._resolve_expr(node.value)
        for target in node.targets:
            if isinstance(target, ast.Name):
                if rhs_classes:
                    self.env[target.id] = rhs_classes
                elif target.id in self.env:
                    del self.env[target.id]

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value is not None:
            self.visit(node.value)
        if isinstance(node.target, ast.Name):
            ann_classes = self._resolve_type_expr(node.annotation, self.module)
            if ann_classes:
                self.env[node.target.id] = ann_classes
            elif node.value is not None:
                rhs_classes = self._resolve_expr(node.value)
                if rhs_classes:
                    self.env[node.target.id] = rhs_classes

    def visit_If(self, node: ast.If) -> None:
        self.visit(node.test)
        guards = _hasattr_guards_in_expr(node.test)
        narrowings = _type_narrowings_in_expr(node.test)
        old_guards = self.guarded_attrs
        old_int = self.narrowed_internal
        old_ext = self.narrowed_external
        old_env = dict(self.env)

        if guards:
            self.guarded_attrs = old_guards | guards
        if narrowings:
            self.narrowed_internal, self.narrowed_external = self._apply_narrowings(narrowings)

        for stmt in node.body:
            self.visit(stmt)

        # Restore pre-branch environment before scanning `elif` / `else`
        self.guarded_attrs = old_guards
        self.narrowed_internal = old_int
        self.narrowed_external = old_ext
        self.env = old_env
        for stmt in node.orelse:
            self.visit(stmt)

    def visit_IfExp(self, node: ast.IfExp) -> None:
        self.visit(node.test)
        guards = _hasattr_guards_in_expr(node.test)
        narrowings = _type_narrowings_in_expr(node.test)
        old_guards = self.guarded_attrs
        old_int = self.narrowed_internal
        old_ext = self.narrowed_external

        if guards:
            self.guarded_attrs = old_guards | guards
        if narrowings:
            self.narrowed_internal, self.narrowed_external = self._apply_narrowings(narrowings)

        self.visit(node.body)
        self.guarded_attrs = old_guards
        self.narrowed_internal = old_int
        self.narrowed_external = old_ext
        self.visit(node.orelse)

    def visit_BoolOp(self, node: ast.BoolOp) -> None:
        if isinstance(node.op, ast.And):
            old_guards = self.guarded_attrs
            old_int = self.narrowed_internal
            old_ext = self.narrowed_external
            cur_guards = set(old_guards)
            for val in node.values:
                self.guarded_attrs = cur_guards
                self.visit(val)
                cur_guards = cur_guards | _hasattr_guards_in_expr(val)
                n_map = _type_narrowings_in_expr(val)
                f_map = self._flag_narrowings_in_expr(val)
                for k, v in f_map.items():
                    n_map[k].extend(v)
                if n_map:
                    self.narrowed_internal, self.narrowed_external = self._apply_narrowings(n_map)
            self.guarded_attrs = old_guards
            self.narrowed_internal = old_int
            self.narrowed_external = old_ext
        else:
            self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.visit(node.value)

        if not isinstance(node.ctx, ast.Load):
            return
        if node.attr.startswith("__") and node.attr.endswith("__"):
            return

        recv_chain = _extract_attr_chain(node.value)
        if (recv_chain, node.attr) in self.guarded_attrs:
            return
        if recv_chain in self.narrowed_external:
            ext_names = self.narrowed_external[recv_chain]
            for ename in ext_names:
                if node.attr in KNOWN_EXTERNAL_BASE_ATTRS.get(ename, set()):
                    return

        recv_classes = self._resolve_expr(node.value)
        if not recv_classes:
            return

        for cls_info in recv_classes:
            if cls_info.is_protocol or self.db.has_dynamic_getattr(cls_info):
                return
            if node.attr in self.db.all_attrs(cls_info):
                return

        class_label = "|".join(c.name for c in recv_classes)
        self.violations.append(
            AttrViolation(
                rel=self.rel,
                lineno=node.lineno,
                class_name=class_label,
                missing_attr=node.attr,
                expr=f"{recv_chain}.{node.attr}",
            )
        )


def _index_tree(db: IndexDB, rel: str, module: str, tree: ast.Module) -> None:
    db.module_imports[module] = _parse_imports(tree, module)
    db.parsed_files.append((rel, module, tree))
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.returns is not None:
            db.func_returns_by_key[f"{module}.{stmt.name}"] = (module, stmt.returns)
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            info = _index_class(node, rel, module)
            db.classes_by_key[info.key] = info
            db.classes_by_name[info.name].append(info)


def build_index(root: Path = SRC_ROOT, extra_sources: Iterable[tuple[str, str]] = ()) -> IndexDB:
    """Build cross-file class, function return, and attribute index under `root`."""
    db = IndexDB()
    if root.exists():
        for py_file in sorted(root.rglob("*.py")):
            rel = str(py_file.relative_to(REPO_ROOT)) if py_file.is_relative_to(REPO_ROOT) else str(py_file)
            module = _module_name_for_path(py_file, root)
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=rel)
            _index_tree(db, rel, module, tree)
    for rel, source in extra_sources:
        module = "atlas_memory._synthetic_" + Path(rel).stem
        tree = ast.parse(source, filename=rel)
        _index_tree(db, rel, module, tree)
    return db


def _scan_db(db: IndexDB, target_rels: set[str] | None = None) -> list[AttrViolation]:
    violations: list[AttrViolation] = []
    for rel, module, tree in db.parsed_files:
        if target_rels is not None and rel not in target_rels:
            continue
        checker = _FunctionAttrChecker(db, rel, module, None, violations)
        for stmt in tree.body:
            if isinstance(stmt, ast.ClassDef):
                checker.visit_ClassDef(stmt)
            else:
                checker.visit(stmt)
    return violations


def scan_attribute_safety(root: Path = SRC_ROOT) -> list[AttrViolation]:
    """Scan all Python files under `root` for unresolved attribute accesses."""
    db = build_index(root)
    return _scan_db(db)


def scan_attribute_safety_source(source: str, rel: str = "<mem>", root: Path = SRC_ROOT) -> list[AttrViolation]:
    """Scan an in-memory Python snippet against the indexed codebase `root`."""
    db = build_index(root, extra_sources=[(rel, source)])
    return _scan_db(db, target_rels={rel})


def main(argv: list[str] | None = None) -> int:
    root = Path(argv[0]) if argv else SRC_ROOT
    violations = scan_attribute_safety(root)
    if violations:
        print(f"ATTR-SAFETY FAIL: {len(violations)} violation(s) found:")
        for v in violations:
            print(f"  {v.format_line()}")
        return 1
    print(f"ATTR-SAFETY PASS: 0 missing-attribute violations across {len(list(root.rglob('*.py')))} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
