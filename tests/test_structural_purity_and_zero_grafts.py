"""V279 Guardrail: AST Structural Purity & Zero-Graft Enforcement across src/atlas_memory/."""
from __future__ import annotations

import ast
import gc
import importlib
import pathlib
import sys

import msgspec

SRC_ROOT = pathlib.Path(__file__).resolve().parents[1] / "src" / "atlas_memory"
_SCRIPTS_DIR = str(pathlib.Path(__file__).resolve().parents[1] / "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.append(_SCRIPTS_DIR)

from ast_purity import (  # noqa: E402
    scan_banned_legacy_aliases,
    scan_compat_legacy_modules_and_classes,
    scan_ghost_modules,
    scan_self_cls_attr_reflection,
    scan_silent_exception_swallows,
    scan_versioned_identifiers,
)


def _iter_py_files() -> list[pathlib.Path]:
    return sorted(SRC_ROOT.rglob("*.py"))


def test_zero_class_getattr_proxies() -> None:
    """Zero def __getattr__ inside any class in src/atlas_memory/."""
    offenders: list[tuple[str, str]] = []
    for p in _iter_py_files():
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and item.name == "__getattr__":
                        offenders.append((str(p.relative_to(SRC_ROOT)), node.name))
    assert offenders == [], f"Found __getattr__ proxies in classes: {offenders}"


def test_zero_detached_top_level_self_or_cls_functions() -> None:
    """Zero top-level functions with first parameter 'self' or 'cls'."""
    offenders: list[tuple[str, str, str]] = []
    for p in _iter_py_files():
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        for item in tree.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.args.args:
                first_arg = item.args.args[0].arg
                if first_arg in ("self", "cls"):
                    offenders.append((str(p.relative_to(SRC_ROOT)), item.name, first_arg))
    assert offenders == [], f"Found detached top-level self/cls functions: {offenders}"


def test_zero_mixin_classes() -> None:
    """Zero *Mixin classes in src/atlas_memory/."""
    offenders: list[tuple[str, str]] = []
    for p in _iter_py_files():
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name.endswith("Mixin"):
                offenders.append((str(p.relative_to(SRC_ROOT)), node.name))
    assert offenders == [], f"Found *Mixin classes: {offenders}"


def test_zero_inner_imports() -> None:
    """Zero function/method-level inner imports across src/atlas_memory/."""
    offenders: list[tuple[str, str, int]] = []
    for p in _iter_py_files():
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for child in ast.walk(node):
                    if isinstance(child, (ast.Import, ast.ImportFrom)):
                        offenders.append((str(p.relative_to(SRC_ROOT)), node.name, child.lineno))
    assert offenders == [], f"Found inner imports: {offenders}"


def test_all_msgspec_structs_gc_false_no_pydantic_or_dict_get() -> None:
    """All msgspec.Struct classes use gc=False, have no __get_pydantic_core_schema__, and no .get() shim."""
    struct_classes: list[type[msgspec.Struct]] = []
    offenders_pyd: list[str] = []
    offenders_get: list[str] = []
    offenders_gc: list[str] = []

    for p in _iter_py_files():
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                is_struct = any(
                    (isinstance(b, ast.Attribute) and b.attr == "Struct")
                    or (isinstance(b, ast.Name) and b.id == "Struct")
                    for b in node.bases
                )
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and item.name == "__get_pydantic_core_schema__":
                        offenders_pyd.append(f"{p.name}:{node.name}")
                    if is_struct and isinstance(item, ast.FunctionDef) and item.name == "get":
                        offenders_get.append(f"{p.name}:{node.name}")
                if is_struct:
                    mod_name = "atlas_memory." + ".".join(p.relative_to(SRC_ROOT).with_suffix("").parts)
                    if mod_name.endswith(".__init__"):
                        mod_name = mod_name[:-9]
                    mod = importlib.import_module(mod_name)
                    cls = getattr(mod, node.name)
                    struct_classes.append(cls)
                    cfg = getattr(cls, "__struct_config__", None)
                    if getattr(cfg, "gc", True) is not False:
                        offenders_gc.append(f"{mod_name}.{node.name}")

    assert len(struct_classes) >= 26
    assert offenders_pyd == [], f"Found __get_pydantic_core_schema__: {offenders_pyd}"
    assert offenders_get == [], f"Found .get() shims on msgspec.Struct: {offenders_get}"
    assert offenders_gc == [], f"Found msgspec.Struct without gc=False: {offenders_gc}"

    # Verify gc.is_tracked(inst) == False on representative transport & domain structs
    from atlas_memory.spec.models import (
        ActionPlan,
        CandidateEntity,
        CandidateFeatures,
        CandidateSoABatch,
        HotBufferEntry,
        JSONRPCRequest,
        JSONRPCResponse,
        LatentState,
        MemoryRecord,
        RetrievalContext,
        RetrievalHit,
        RetrievalRecord,
        ScoredCandidate,
        StandardProcedure,
        TrajectoryStep,
    )

    samples = [
        CandidateSoABatch.empty(),
        CandidateEntity(key="k"),
        CandidateFeatures(),
        ScoredCandidate(key="k"),
        TrajectoryStep(step_id=1),
        LatentState(vector=[0.0] * 32, dimension=32),
        ActionPlan(name="act"),
        HotBufferEntry(key="k", value="v"),
        RetrievalRecord(subject="s", predicate="p", object="o"),
        RetrievalContext(query="q"),
        MemoryRecord(subject="s", predicate="p", object="o"),
        RetrievalHit(key="k", subject="s", predicate="p", object="o", score=0.5),
        StandardProcedure(name="proc", trigger_pattern="trig"),
        JSONRPCRequest(method="health"),
        JSONRPCResponse(id=1, result={}),
    ]
    tracked = [type(s).__name__ for s in samples if gc.is_tracked(s)]
    assert tracked == [], f"Structs tracked by Python GC despite gc=False: {tracked}"


def test_zero_version_archaeology_identifiers() -> None:
    """Rule 1: Zero version-tagged classes, functions, methods, or self.<attr>."""
    violations = scan_versioned_identifiers(SRC_ROOT)
    assert violations == [], f"Version-tagged identifiers found: {violations}"


def test_zero_self_or_cls_getattr_hasattr() -> None:
    """Rule 2: Zero getattr(self|cls, ...) or hasattr(self|cls, ...) in src/atlas_memory/."""
    violations = scan_self_cls_attr_reflection(SRC_ROOT)
    assert violations == [], f"Found getattr/hasattr(self|cls, ...) calls: {violations}"


def test_zero_compat_legacy_or_versioned_modules_and_classes() -> None:
    """Rule 3: Zero compat*/legacy*/*_vN modules or classes in src/atlas_memory/."""
    violations = scan_compat_legacy_modules_and_classes(SRC_ROOT)
    assert violations == [], f"Found compat/legacy/versioned modules or classes: {violations}"


def test_zero_silent_exception_swallows_in_src() -> None:
    """Rule 4: Zero silent `except Exception: pass` or `except Exception: return None`."""
    violations = scan_silent_exception_swallows(SRC_ROOT)
    assert violations == [], f"Found silent exception swallows: {violations}"


def test_zero_ghost_modules_in_src() -> None:
    """Rule 5: Zero unimported ghost modules in src/atlas_memory/."""
    violations = scan_ghost_modules(SRC_ROOT)
    assert violations == [], f"Found unimported ghost modules: {violations}"


def test_zero_banned_legacy_aliases_in_src() -> None:
    """Rule 6: Zero hard-cutover removed legacy aliases or ambiguous energy names in src/atlas_memory/."""
    violations = scan_banned_legacy_aliases(SRC_ROOT)
    assert violations == [], f"Found banned legacy aliases: {violations}"


def test_g7_doctor_100() -> None:
    """G7 (kontrakt z v224): `loop_ready_score == 100` z scripts/loop_doctor.py, bez auto_fix."""
    import importlib.util
    import sys
    repo = pathlib.Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("loop_doctor_audit", repo / "scripts" / "loop_doctor.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    # public_mode=True: brudne drzewo = warning (CI), a kontrakt merytoryczny
    # (baseline/AST/import integrity) pozostaje bez zmian — test musi być GREEN
    # zarówno pre- jak i post-commit.
    report = mod.LoopDoctor(root=repo, auto_fix=False, public_mode=True).diagnose()
    assert int(report["loop_ready_score"]) == 100, f"G7 FAIL: {report['issues'][:5]} + {report['warnings'][:3]}"
