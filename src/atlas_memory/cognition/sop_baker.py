"""Ring 3 (cognition): AST Safety Scanner, Autonomous Skill Compiler & Procedural Sleep Baker."""
from __future__ import annotations

import ast
import asyncio
import collections
import hashlib
import inspect
import json
import math
import os
import random
import re
import shutil
import sqlite3
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import msgspec
import numpy as np
import polars as pl
import pyarrow as pa

from atlas_memory.math.manifolds import project_vector_orthonormal
from atlas_memory.spec import text as native_json
from atlas_memory.spec.bus import (
    EpistemicStatus,
    ProceduralBakeReceipt,
    ProvenanceGrade,
    WriteCommand,
    is_active_status,
    record_epistemic_status,
    resolve_epistemic_status,
    resolve_provenance_grade,
    stamp_epistemic_status,
)
from atlas_memory.spec.constants import (
    CANONICAL_CONSTANTS,
    SOP_BETA_PRIOR_ALPHA,
    SOP_BETA_PRIOR_BETA,
)
from atlas_memory.spec.errors import SafetyViolationError
from atlas_memory.spec.events import SOURCE_IDS
from atlas_memory.spec.models import (
    MISSING_SOP_SUCCESS_RATE,
    MemoryRecord,
    ProcedureStep,
    StandardProcedure,
    TrajectorySession,
    TrajectoryStep,
    resolve_confidence,
    resolve_score,
)
from atlas_memory.spec.paths import resolve_hermes_home
from atlas_memory.spec.protocols import emit_log_event as log_event
from atlas_memory.spec.text import compute_blake3_digest
from atlas_memory.substrate.kv_wal import VerifiedKVStore
from atlas_memory.substrate.write_path import EpistemicWritePath


class ASTSafetyScanner:
    """
    Skaner AST wykrywający niebezpieczne operacje w generowanym lub przekazanym kodzie Python:
    - eval, exec, compile, __import__
    - subprocess.* (call, run, Popen, etc.)
    - os.system, os.popen, os.remove, os.unlink
    - open() z trybem zapisu ('w', 'a', 'wb', etc.)
    - shutil.rmtree
    """

    FORBIDDEN_CALLS: set[str] = {"eval", "exec", "compile", "__import__"}

    # Module-qualified calls that are forbidden: module_name -> set of forbidden attributes (or None for all)
    FORBIDDEN_MODULE_CALLS: dict[str, set[str] | None] = {
        "os": {"system", "popen", "remove", "unlink"},
        "subprocess": None,  # Block all subprocess attribute calls
        "shutil": {"rmtree"},
    }

    # Dangerous attribute calls forbidden regardless of caller base
    FORBIDDEN_UNQUALIFIED_ATTRS: set[str] = {"system", "popen", "rmtree", "unlink"}

    # File open modes that permit writing/modifying files
    DANGEROUS_OPEN_MODES: set[str] = {"w", "a", "x", "+"}

    @staticmethod
    def _extract_open_mode(call_node: ast.Call) -> str | None:
        """Extracts the 'mode' argument from an open(...) call if present as constant string."""
        if len(call_node.args) >= 2:
            second_arg = call_node.args[1]
            if isinstance(second_arg, ast.Constant) and isinstance(second_arg.value, str):
                return second_arg.value
        for kw in call_node.keywords:
            if kw.arg == "mode" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                return kw.value.value
        return None

    def _check_imports_and_names(self, node: ast.AST, lineno: int) -> list[str]:
        v: list[str] = []
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "importlib" or alias.name.startswith("importlib."):
                    v.append(f"Line {lineno}: unsafe import of '{alias.name}'")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == "importlib" or mod.startswith("importlib."):
                v.append(f"Line {lineno}: unsafe import from '{mod}'")
        elif isinstance(node, ast.Name) and node.id in self.FORBIDDEN_CALLS:
            v.append(f"Line {lineno}: unsafe reference to forbidden identifier '{node.id}'")
        return v

    def _check_attr_and_subscript(self, node: ast.AST, lineno: int) -> list[str]:
        v: list[str] = []
        if isinstance(node, ast.Attribute) and node.attr == "__subclasses__":
            v.append(f"Line {lineno}: unsafe access to '__subclasses__'")
        elif isinstance(node, ast.Subscript):
            if isinstance(node.value, ast.Attribute) and node.value.attr == "modules" and isinstance(node.value.value, ast.Name) and node.value.value.id == "sys":
                v.append(f"Line {lineno}: unsafe manipulation of sys.modules")
            elif isinstance(node.value, ast.Name) and node.value.id == "modules":
                v.append(f"Line {lineno}: unsafe manipulation of modules")
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = node.targets if hasattr(node, "targets") else [node.target]
            for tgt in targets:
                if isinstance(tgt, ast.Attribute) and tgt.attr == "modules" and isinstance(tgt.value, ast.Name) and tgt.value.id == "sys":
                    v.append(f"Line {lineno}: unsafe mutation of sys.modules")
        return v

    def _check_call(self, node: ast.Call, lineno: int) -> list[str]:
        v: list[str] = []
        if isinstance(node.func, ast.Name):
            if node.func.id in self.FORBIDDEN_CALLS:
                v.append(f"Line {lineno}: unsafe call to {node.func.id}")
            elif node.func.id == "getattr" and len(node.args) >= 1:
                first_arg = node.args[0]
                if isinstance(first_arg, ast.Name) and first_arg.id in ("__builtins__", "builtins"):
                    v.append(f"Line {lineno}: unsafe call to getattr({first_arg.id}, ...)")
            elif node.func.id == "open":
                mode_val = self._extract_open_mode(node)
                if mode_val and any(m in mode_val for m in self.DANGEROUS_OPEN_MODES):
                    v.append(f"Line {lineno}: unsafe call to open with write mode '{mode_val}'")
        elif isinstance(node.func, ast.Attribute):
            attr_name = node.func.attr
            base_name = node.func.value.id if isinstance(node.func.value, ast.Name) else ""
            full_call = f"{base_name}.{attr_name}" if base_name else attr_name
            is_unsafe = False
            if base_name in self.FORBIDDEN_MODULE_CALLS:
                blocked = self.FORBIDDEN_MODULE_CALLS[base_name]
                if blocked is None or attr_name in blocked:
                    is_unsafe = True
            elif attr_name in self.FORBIDDEN_UNQUALIFIED_ATTRS:
                is_unsafe = True
            if is_unsafe:
                v.append(f"Line {lineno}: unsafe call to {full_call}")
        return v

    def scan_code(self, code: str) -> list[str]:
        violations: list[str] = []
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            log_event("cognition.sop_baker", "WARNING", "AST safety scan syntax error line %s: %s", e.lineno, e.msg)
            return [f"SyntaxError on line {e.lineno or 'unknown'}: {e.msg}"]
        except (ValueError, TypeError) as e:
            log_event("cognition.sop_baker", "WARNING", "AST safety scan parse error: %s", e)
            return [f"SyntaxError: {str(e)}"]

        for node in ast.walk(tree):
            lineno = getattr(node, "lineno", 0)
            violations.extend(self._check_imports_and_names(node, lineno))
            violations.extend(self._check_attr_and_subscript(node, lineno))
            if isinstance(node, ast.Call):
                violations.extend(self._check_call(node, lineno))
        return violations


def _sanitize_identifier(name: str) -> str:
    cleaned = re.sub(r"[^0-9a-zA-Z_]", "_", name)
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"proc_{cleaned}"
    return cleaned

_STEP_METHOD_TEMPLATE = """    def step_{idx}(self, **kwargs) -> Dict[str, Any]:
        \"\"\"Step {idx}: Execute tool '{tool_name}'.
        Expected outcome: {expected}
        Nominal params: {params}
        \"\"\"
        logger.info('Executing continuous operator step {idx}: {tool_name}')
        merged = dict(kwargs)
        nominal_params = {params!r}
        for k, v in nominal_params.items():
            if k not in merged:
                merged[k] = v
        eff_params = self.sample_parameters({idx_minus_1}, merged, self.cognitive_temperature)
        err_detected = False
        err_msg = ''
        raw_out = None
        try:
            raw_out = self._execute_tool('{tool_name}', eff_params)
            if isinstance(raw_out, dict):
                if raw_out.get('status') in ('error', 'failed') or raw_out.get('exit_code', 0) != 0:
                    err_detected = True
                    err_msg = str(raw_out.get('error') or raw_out.get('message') or f"status={{raw_out.get('status')}}")
        except Exception as exc:
            err_detected = True
            err_msg = str(exc)

        if not err_detected:
            result = {{
                'tool': '{tool_name}',
                'status': 'completed',
                'output': raw_out,
                'params': eff_params,
                'temperature': self.cognitive_temperature,
                'adaptation_applied': False,
            }}
            self.step_results['step_{idx}'] = result
            return result

        logger.warning('Thermal Potential Drop triggered in step {idx} ({tool_name}): %s', err_msg)
        self.cognitive_temperature = min(self.max_temperature, self.cognitive_temperature + self.delta_temperature)
        adapted_params = self.sample_parameters({idx_minus_1}, eff_params, self.cognitive_temperature)
        if callable(self.adaptation_hook):
            try:
                hook_res = self.adaptation_hook('{tool_name}', adapted_params, err_msg)
                if isinstance(hook_res, dict):
                    adapted_params = hook_res
            except Exception as hook_err:
                logger.debug('Adaptation hook note: %s', hook_err)

        retry_out = None
        retry_err = False
        retry_msg = ''
        try:
            retry_out = self._execute_tool('{tool_name}', adapted_params)
            if isinstance(retry_out, dict):
                if retry_out.get('status') in ('error', 'failed') or retry_out.get('exit_code', 0) != 0:
                    retry_err = True
                    retry_msg = str(retry_out.get('error') or retry_out.get('message') or f"status={{retry_out.get('status')}}")
        except Exception as retry_exc:
            retry_err = True
            retry_msg = str(retry_exc)

        if not retry_err:
            self.cool()
            result = {{
                'tool': '{tool_name}',
                'status': 'adapted_success',
                'output': retry_out,
                'params': adapted_params,
                'temperature': self.cognitive_temperature,
                'adaptation_applied': True,
                'original_error': err_msg,
            }}
        else:
            result = {{
                'tool': '{tool_name}',
                'status': 'failed',
                'output': retry_out,
                'params': adapted_params,
                'temperature': self.cognitive_temperature,
                'adaptation_applied': True,
                'error': f'Initial error: {{err_msg}}; Retry error: {{retry_msg}}',
            }}
        self.step_results['step_{idx}'] = result
        return result
"""

def generate_handler(sop: StandardProcedure) -> str:
    """Zwięzły generator Continuous Operator Graph z Termicznym Spadkiem Potencjału (V210)."""
    class_name = f"{_sanitize_identifier(sop.procedure_id).title().replace('_', '')}Handler" or "ProcedureHandler"
    steps_dist = [getattr(s, "distribution_space", {}) or {} for s in sop.steps]

    step_methods = []
    for idx, step in enumerate(sop.steps, start=1):
        step_methods.append(
            _STEP_METHOD_TEMPLATE.format(
                idx=idx,
                idx_minus_1=idx - 1,
                tool_name=step.tool_name,
                expected=step.expected_outcome or "success",
                params=step.parameters,
            )
        )

    if not sop.steps:
        run_body = "        return {'status': 'completed', 'steps': {}}"
    else:
        run_steps = []
        for idx in range(1, len(sop.steps) + 1):
            run_steps.append(
                f"        try:\n"
                f"            overall_results['step_{idx}'] = self.step_{idx}(**kwargs)\n"
                f"        except Exception as exc:\n"
                f"            self.cognitive_temperature = min(self.max_temperature, self.cognitive_temperature + self.delta_temperature)\n"
                f"            logger.warning('Fatal step failure at step {idx}: %s (Temp: %s)', exc, self.cognitive_temperature)\n"
                f"            overall_results['step_{idx}'] = {{'status': 'failed', 'temperature': self.cognitive_temperature, 'error': str(exc)}}"
            )
        run_body = "\n".join(run_steps) + "\n        return {'status': 'completed', 'results': overall_results, 'final_temperature': self.cognitive_temperature}"

    steps_code = "\n".join(step_methods)
    return f'''\"\"\"
Autogenerated Continuous Operator Graph Handler (ParametricDistributionGraph) for SOP: {sop.name}
Procedure ID: {sop.procedure_id}
Success Rate: {sop.success_rate:.2f} ({sop.invocations_count} runs)
Paradigm: Continuous Parametric Distribution Graph with Thermal Potential Drop
\"\"\"
from __future__ import annotations

import logging
import random
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

class {class_name}:
    \"\"\"Executable Continuous Operator Graph for {sop.name}.\"\"\"

    def __init__(
        self,
        context: Optional[Dict[str, Any]] = None,
        tool_executor: Optional[Callable[[str, Dict[str, Any]], Dict[str, Any]]] = None,
    ):
        self.context = context or {{}}
        self.tool_executor = tool_executor or self.context.get('tool_executor')
        self.step_results: Dict[str, Any] = {{}}
        self.steps_distributions: List[Dict[str, Any]] = {steps_dist!r}
        self.cognitive_temperature: float = 0.0
        self.delta_temperature: float = 0.35
        self.max_temperature: float = 1.0
        self.adaptation_hook: Optional[Callable[..., Any]] = self.context.get('adaptation_hook')

    def cool(self, factor: float = 0.85, step: float = 0.05) -> float:
        self.cognitive_temperature = max(0.0, self.cognitive_temperature * float(factor) - float(step))
        return self.cognitive_temperature

    def reset_temperature(self) -> None:
        self.cognitive_temperature = 0.0

    def sample_parameters(self, step_idx: int, nominal: Dict[str, Any], temp: float) -> Dict[str, Any]:
        if temp <= 1e-4 or step_idx >= len(self.steps_distributions):
            return dict(nominal)
        dist = self.steps_distributions[step_idx]
        sampled = dict(nominal)
        for k, meta in dist.items():
            if isinstance(meta, dict) and meta.get('type') == 'continuous_gaussian':
                mean = meta.get('mean', sampled.get(k, 0.0))
                std = meta.get('std', 1.0)
                bounds = meta.get('bounds')
                val = mean + random.gauss(0.0, max(0.01, std * temp))
                if bounds and len(bounds) == 2:
                    val = max(bounds[0], min(bounds[1], val))
                sampled[k] = int(round(val)) if isinstance(sampled.get(k), int) else float(val)
            elif isinstance(meta, dict) and meta.get('type') == 'discrete_distribution':
                freqs = meta.get('frequencies', {{}})
                if freqs and random.random() < min(0.8, temp):
                    sampled[k] = random.choices(list(freqs.keys()), weights=list(freqs.values()), k=1)[0]
        return sampled

    def _execute_tool(self, tool_name: str, params: Dict[str, Any]) -> Dict[str, Any]:
        if callable(self.tool_executor):
            return self.tool_executor(tool_name, params)
        return {{'tool': tool_name, 'status': 'simulated', 'params': params, 'exit_code': 0}}

{steps_code}
    def run(self, tool_executor: Optional[Callable[[str, Dict[str, Any]], Dict[str, Any]]] = None, **kwargs) -> Dict[str, Any]:
        \"\"\"Execute all steps with continuous thermal relaxation and execution dispatch.\"\"\"
        if tool_executor is not None:
            self.tool_executor = tool_executor
        overall_results: Dict[str, Any] = {{}}
{run_body}
'''

_SYNTHETIC_SESSION_PREFIXES = ("test", "probe", "v2", "bench", "e2e", "synth")

def is_synthetic_session(session_id: str | None) -> bool:
    """True, gdy session_id wygląda na sesję syntetyczną (prefixy test/probe/v2/bench/e2e/synth)."""
    if not session_id:
        return False
    s = str(session_id).strip().lower()
    return any(s.startswith(prefix) for prefix in _SYNTHETIC_SESSION_PREFIXES)

def _collect_source_sessions(sop: Any) -> list[str]:
    """Zbiera wszystkie sesje źródłowe SOP (atrybuty + metadata), bez duplikatów."""
    sessions: list[str] = []
    direct = getattr(sop, "source_session", None)
    if direct:
        sessions.append(str(direct))
    for bulk in (
        getattr(sop, "source_sessions", None) or [],
        (getattr(sop, "metadata", None) or {}).get("source_sessions") or [],
    ):
        for s in bulk:
            if s:
                sessions.append(str(s))
    meta_single = (getattr(sop, "metadata", None) or {}).get("source_session") or (
        getattr(sop, "metadata", None) or {}
    ).get("session_id")
    if meta_single:
        sessions.append(str(meta_single))
    seen: list[str] = []
    for s in sessions:
        if s not in seen:
            seen.append(s)
    return seen

def _iter_compile_steps(sop: Any) -> list[Any]:
    """Normalizuje kroki do obiektów z .parameters/.tool_name (str → bezpieczny atrapa)."""
    normalized: list[Any] = []
    for step in getattr(sop, "steps", []) or []:
        if isinstance(step, str):
            normalized.append(type("_StrStep", (), {"tool_name": step, "parameters": {}, "expected_outcome": None})())
        else:
            normalized.append(step)
    return normalized

def _generate_skill_md(sop: StandardProcedure) -> str:
    """Generuje zawartość SKILL.md z YAML frontmatter i markdown body."""
    compile_steps = _iter_compile_steps(sop)
    combined_params: dict[str, Any] = {}
    for step in compile_steps:
        for k, v in step.parameters.items():
            combined_params[k] = type(v).__name__ if v is not None else "string"

    yaml_lines = [
        "---",
        f"name: {sop.procedure_id}",
        f"description: Automatically distilled SOP skill for {sop.name}",
        f"success_rate: {sop.success_rate:.2f}",
        f"invocations: {sop.invocations_count}",
        "parameters:",
    ]
    for param_name, param_type in combined_params.items():
        yaml_lines.append(f"  {param_name}: {param_type}")
    yaml_lines.append("---")

    body_lines = [
        "",
        f"# {sop.name}",
        "",
        f"Autonomous procedural skill distilled from {sop.invocations_count} executions (Success rate: {sop.success_rate * 100:.1f}%).",
        "",
        "## Steps",
    ]

    for idx, step in enumerate(compile_steps, start=1):
        outcome_str = f" → Outcome: `{step.expected_outcome}`" if step.expected_outcome else ""
        body_lines.append(f"{idx}. **{step.tool_name}**: parameters `{step.parameters}`{outcome_str}")

    body_lines.extend([
        "",
        "## Usage",
        "```python",
        f"from scripts.handler import {_sanitize_identifier(sop.procedure_id).title().replace('_', '')}Handler",
        "",
        f"handler = {_sanitize_identifier(sop.procedure_id).title().replace('_', '')}Handler()",
        "result = handler.run()",
        "```",
        "",
    ])

    return "\n".join(yaml_lines) + "\n" + "\n".join(body_lines)

def compile_sop_to_skill(
    sop: StandardProcedure,
    target_dir: Path | None = None,
    scanner: ASTSafetyScanner | None = None,
) -> Path:
    """Kompiluje obiekt StandardProcedure do natywnego skilla Hermes."""
    if target_dir is None:
        target_dir = resolve_hermes_home() / "skills" / sop.procedure_id

    scanner = scanner or ASTSafetyScanner()

    for step in sop.steps:
        for v in step.parameters.values():
            if isinstance(v, str):
                violations = scanner.scan_code(v)
                if violations and not any(v.startswith("SyntaxError") for v in violations):
                    raise SafetyViolationError(violations)
        forbidden_tools = scanner.FORBIDDEN_CALLS | {"os.system", "subprocess", "rmtree"}
        if step.tool_name in forbidden_tools:
            raise SafetyViolationError([f"Unsafe tool name: {step.tool_name}"])

    handler_code = generate_handler(sop)
    violations = scanner.scan_code(handler_code)
    if violations:
        raise SafetyViolationError(violations)

    skill_md_content = _generate_skill_md(sop)

    scripts_dir = target_dir / "scripts"
    scripts_dir.mkdir(parents=True, exist_ok=True)

    skill_md_path = target_dir / "SKILL.md"
    handler_path = scripts_dir / "handler.py"

    skill_md_path.write_text(skill_md_content, encoding="utf-8")
    handler_path.write_text(handler_code, encoding="utf-8")

    return target_dir

def register_in_hermes_environment(
    skill_dir: Path,
    hermes_skills_root: Path | None = None,
    scanner: ASTSafetyScanner | None = None,
) -> Path:
    """Rejestruje skompilowany katalog skilla w środowisku Hermesa."""
    if hermes_skills_root is None:
        hermes_skills_root = Path(os.environ.get("HERMES_SKILLS_DIR", str(resolve_hermes_home() / "skills")))

    target_procedural_root = hermes_skills_root / "atlas_procedural"
    target_procedural_root.mkdir(parents=True, exist_ok=True)

    skill_md = skill_dir / "SKILL.md"
    handler_py = skill_dir / "scripts" / "handler.py"

    if not skill_md.exists():
        raise FileNotFoundError(f"SKILL.md missing in {skill_dir}")
    if not handler_py.exists():
        raise FileNotFoundError(f"scripts/handler.py missing in {skill_dir}")

    scanner = scanner or ASTSafetyScanner()
    handler_code = handler_py.read_text(encoding="utf-8")
    violations = scanner.scan_code(handler_code)
    if violations:
        raise SafetyViolationError(violations)

    skill_name = skill_dir.name
    destination_skill_dir = target_procedural_root / skill_name
    if destination_skill_dir.exists():
        shutil.rmtree(destination_skill_dir)
    shutil.copytree(skill_dir, destination_skill_dir)

    manifest_path = target_procedural_root / "skills_manifest.json"
    manifest: dict[str, Any] = {}
    if manifest_path.exists():
        try:
            manifest = native_json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
            log_event("cognition.sop_baker", "DEBUG", "Resetting unreadable skills_manifest.json: %s", exc)
            manifest = {}

    manifest[skill_name] = {
        "name": skill_name,
        "path": str(destination_skill_dir),
        "registered_at": time.time(),
        "handler_entry": str(destination_skill_dir / "scripts" / "handler.py"),
    }
    manifest_path.write_text(native_json.dumps_pretty_str(manifest, indent=2), encoding="utf-8")

    return destination_skill_dir

def compile_and_register_sop(
    sop: Any,
    target_dir: Path | None = None,
    hermes_skills_root: Path | None = None,
    scanner: ASTSafetyScanner | None = None,
) -> ProceduralBakeReceipt:
    """End-to-end kompilacja i rejestracja procedury w Hermesa skills.

    ``sop`` to lekka (tutejsza) StandardProcedure lub duck-typowany SOP z
    ``sleep_baker`` (wspólne atrybuty: procedure_id/steps/success_rate/...).

    V222 F-76: sesje syntetyczne (test/probe/v2/bench/e2e/synth) są ZABLOKOWANE
    przed jakimkolwiek zapisem plików skilli — SOP w rejestrze KV pozostaje do
    wglądu, ale produkty (SKILL.md/handler.py) nie trafiają na dysk.
    """
    synthetic = [s for s in _collect_source_sessions(sop) if is_synthetic_session(s)]
    if synthetic:
        return ProceduralBakeReceipt(
            status="skipped_synthetic",
            procedure_id=sop.procedure_id,
            skipped_count=1,
            persisted=False,
            details={
                "procedure_id": sop.procedure_id,
                "blocked_synthetic": True,
                "skipped": True,
                "registered": False,
                "source_sessions": synthetic,
                "reason": "synthetic_session_skill_export_blocked",
            },
        )
    compiled_dir = compile_sop_to_skill(sop, target_dir=target_dir, scanner=scanner)
    registered_path = register_in_hermes_environment(
        skill_dir=compiled_dir,
        hermes_skills_root=hermes_skills_root,
        scanner=scanner,
    )
    return ProceduralBakeReceipt(
        status="ok",
        procedure_id=sop.procedure_id,
        baked_count=1,
        procedure_ids=(sop.procedure_id,),
        procedures=(sop,),
        persisted=True,
        skill_path=str(registered_path),
        details={
            "procedure_id": sop.procedure_id,
            "compiled_path": str(compiled_dir),
            "registered_path": str(registered_path),
            "success_rate": sop.success_rate,
            "steps_count": len(sop.steps),
            "registered": True,
        },
    )


class CollapsedStepNode(msgspec.Struct, frozen=True, gc=False):
    """Typed RLE-collapsed action step node used for MDL motif mining."""

    tool: str
    tool_name: str
    success: bool = True
    repeat: int = 1
    parameters: dict[str, object] = msgspec.field(default_factory=dict)
    step: ProcedureStep | None = None


class MinedMotif(msgspec.Struct, frozen=True, gc=False):
    """Typed MDL motif mined across collapsed trajectory steps."""

    tools: tuple[str, ...]
    k: int
    signature: str
    window_count: int
    occurrence_count: int
    occurrences: tuple[tuple[int, int], ...]
    successful_occurrences: int
    success_rate: float
    occurrence_rows: tuple[tuple[CollapsedStepNode, ...], ...]
    first_end: int


class ParametricDistributionGraph:
    """
    DYREKTYWA 1: Parametryczny Graf Dystrybucyjny.
    Modeluje przestrzeń dopuszczalnych transformacji argumentów jako ciągłą funkcję gęstości
    prawdopodobieństwa wokół zaobserwowanych wywołań.
    """

    def __init__(self, steps_distributions: Sequence[Mapping[str, object]] | None = None):
        self.steps_distributions: list[Mapping[str, object]] = list(steps_distributions or ())
        self.parameter_domains: Mapping[str, object] = self.steps_distributions[0] if self.steps_distributions else {}
        self.temperature: float = 0.0
        self.delta_temperature: float = float(CANONICAL_CONSTANTS.epistemic_gain_trigger)
        self.max_temperature: float = 1.0

    def cool(self, factor: float = 0.85, step: float = 0.05) -> float:
        """Histereza chłodzenia / powrót do krystalizacji po ustąpieniu perturbacji."""
        self.temperature = max(0.0, self.temperature * float(factor) - float(step))
        return self.temperature

    def record_success(self, cool_factor: float = 0.80, cool_step: float = 0.02) -> float:
        """Schłodzenie temperatury poznawczej po udanym kroku wykonawczym."""
        self.temperature = max(0.0, self.temperature * cool_factor - cool_step)
        return self.temperature

    def reset_temperature(self) -> None:
        """Zeruje temperaturę poznawczą do stanu nominalnego spoczynku."""
        self.temperature = 0.0

    def sample_parameters(
        self,
        step_idx: int = 0,
        nominal_params: Mapping[str, object] | None = None,
        temperature: float | None = None,
    ) -> dict[str, object]:
        """Próbkuje parametry z przestrzeni dystrybucyjnej z uwzględnieniem temperatury poznawczej T."""
        t = self.temperature if temperature is None else float(temperature)

        # Pobierz bazowe parametry nominalne (lub ze średnich/kategorii domen)
        if nominal_params is None:
            nominal: dict[str, object] = {}
            for k, d in self.parameter_domains.items():
                if d.get("type") in ("continuous", "continuous_gaussian"):  # type: ignore[union-attr]
                    nominal[k] = d.get("mean", 0.0)  # type: ignore[union-attr]
                elif d.get("type") in ("discrete", "discrete_distribution"):  # type: ignore[union-attr]
                    freqs = d.get("frequencies") or {}  # type: ignore[union-attr]
                    cats = d.get("categories", list(freqs.keys()) if freqs else [])  # type: ignore[union-attr]
                    nominal[k] = cats[0] if cats else ""
            sampled: dict[str, object] = dict(nominal)
        else:
            sampled = dict(nominal_params)

        dist = self.steps_distributions[step_idx] if step_idx < len(self.steps_distributions) else self.parameter_domains
        if t <= 1e-4:
            return sampled

        for p_k, p_meta in dist.items():
            if not p_meta:
                continue
            p_type = p_meta.get("type")  # type: ignore[union-attr]
            if p_type in ("continuous", "continuous_gaussian"):
                mean = float(p_meta.get("mean", sampled.get(p_k, 0.0) or 0.0))  # type: ignore[union-attr]
                std = float(p_meta.get("std", 1.0) or 1.0)  # type: ignore[union-attr]
                bounds = p_meta.get("bounds", [p_meta.get("min"), p_meta.get("max")])  # type: ignore[union-attr]
                jitter = random.gauss(0.0, max(0.01, std * t))
                val = mean + jitter
                if isinstance(bounds, (list, tuple)) and len(bounds) == 2 and bounds[0] is not None and bounds[1] is not None:
                    val = max(float(bounds[0]), min(float(bounds[1]), val))
                sampled[p_k] = int(round(val)) if (isinstance(sampled.get(p_k), int) and not isinstance(sampled.get(p_k), bool)) else float(val)
            elif p_type in ("discrete", "discrete_distribution"):
                freqs = p_meta.get("frequencies", {})  # type: ignore[union-attr]
                if freqs and random.random() < min(0.8, t):
                    sampled[p_k] = random.choices(list(freqs.keys()), weights=[float(w) for w in freqs.values()], k=1)[0]

        return sampled


MIN_FREQUENCY_FLOOR: int = 1

# V218 W1: dolna granica success_rate dla SOP wypiekanych z MOTYWÓW (dyrektywa
# 2026-10-22): motyw musi się kończyć sukcesem w >= 75% niezależnych wystąpień.
MOTIF_MIN_SUCCESS_RATE: float = 0.75
MAX_SERIALIZED_SOP_BYTES: int = 2048
# A string-valued step parameter or outcome longer than its field budget is session payload
# (transcript blobs), not procedure structure: it is dropped from the record, never truncated.
SOP_PARAM_TEXT_BUDGET: int = 128
SOP_OUTCOME_TEXT_BUDGET: int = 160
SOP_MAX_PREDICATES: int = 4
SOP_BAKE_SOURCE = "sleep_baking"
SOP_BAKE_SOURCE_CODE: int = SOURCE_IDS[SOP_BAKE_SOURCE]
SOP_BAKE_ORIGIN = "sop_baker"
_BAKED_TEXT_MARKER_RE = re.compile(r"\[USER\]|\[ASSISTANT\]|\s\|\s")


def _clean_baked_text(value: Any, *, field_name: str, max_chars: int) -> str:
    """Normalize one SOP text field: collapse whitespace and strip raw-chat markers."""
    text = " ".join(str(value or "").split())
    cleaned = " ".join(_BAKED_TEXT_MARKER_RE.sub(" ", text).split())
    if len(cleaned) > max_chars:
        raise ValueError(
            f"SOP field {field_name!r} normalizes to {len(cleaned)} chars; budget is {max_chars}"
        )
    return cleaned


def _distill_sop_payload(procedure: StandardProcedure, sop_hash: str) -> dict[str, Any]:
    """Builds the compact deterministic SOP value: signature, step essence and stats only.

    Raw transcripts never reach the record: a string parameter/outcome that exceeds its field
    budget is session payload and is dropped. When the distilled record still exceeds the hard
    byte budget the bake fails loudly instead of truncating (deterministic strategy, no silent cut).
    """
    steps: list[dict[str, Any]] = []
    for index, step in enumerate(procedure.steps):
        params: dict[str, Any] = {}
        for key, value in sorted(step.parameters.items(), key=lambda item: str(item[0])):
            if isinstance(value, bool) or isinstance(value, (int, float)):
                params[str(key)] = value
                continue
            if not isinstance(value, str):
                continue
            if len(" ".join(value.split())) > SOP_PARAM_TEXT_BUDGET:
                continue
            params[str(key)] = _clean_baked_text(
                value, field_name=f"steps[{index}].parameters.{key}", max_chars=SOP_PARAM_TEXT_BUDGET
            )
        raw_outcome = " ".join(str(step.expected_outcome or "").split())
        outcome = (
            _clean_baked_text(
                raw_outcome, field_name=f"steps[{index}].expected_outcome", max_chars=SOP_OUTCOME_TEXT_BUDGET
            )
            if len(raw_outcome) <= SOP_OUTCOME_TEXT_BUDGET
            else ""
        )
        steps.append({
            "tool_name": _clean_baked_text(step.tool_name, field_name=f"steps[{index}].tool_name", max_chars=96),
            "parameters": params,
            "expected_outcome": outcome,
        })
    compact = {
        "sop_id": _clean_baked_text(procedure.procedure_id, field_name="procedure_id", max_chars=96),
        "name": _clean_baked_text(procedure.name, field_name="name", max_chars=192),
        "signature": _clean_baked_text(procedure.signature or "", field_name="signature", max_chars=320),
        "steps": steps,
        "step_count": len(steps),
        "success_rate": round(float(procedure.success_rate), 6),
        "invocations_count": int(procedure.invocations_count),
        "sop_hash": sop_hash,
        "status": "baked",
        "provenance_grade": resolve_provenance_grade(getattr(procedure, "provenance_grade", None)).value,
        "mean_free_energy_delta": round(float(procedure.mean_free_energy_delta or 0.0), 6),
        "popper_falsification_count": int(procedure.popper_falsification_count or 0),
        "beta_alpha": round(float(procedure.beta_alpha), 6),
        "beta_beta": round(float(procedure.beta_beta), 6),
        "beta_trials": int(procedure.beta_trials),
        "precondition_predicates": [
            _clean_baked_text(p, field_name="precondition_predicates", max_chars=64)
            for p in (procedure.precondition_predicates or [])[:SOP_MAX_PREDICATES]
        ],
        "postcondition_predicates": [
            _clean_baked_text(p, field_name="postcondition_predicates", max_chars=64)
            for p in (procedure.postcondition_predicates or [])[:SOP_MAX_PREDICATES]
        ],
        "latent_action_vector": [
            round(float(value), 3)
            for value in project_vector_orthonormal(
                np.asarray(procedure.latent_action_vector or [], dtype=np.float32), target_dim=32
            )
        ] if procedure.latent_action_vector else [],
        "metadata": {"origin": "sop_baker", "source": "sleep_baking"},
    }
    encoded_size = len(msgspec.json.encode(compact))
    if encoded_size > MAX_SERIALIZED_SOP_BYTES:
        raise ValueError(
            f"Distilled SOP {procedure.procedure_id!r} is {encoded_size} B; limit is "
            f"{MAX_SERIALIZED_SOP_BYTES} B; refusing to truncate"
        )
    stamp_epistemic_status(compact, resolve_epistemic_status(procedure.epistemic_status))
    return compact


def sop_vector_entry(procedure: StandardProcedure, *, sop_hash: str = "") -> tuple[MemoryRecord, str]:
    """Builds (MemoryRecord, embed_text) tuple for baked SOP embedding and retrieval."""
    sop_id = str(procedure.procedure_id or "")
    steps = procedure.steps or ()
    tool_sequence = " -> ".join(str(s.tool_name or "") for s in steps)
    signature = str(procedure.signature or tool_sequence)
    name = str(procedure.name or f"SOP {sop_id}")
    embed_text = (
        f"SOP {sop_id}: {name}. Sekwencja narzędzi: {tool_sequence}. "
        f"Sygnatura: {signature}. Procedura wypieczona przez konsolidacje snu ATLAS."
    )
    raw_sr = procedure.success_rate
    eff_hash = sop_hash or compute_canonical_sop_hash(procedure)
    sop_meta: dict[str, Any] = {"type": "baked_sop", "sop_hash": eff_hash}
    if raw_sr is None:
        sop_meta["missing_confidence_provenance"] = True
    record = MemoryRecord(
        subject=f"sop:procedure:{sop_id}",
        predicate="baked_sop",
        object=signature,
        confidence=resolve_confidence(raw_sr, default=MISSING_SOP_SUCCESS_RATE),
        timestamp=time.time(),
        is_state_variable=False,
        metadata=sop_meta,
    )
    return record, embed_text


_VOLATILE_STEP_PARAM_KEYS: frozenset[str] = frozenset({
    "session_id",
    "step_id",
    "timestamp",
    "ts",
    "request_id",
    "cid",
    "eid",
    "call_id",
})


def _strip_volatile_params(params: Mapping[str, object] | None) -> dict[str, object]:
    if not params:
        return {}
    return {
        str(k): v
        for k, v in sorted(params.items(), key=lambda kv: str(kv[0]))
        if str(k) not in _VOLATILE_STEP_PARAM_KEYS
    }


def compute_canonical_sop_hash(procedure: StandardProcedure) -> str:
    """Computes a stable SHA-256 hash over canonical SOP steps ignoring volatile session/step identifiers."""
    canonical_steps = []
    for step in procedure.steps or ():
        if isinstance(step, (ProcedureStep, TrajectoryStep)):
            t_name = str(step.tool_name or "")
            clean_p = _strip_volatile_params(step.parameters)
        elif hasattr(step, "tool_name"):
            t_name = str(getattr(step, "tool_name", "") or "")
            clean_p = _strip_volatile_params(getattr(step, "parameters", None))
        else:
            t_name = str(step)
            clean_p = {}
        canonical_steps.append({"tool_name": t_name, "parameters": clean_p})
    sop_repr = native_json.dumps_sorted_str(
        {
            "procedure_id": str(procedure.procedure_id),
            "signature": str(procedure.signature or ""),
            "steps": canonical_steps,
        },
        default=str,
    )
    return hashlib.sha256(sop_repr.encode("utf-8")).hexdigest()


def is_trivial_loop_procedure(actions: list[str]) -> bool:
    """V328-E: trywialna pętla A->A przy <3 zróżnicowanych krokach.

    True gdy sekwencja zawiera bezpośrednie samo-powtórzenie (A->A, tj. sąsiedni
    identyczny krok) ORAZ mniej niż 3 zróżnicowane akcje. Sekwencje bez
    samo-pętli (np. remember->recall->remember) NIE są trywialne.
    """
    if not actions or len(actions) < 2:
        return False
    seq = [str(a) for a in actions]
    has_self_loop = any(seq[i] == seq[i + 1] for i in range(len(seq) - 1))
    if not has_self_loop:
        return False
    return len(set(seq)) < 3


def compute_effective_min_frequency(
    sessions_count: int,
    alpha: float = 1.0,
    override: int | None = None,
    floor: int = MIN_FREQUENCY_FLOOR,
) -> int:
    """Calculates dynamic population frequency threshold based on log2(unique_sessions)."""
    if override is not None:
        return int(override)
    n = max(1, int(sessions_count))
    if alpha <= 0.0:
        return int(floor)
    return int(max(floor, math.ceil(alpha * math.log2(n))))


GENERIC_EXECUTION_TOOLS = {"bash", "terminal_run", "exec", "run_command", "terminal", "shell", "sh"}


def _resolve_tool_signature_token(t_name: str, params: Mapping[str, object] | None) -> str:
    """Disambiguates generic execution tools with their command/subcommand (e.g. bash[rm])."""
    base_name = str(t_name).strip()
    if base_name.lower() in GENERIC_EXECUTION_TOOLS and params:
        cmd = params.get("command") or params.get("cmd") or params.get("subcommand") or params.get("action")
        if isinstance(cmd, str) and cmd.strip():
            first_token = cmd.strip().split()[0].split("/")[-1]
            if first_token:
                return f"{base_name}[{first_token}]"
    return base_name


VERIFY_TOKEN_MARKERS: tuple[str, ...] = ("pytest", "ruff", "verify", "test")

class CanonicalTool(str):
    """V224 / G3: Zgodny ze stringiem token narzędzia wspierający dopasowanie bracketed e.g. bash[pytest]."""

    def __str__(self) -> str:
        if "[" in self and self.endswith("]"):
            return self.split("[", 1)[1][:-1].strip()
        return super().__str__()

    def startswith(self, prefix: Any, *args: Any, **kwargs: Any) -> bool:
        if super().startswith(prefix, *args, **kwargs):
            return True
        if "[" in self and self.endswith("]"):
            inner = self.split("[", 1)[1][:-1].strip()
            return inner.startswith(prefix, *args, **kwargs)
        return False

    def lower(self) -> "CanonicalTool":
        return CanonicalTool(super().lower())

def is_verification_token(token: Any) -> bool:
    t = str(token).lower()
    if "[" in t and t.endswith("]"):
        inner = t.split("[", 1)[1][:-1].strip()
        if any(inner.startswith(m) for m in VERIFY_TOKEN_MARKERS):
            return True
    return any(t.startswith(m) for m in VERIFY_TOKEN_MARKERS)

def necklace_rotations(seq: tuple[str, ...]) -> list[tuple[str, ...]]:
    return [seq[i:] + seq[:i] for i in range(len(seq))]

def necklace_class_id(seq: tuple[str, ...]) -> tuple[str, ...]:
    """Invariant klasy necklace: min-lex rotacja (identyczna dla każdej rotacji)."""
    return min(necklace_rotations(seq))

def necklace_canonical(seq: tuple[str, ...]) -> tuple[str, ...]:
    """Preferowana postać kanoniczna: rotacja kończąca się krokiem weryfikacyjnym."""
    rots = necklace_rotations(seq)
    verify_rots = [r for r in rots if is_verification_token(r[-1])]
    if verify_rots:
        return min(verify_rots)
    return min(rots)

def mine_motifs(
    collapsed_nodes: Sequence[CollapsedStepNode],
    window_sizes: tuple[int, ...] = (3, 4, 5),
) -> list[MinedMotif]:
    """MDL mining on RLE-collapsed typed trajectory steps."""
    tokens = [n.tool for n in collapsed_nodes]
    oks = [bool(n.success) for n in collapsed_nodes]
    n = len(tokens)
    classes: dict[tuple[str, ...], list[int]] = collections.OrderedDict()
    class_k: dict[tuple[str, ...], int] = {}
    for k in window_sizes:
        if k < 1 or n < k:
            continue
        for i in range(n - k + 1):
            if not oks[i + k - 1]:
                continue
            cid = necklace_class_id(tuple(tokens[i : i + k]))
            if cid not in classes:
                classes[cid] = []
                class_k[cid] = int(k)
            classes[cid].append(i)

    cand: list[tuple[tuple[str, ...], int, int, list[tuple[int, int]]]] = []
    for cid, starts in classes.items():
        k = class_k[cid]
        occurrences: list[tuple[int, int]] = []
        last_end = -1
        for i in sorted(set(starts)):
            if i >= last_end:
                occurrences.append((i, i + k))
                last_end = i + k
        if occurrences:
            cand.append((cid, k, len(starts), occurrences))
    cand.sort(key=lambda c: (-len(c[3]), c[1], c[0]))

    covered_by = {cid: {idx for s, e in occs for idx in range(s, e)} for cid, _k, _wc, occs in cand}
    survivors = [
        c
        for c in cand
        if not any(
            o is not c and o[1] < c[1] and len(o[3]) >= len(c[3]) and covered_by[c[0]] <= covered_by[o[0]]
            for o in cand
        )
    ]

    motifs: list[MinedMotif] = []
    claimed: set[int] = set()
    node_tuple = tuple(collapsed_nodes)
    for cid, k, win_cnt, raw_occ in survivors:
        occ = tuple((s, e) for (s, e) in raw_occ if not (set(range(s, e)) & claimed))
        if not occ:
            continue
        for s, e in occ:
            claimed.update(range(s, e))
        canonical = tuple(CanonicalTool(t) for t in necklace_canonical(cid))
        successful = sum(1 for s, e in occ if all(oks[s:e]))
        motifs.append(
            MinedMotif(
                tools=tuple(str(t) for t in canonical),
                k=int(k),
                signature="->".join(canonical),
                window_count=int(win_cnt),
                occurrence_count=len(occ),
                occurrences=occ,
                successful_occurrences=successful,
                success_rate=successful / max(1, len(occ)),
                occurrence_rows=tuple(node_tuple[s:e] for s, e in occ),
                first_end=int(occ[0][1]),
            )
        )
    motifs.sort(key=lambda m: (-m.occurrence_count, m.k, m.first_end, m.signature))
    return motifs

class SleepBaker:
    """Procedural sleep baker that consolidates action motifs from multi-turn trajectories into SOPs."""

    def __init__(
        self,
        min_frequency: int | None = None,
        min_success_rate: float = 0.7,
        alpha: float = 1.0,
    ):
        # V66 (§3A): `min_frequency` to NADPISANY próg (override) — gdy podany, jest
        # użyty co do wartości (exact value) i NIGDY nie jest nadpisywany przez
        # dynamikę populacyjną. Gdy None — próg liczony dynamicznie z liczby
        # unikalnych sesji w analizowanych trajektoriach (alpha = konfig).
        self.min_frequency = min_frequency
        self.alpha = float(alpha)
        self.min_success_rate = min_success_rate
        # Wsteczna kompatybilność: `effective_min_frequency` to próg faktycznie
        # użyty w ostatnim uruchomieniu konsolidacji (deterministyczny default = dno).
        self.effective_min_frequency: int = int(min_frequency) if min_frequency is not None else MIN_FREQUENCY_FLOOR
        self.baked_sops: dict[str, StandardProcedure] = {}
        # V328-E: twardy dedup po kanonicznym hashu — 0 powtórnych zapisów tego samego SOP.
        self._sop_write_hashes: set[str] = set()
        self.write_path: Any | None = None
        self.engine: Any | None = None
        self._lock = asyncio.Lock()
        self._base_dir: Path | None = None
        self._option_delta_matrix: np.ndarray = np.zeros((0, 32), dtype=np.float32)
        self._option_delta_index: dict[str, int] = {}
        self._option_delta_sig: tuple[Any, ...] | None = None

    def refresh_empirical_option_deltas(self, base_dir: (str | Path) | None = None) -> np.ndarray:
        """Computes C-contiguous (M, 32) empirical latent shifts Delta z_o from trajectories.parquet via Polars/Arrow."""
        if base_dir is not None:
            self._base_dir = Path(base_dir)
        eff_dir = self._base_dir
        if eff_dir is None and self.engine is not None:
            # HybridMemoryEngine gwarantuje .base_dir (engine.py, jawne pole Path | None)
            eff_dir = self.engine.base_dir
            if eff_dir is not None:
                self._base_dir = Path(eff_dir)
        pq_path = (Path(eff_dir) / "trajectories.parquet") if eff_dir is not None else None
        pq_sig: tuple[Any, ...] = ("none", 0, 0)
        if pq_path is not None and pq_path.is_file():
            st = pq_path.stat()
            pq_sig = (str(pq_path), int(st.st_mtime_ns), int(st.st_size))
        sop_ids = tuple(sorted(self.baked_sops.keys()))
        sig = (pq_sig, sop_ids)
        if sig == self._option_delta_sig and self._option_delta_matrix.shape[0] == len(sop_ids):
            return self._option_delta_matrix

        traj_sessions: list[tuple[list[str], np.ndarray]] = []
        if pq_path is not None and pq_path.is_file() and pq_path.stat().st_size > 0:
            try:
                df = pl.read_parquet(str(pq_path))
                if df.height >= 2 and "action_name" in df.columns and "latent_vector" in df.columns:
                    sort_cols = [c for c in ("session_id", "step_id") if c in df.columns]
                    if sort_cols:
                        df = df.sort(sort_cols)
                    # Kolumnowy odczyt Arrow: stringi trafiają do pętli jako str/None
                    # (semantyka obiektowa zachowana), wektory jako płaska Tablica + offsety
                    # (zero materializacji wierszy, zero per-wierszowych list).
                    sess_col = (
                        df["session_id"].to_arrow().to_numpy(zero_copy_only=False)
                        if "session_id" in df.columns
                        else np.full(df.height, "default", dtype=object)
                    )
                    act_col = (
                        df.select(
                            pl.col("action_name")
                            .fill_null("")
                            .cast(pl.String, strict=False)
                            .str.split_exact("[", 1)
                            .struct.field("field_0")
                            .str.strip_chars()
                            .str.to_lowercase()
                            .alias("action_name_norm")
                        )["action_name_norm"]
                        .to_arrow()
                        .to_numpy(zero_copy_only=False)
                    )
                    vec_arr = df["latent_vector"].to_arrow()
                    if isinstance(vec_arr, pa.ChunkedArray):
                        vec_arr = vec_arr.combine_chunks()
                    # pyarrow boundary: pa.fixed_shape_tensor extension wraps a fixed_size_list storage;
                    # unwrap before the type dispatch, else FixedShapeTensorArray has no .offsets/.values path.
                    if isinstance(vec_arr, pa.ExtensionArray):
                        vec_arr = vec_arr.storage
                    if pa.types.is_fixed_size_list(vec_arr.type):
                        vec_dim = int(vec_arr.type.list_size)
                        vec_flat = vec_arr.values.slice(
                            int(vec_arr.offset) * vec_dim, df.height * vec_dim
                        ).to_numpy(zero_copy_only=False)
                        vec_offsets = np.arange(df.height + 1, dtype=np.int64) * vec_dim
                    else:
                        vec_offsets = np.asarray(vec_arr.offsets.to_numpy(zero_copy_only=False), dtype=np.int64)
                        vec_flat = vec_arr.values.to_numpy(zero_copy_only=False)
                    vec_valid = vec_arr.is_valid().to_numpy(zero_copy_only=False)
                    cur_sid = None
                    cur_acts: list[str] = []
                    cur_vecs: list[np.ndarray] = []
                    for row_i in range(df.height):
                        sid_v, act_v = sess_col[row_i], act_col[row_i]
                        if vec_valid[row_i]:
                            _raw_v = np.asarray(vec_flat[vec_offsets[row_i]:vec_offsets[row_i + 1]], dtype=np.float32).ravel()
                            arr_v = (
                                np.asarray(project_vector_orthonormal(_raw_v, target_dim=32), dtype=np.float32)
                                if _raw_v.size > 32
                                else _raw_v
                            )  # Stiefel projection, never a silent [:32] cut
                        else:
                            arr_v = np.asarray(np.nan, dtype=np.float32).ravel()
                        if arr_v.size < 32:
                            arr_v = np.pad(arr_v, (0, 32 - arr_v.size))
                        if cur_sid is not None and sid_v != cur_sid:
                            if cur_vecs:
                                traj_sessions.append((cur_acts, np.stack(cur_vecs, axis=0)))
                            cur_acts = []
                            cur_vecs = []
                        cur_sid = sid_v
                        cur_acts.append(act_v)
                        cur_vecs.append(arr_v)
                    if cur_vecs:
                        traj_sessions.append((cur_acts, np.stack(cur_vecs, axis=0)))
            except (OSError, ValueError, RuntimeError, TypeError, pl.exceptions.PolarsError) as exc:
                log_event("l3_procedural", "DEBUG", "Empirical SOP delta parquet read skipped: %s", exc)

        n_sops = len(sop_ids)
        mat = np.zeros((n_sops, 32), dtype=np.float32)
        idx_map: dict[str, int] = {}
        for row_i, pid in enumerate(sop_ids):
            idx_map[pid] = row_i
            sop = self.baked_sops[pid]
            tools: list[str] = []
            for stp in (sop.steps or []):
                tname = str(stp.tool_name if isinstance(stp, (ProcedureStep, TrajectoryStep)) else stp)
                tok = tname.split("[", 1)[0].strip().lower()
                if tok:
                    tools.append(tok)
            if not tools and sop.signature:
                tools = [p.split("[", 1)[0].strip().lower() for p in str(sop.signature).split("->") if p.strip()]

            deltas: list[np.ndarray] = []
            if tools and traj_sessions:
                m_len = len(tools)
                for sess_acts, sess_vecs in traj_sessions:
                    t_len = len(sess_acts)
                    if m_len >= 2 and t_len >= m_len:
                        for pos in range(t_len - m_len + 1):
                            if sess_acts[pos : pos + m_len] == tools:
                                deltas.append(sess_vecs[pos + m_len - 1] - sess_vecs[pos])
                    if not deltas:
                        tool_set = set(tools)
                        for pos in range(1, t_len):
                            if sess_acts[pos] in tool_set:
                                deltas.append(sess_vecs[pos] - sess_vecs[pos - 1])
            vec_out: np.ndarray | None = None
            if deltas:
                mean_delta = np.mean(np.stack(deltas, axis=0), axis=0).astype(np.float32)
                nrm = float(np.linalg.norm(mean_delta))
                if nrm > 1e-6:
                    vec_out = (mean_delta / nrm).astype(np.float32)
            if vec_out is None and sop.latent_action_vector:
                raw_v = np.asarray(sop.latent_action_vector, dtype=np.float32).ravel()
                if raw_v.size > 32:
                    raw_v = np.asarray(project_vector_orthonormal(raw_v, target_dim=32), dtype=np.float32)
                if raw_v.size < 32:
                    raw_v = np.pad(raw_v, (0, 32 - raw_v.size))
                nrm = float(np.linalg.norm(raw_v))
                if nrm > 1e-6:
                    vec_out = (raw_v / nrm).astype(np.float32)
            if vec_out is None:
                dig = compute_blake3_digest(f"sop_option:{pid}:{sop.signature or ''}")
                seed_u32 = int(str(dig)[:8], 16)
                fb = np.random.default_rng(seed_u32).standard_normal(32).astype(np.float32)
                vec_out = (fb / max(1e-6, float(np.linalg.norm(fb)))).astype(np.float32)
            mat[row_i] = vec_out
            if is_active_status(resolve_epistemic_status(sop)):
                sop.latent_action_vector = [float(x) for x in vec_out]

        self._option_delta_matrix = np.ascontiguousarray(mat, dtype=np.float32)
        self._option_delta_index = idx_map
        self._option_delta_sig = sig
        return self._option_delta_matrix

    def get_option_delta_vector(self, procedure_id: str) -> np.ndarray | None:
        """Returns cached C-contiguous empirical option shift Delta z_o in R^32 (< 0.05 ms)."""
        pid = str(procedure_id or "").strip()
        if not pid:
            return None
        idx = self._option_delta_index.get(pid)
        if idx is None and pid in self.baked_sops:
            self.refresh_empirical_option_deltas(self._base_dir)
            idx = self._option_delta_index.get(pid)
        if idx is None or idx >= self._option_delta_matrix.shape[0]:
            return None
        return self._option_delta_matrix[idx]

    def count_unique_sessions(self, trajectories: Sequence[TrajectorySession]) -> int:
        """V66 (§3A): liczba unikalnych `session_id` w analizowanych trajektoriach."""
        sessions: set[str] = set()
        for item in trajectories or ():
            sid = str(item.session_id or "").strip()
            if sid:
                sessions.add(sid)
        return len(sessions)

    def resolve_min_frequency(self, trajectories: Sequence[TrajectorySession]) -> int:
        """Resolves effective minimum frequency threshold for the current trajectory batch."""
        effective = compute_effective_min_frequency(
            sessions_count=self.count_unique_sessions(trajectories),
            alpha=self.alpha,
            override=self.min_frequency,
        )
        self.effective_min_frequency = effective
        return effective

    def _extract_steps_and_sig(
        self, raw_steps: Sequence[ProcedureStep | TrajectoryStep | CollapsedStepNode | str]
    ) -> tuple[str, list[ProcedureStep]]:
        """Extracts canonical signature and normalized ``ProcedureStep`` sequence."""
        step_objs: list[ProcedureStep] = []
        tool_names: list[str] = []
        for step in raw_steps:
            if isinstance(step, CollapsedStepNode):
                if step.step is not None:
                    sig_tok = _resolve_tool_signature_token(step.step.tool_name, step.step.parameters)
                    step_objs.append(step.step)
                else:
                    sig_tok = _resolve_tool_signature_token(step.tool_name, step.parameters)
                    step_objs.append(ProcedureStep(tool_name=sig_tok, parameters=dict(step.parameters)))
                tool_names.append(sig_tok)
            elif isinstance(step, ProcedureStep):
                sig_tok = _resolve_tool_signature_token(step.tool_name, step.parameters)
                step_objs.append(step)
                tool_names.append(sig_tok)
            elif isinstance(step, TrajectoryStep):
                sig_tok = _resolve_tool_signature_token(step.tool_name, step.parameters)
                step_objs.append(ProcedureStep(tool_name=sig_tok, parameters=dict(step.parameters), step_id=step.step_id))
                tool_names.append(sig_tok)
            elif isinstance(step, str):
                step_objs.append(ProcedureStep(tool_name=step, parameters={}))
                tool_names.append(step)
            elif hasattr(step, "tool_name"):
                params = getattr(step, "parameters", None) or {}
                t_name = str(getattr(step, "tool_name", "unknown_tool"))
                sig_tok = _resolve_tool_signature_token(t_name, params)
                step_objs.append(ProcedureStep(tool_name=sig_tok, parameters=dict(params)))
                tool_names.append(sig_tok)
            else:
                log_event("l3_procedural", "WARNING", "Skipping unsupported trajectory step format: %s", type(step))
                continue
        return "->".join(tool_names), step_objs

    def _build_rich_steps(
        self,
        sample_steps: list[ProcedureStep],
        all_executions: list[list[ProcedureStep]],
    ) -> list[ProcedureStep]:
        """Constructs parameter distribution space (continuous Gaussian or discrete) across trajectory executions."""
        rich_steps: list[ProcedureStep] = []
        for s_idx, base_step in enumerate(sample_steps):
            collected_params: dict[str, list[Any]] = collections.defaultdict(list)
            for exec_seq in all_executions:
                if s_idx < len(exec_seq):
                    for p_k, p_v in exec_seq[s_idx].parameters.items():
                        collected_params[p_k].append(p_v)
            dist_space: dict[str, Any] = {}
            for p_k, val_list in collected_params.items():
                if not val_list:
                    continue
                numeric_vals = [float(v) for v in val_list if isinstance(v, (int, float)) and not isinstance(v, bool)]
                if len(numeric_vals) == len(val_list) and len(numeric_vals) > 0:
                    arr = np.asarray(numeric_vals, dtype=np.float64)
                    mean_v = float(np.mean(arr))
                    var_v = float(np.var(arr))
                    dist_space[p_k] = {
                        "type": "continuous_gaussian",
                        "mean": mean_v,
                        "variance": var_v,
                        "std": float(np.std(arr)),
                        "bounds": [float(np.min(arr)), float(np.max(arr))],
                    }
                else:
                    counts = collections.Counter(str(v) for v in val_list)
                    tot = len(val_list)
                    dist_space[p_k] = {
                        "type": "discrete_distribution",
                        "frequencies": {k: v / tot for k, v in counts.items()},
                        "cardinality": len(counts),
                    }
            # V191 (FILAR 5): Tłumienie termiczne determinizmu vs stochastyczności
            has_high_variance = False
            for p_meta in dist_space.values():
                if not p_meta:
                    continue
                if p_meta.get("type") == "continuous_gaussian":
                    if float(p_meta.get("variance", 0.0)) > 1e-4:
                        has_high_variance = True
                        break
                elif p_meta.get("type") == "discrete_distribution":
                    if int(p_meta.get("cardinality", 1)) > 1:
                        has_high_variance = True
                        break
            step_damping = 0.65 if has_high_variance else CANONICAL_CONSTANTS.importance_pin_threshold
            rich_steps.append(
                ProcedureStep(
                    tool_name=base_step.tool_name,
                    parameters=base_step.parameters,
                    expected_outcome=base_step.expected_outcome,
                    distribution_space=dist_space,
                    thermal_damping=step_damping,
                )
            )
        return rich_steps

    @staticmethod
    def _step_canonical_token(
        step: ProcedureStep | TrajectoryStep | CollapsedStepNode | str,
    ) -> tuple[str, bool, CollapsedStepNode]:
        """Extracts canonical tool token, execution success flag, and typed step node."""
        if isinstance(step, CollapsedStepNode):
            return step.tool, bool(step.success), step
        if isinstance(step, ProcedureStep):
            tok = _resolve_tool_signature_token(step.tool_name, step.parameters)
            return tok, True, CollapsedStepNode(
                tool=tok, tool_name=step.tool_name, success=True, parameters=dict(step.parameters), step=step
            )
        if isinstance(step, TrajectoryStep):
            tok = _resolve_tool_signature_token(step.tool_name, step.parameters)
            ok = bool(step.success)
            pstep = ProcedureStep(tool_name=tok, parameters=dict(step.parameters), step_id=step.step_id)
            return tok, ok, CollapsedStepNode(
                tool=tok, tool_name=step.tool_name, success=ok, parameters=dict(step.parameters), step=pstep
            )
        if isinstance(step, str):
            tok = _resolve_tool_signature_token(step, {})
            return tok, True, CollapsedStepNode(tool=tok, tool_name=step, success=True)
        t_name = str(getattr(step, "tool_name", "") or "unknown_tool")
        raw_p = getattr(step, "parameters", None)
        params = dict(raw_p) if raw_p else {}
        ok = bool(getattr(step, "success", True))
        tok = _resolve_tool_signature_token(t_name, params)
        return tok, ok, CollapsedStepNode(tool=tok, tool_name=t_name, success=ok, parameters=params)

    def run_length_dedup(
        self, steps: Sequence[ProcedureStep | TrajectoryStep | CollapsedStepNode | str]
    ) -> tuple[list[CollapsedStepNode], list[int]]:
        """Performs run-length encoding (RLE) collapse on repeated consecutive tool invocations."""
        collapsed: list[CollapsedStepNode] = []
        counts: list[int] = []
        for step in steps or ():
            token, ok, node = self._step_canonical_token(step)
            if collapsed and collapsed[-1].tool == token and collapsed[-1].success == ok:
                counts[-1] += 1
                collapsed[-1] = msgspec.structs.replace(collapsed[-1], repeat=counts[-1])
                continue
            collapsed.append(msgspec.structs.replace(node, tool=token, tool_name=token, success=ok, repeat=1))
            counts.append(1)
        return collapsed, counts

    def extract_motifs(
        self,
        steps: Sequence[ProcedureStep | TrajectoryStep | CollapsedStepNode | str],
        window_sizes: tuple[int, ...] = (3, 4, 5),
    ) -> list[MinedMotif]:
        """Mines repetitive action motifs across trajectory steps using Minimum Description Length (MDL)."""
        collapsed_nodes, _counts = self.run_length_dedup(steps)
        return mine_motifs(collapsed_nodes, window_sizes)

    def _group_trajectories(self, trajektorie: Sequence[TrajectorySession]) -> dict[str, dict[str, Any]]:
        grouped_stats: dict[str, dict[str, Any]] = collections.defaultdict(
            lambda: {"count": 0, "successes": 0, "sample_steps": [], "all_steps": [], "contexts": [], "sessions": []}
        )
        for item in trajektorie:
            raw_actions = item.steps or item.actions
            if not raw_actions:
                continue
            overall_success = bool(item.success)
            steps_success = True
            for s in raw_actions:
                _, steps_success, _ = self._step_canonical_token(s)
                if not steps_success:
                    break
            success = overall_success and steps_success
            context = item.context or "general"
            session_id = str(item.session_id or "").strip()
            sig, steps = self._extract_steps_and_sig(raw_actions)
            if not sig or len(steps) < 2 or len(steps) > 12:
                continue
            grouped_stats[sig]["count"] += 1
            if session_id:
                grouped_stats[sig]["sessions"].append(session_id)
            if success:
                grouped_stats[sig]["successes"] += 1
            if not grouped_stats[sig]["sample_steps"]:
                grouped_stats[sig]["sample_steps"] = steps
            grouped_stats[sig]["all_steps"].append(steps)
            grouped_stats[sig]["contexts"].append(context)
        return grouped_stats

    def _consolidate_motifs(
        self,
        trajektorie: Sequence[TrajectorySession],
        effective_min_freq: int,
        consolidated: list[StandardProcedure],
    ) -> None:
        motif_min_occ = max(MIN_FREQUENCY_FLOOR, int(effective_min_freq))
        motif_min_rate = max(float(self.min_success_rate), MOTIF_MIN_SUCCESS_RATE)
        full_sigs = {s.signature for s in consolidated if s.signature}
        baked_ids = {s.procedure_id for s in consolidated}
        motif_stats: dict[tuple[str, ...], dict[str, Any]] = collections.defaultdict(
            lambda: {"occurrences": 0, "successes": 0, "contexts": [], "occurrence_rows": (), "k": 0, "sessions": []}
        )
        for item in trajektorie or ():
            raw_actions = item.steps or item.actions
            if not raw_actions:
                continue
            session_success = bool(item.success)
            context = str(item.context or "general")
            session_id = str(item.session_id or "").strip()
            for motif in self.extract_motifs(raw_actions):
                key = motif.tools
                occ = int(motif.occurrence_count)
                if occ < 1:
                    continue
                st = motif_stats[key]
                st["occurrences"] += occ
                if session_id:
                    st["sessions"].append(session_id)
                if session_success:
                    st["successes"] += int(motif.successful_occurrences)
                st["contexts"].append(context)
                if not st["occurrence_rows"]:
                    st["occurrence_rows"] = motif.occurrence_rows
                    st["k"] = int(motif.k)
        for key, st in motif_stats.items():
            sig = "->".join(key)
            occ = int(st["occurrences"])
            if sig in full_sigs or occ < motif_min_occ:
                continue
            rate = st["successes"] / max(1, occ)
            if rate < motif_min_rate or is_trivial_loop_procedure([str(tok) for tok in key]):
                continue
            proc_hash = hashlib.sha256(sig.encode("utf-8")).hexdigest()[:8]
            proc_id = f"sop_{proc_hash}"
            if proc_id in baked_ids:
                continue
            rows = st["occurrence_rows"]
            _, sample_steps = self._extract_steps_and_sig(rows[0])
            all_exec = [self._extract_steps_and_sig(r)[1] for r in rows]
            h_val = int(hashlib.sha256(proc_id.encode("utf-8")).hexdigest()[:8], 16)
            rng_v = np.random.RandomState(h_val % (2**31)).randn(32).astype(np.float32)
            latent_arr = rng_v / (float(np.linalg.norm(rng_v)) + CANONICAL_CONSTANTS.numerical_eps)
            latent_v = [float(x) for x in latent_arr]
            pre_p = [sample_steps[0].tool_name] if sample_steps else []
            post_p = [sample_steps[-1].tool_name] if sample_steps else []
            sop = StandardProcedure(
                procedure_id=proc_id,
                name=f"SOP: {sig.replace('->', ' → ')}",
                steps=self._build_rich_steps(sample_steps, all_exec),
                success_rate=rate,
                invocations_count=occ,
                signature=sig,
                metadata={
                    "contexts": sorted(set(st["contexts"])),
                    "source_sessions": sorted(set(st.get("sessions", []))),
                    "motif": True,
                    "k": int(st["k"]),
                    "independent_occurrences": occ,
                },
                precondition_predicates=pre_p,
                postcondition_predicates=post_p,
                latent_action_vector=latent_v,
                mean_free_energy_delta=-0.42 if rate >= 0.8 else 0.10,
                popper_falsification_count=0,
                epistemic_status=EpistemicStatus.ACTIVE,
                provenance_grade=ProvenanceGrade.CORROBORATED_FACT if rate >= 0.8 else ProvenanceGrade.HYPOTHESIS,
            )
            self.baked_sops[proc_id] = sop
            consolidated.append(sop)

    def konsolidacja_sesji(self, trajektorie: Sequence[TrajectorySession]) -> list[StandardProcedure]:
        """Consolidates cross-session trajectories into verified Standard Operating Procedures."""
        effective_min_freq = self.resolve_min_frequency(trajektorie)
        grouped_stats = self._group_trajectories(trajektorie)
        consolidated: list[StandardProcedure] = []
        for sig, stats in grouped_stats.items():
            count = stats["count"]
            successes = stats["successes"]
            rate = successes / max(1, count)
            sample_steps = stats["sample_steps"]
            if len(sample_steps) < 2:
                continue
            if count >= effective_min_freq and rate >= self.min_success_rate:
                if is_trivial_loop_procedure(sig.split("->")):
                    continue
                proc_hash = hashlib.sha256(sig.encode("utf-8")).hexdigest()[:8]
                proc_id = f"sop_{proc_hash}"
                name = f"SOP: {sig.replace('->', ' → ')}"
                rich_steps = self._build_rich_steps(sample_steps, stats["all_steps"])
                h_val = int(hashlib.sha256(proc_id.encode("utf-8")).hexdigest()[:8], 16)
                rng_v = np.random.RandomState(h_val % (2**31)).randn(32).astype(np.float32)
                latent_arr = rng_v / (float(np.linalg.norm(rng_v)) + CANONICAL_CONSTANTS.numerical_eps)
                latent_v = [float(x) for x in latent_arr]
                pre_p = [sample_steps[0].tool_name] if sample_steps else []
                post_p = [sample_steps[-1].tool_name] if sample_steps else []
                sop = StandardProcedure(
                    procedure_id=proc_id,
                    name=name,
                    steps=rich_steps,
                    success_rate=rate,
                    invocations_count=count,
                    signature=sig,
                    metadata={
                        "contexts": sorted(set(stats["contexts"])),
                        "source_sessions": sorted(set(stats.get("sessions", []))),
                    },
                    precondition_predicates=pre_p,
                    postcondition_predicates=post_p,
                    latent_action_vector=latent_v,
                    mean_free_energy_delta=-0.42 if rate >= 0.8 else 0.10,
                    popper_falsification_count=0,
                    epistemic_status=EpistemicStatus.ACTIVE,
                    provenance_grade=ProvenanceGrade.CORROBORATED_FACT if rate >= 0.8 else ProvenanceGrade.HYPOTHESIS,
                )
                self.baked_sops[proc_id] = sop
                consolidated.append(sop)
        # --- V218 W1: wypiek SOP z MOTYWÓW (sub-trajektorii), nie z pełnej sig ---
        self._consolidate_motifs(trajektorie, effective_min_freq, consolidated)
        # V328-E: twardy dedup po kanonicznym hashu — 0 powtórnych SOP w batchu.
        seen_hashes: set[str] = set()
        unique: list[StandardProcedure] = []
        for sop in consolidated:
            chash = compute_canonical_sop_hash(sop)
            if chash in seen_hashes:
                continue
            seen_hashes.add(chash)
            unique.append(sop)
        return unique

    def falsify_procedure(self, procedure_id: str) -> bool:
        """Marks a procedure as falsified and increments falsification count under Popperian selection."""
        sop = self.baked_sops.get(procedure_id)
        if sop is not None:
            sop.popper_falsification_count += 1
            sop.epistemic_status = EpistemicStatus.FALSIFIED
            return True
        return False

    def hydrate_from_kv(self, kv_store: Any, prefix: str = "sop:procedure:", limit: int = 512) -> int:
        """V272 T2 (F-103/F-108): hydratacja baked_sops z KV `sop:procedure:*`.

        Append-only: rekordy z KV nie usuwają ani nie nadpisują SOP-ów wypieczonych
        w tej sesji (merge in-memory, zapis leniwy). Zwraca liczbę dołączonych SOP-ów.
        """
        if kv_store is None or not callable(getattr(kv_store, "list_prefix_keys_sync", None)):
            return 0
        try:
            keys = kv_store.list_prefix_keys_sync(prefix, limit=limit) or []
        except (sqlite3.Error, OSError, AttributeError) as exc:
            log_event("l3_procedural.sleep_baker", "DEBUG", "list_prefix_keys_sync failed for %s: %s", prefix, exc)
            return 0
        records: dict[str, Any] = {}
        getter = getattr(kv_store, "get_sync", None)
        if not callable(getter):
            legacy_get = getattr(kv_store, "get", None)
            if not callable(legacy_get) or inspect.iscoroutinefunction(legacy_get):
                log_event(
                    "l3_procedural.sleep_baker", "WARNING",
                    "hydrate_from_kv: kv_store has no synchronous getter; hydration skipped (async get -> coroutine poison)",
                )
                return 0
            getter = legacy_get
        for k in keys:
            try:
                val = getter(k)
            except (sqlite3.Error, OSError, KeyError, TypeError, AttributeError) as exc:
                log_event("l3_procedural.sleep_baker", "DEBUG", "kv getter skipped for %s: %s", k, exc)
                continue
            if asyncio.iscoroutine(val):
                val.close()
                log_event("l3_procedural.sleep_baker", "WARNING", "kv getter returned coroutine for %s; record skipped", k)
                continue
            if val is not None:
                records[str(k)] = val
        hydrated = hydrate_store_from_kv_records(records)
        merged = [(pid, sop) for pid, sop in hydrated.baked_sops.items() if pid not in self.baked_sops]
        for pid, sop in merged:
            self.baked_sops[pid] = sop
        # V328-E: SOP-y z KV są już zapisane — seed twardego dedupu po kanonicznym hashu.
        self._sop_write_hashes.update(
            compute_canonical_sop_hash(sop) for sop in hydrated.baked_sops.values()
        )
        if merged:
            log_event("l3_procedural", "INFO", "Procedural store hydrated %d SOPs from KV", len(merged))
        self._option_delta_sig = None
        return len(merged)

    async def bake_into_sop(
        self,
        procedure: StandardProcedure,
        kv_store: VerifiedKVStore | None = None,
        vector_store: Any | None = None,
        write_path: Any | None = None,
        engine: Any | None = None,
        ttt_layer: Any | None = None,
        jepa_buffer: Any | None = None,
        is_procedural_write: bool = True,
    ) -> ProceduralBakeReceipt:
        """Bakes a distilled StandardProcedure into KV store and vector index using live engine/write_path."""
        sop_hash = compute_canonical_sop_hash(procedure)
        sop_key = f"sop:procedure:{procedure.procedure_id}"
        eng = engine or self.engine
        kv = kv_store or getattr(eng, "kv", None)
        existing_record: Any = None
        if kv is not None:
            if callable(getattr(kv, "get_sync", None)):
                existing_record = kv.get_sync(sop_key)
            elif callable(getattr(kv, "get", None)):
                existing_record = kv.get(sop_key)
        persisted_hash = str((_unwrap_sop_payload(existing_record) or {}).get("sop_hash") or "")
        if not persisted_hash and callable(getattr(existing_record, "get", None)):
            persisted_hash = str((existing_record.get("metadata") or {}).get("sop_hash") or "")
        if persisted_hash == sop_hash:
            self._sop_write_hashes.add(sop_hash)
            return ProceduralBakeReceipt(
                status="noop_already_baked",
                procedure_id=procedure.procedure_id,
                kv_key=sop_key,
                skipped_count=1,
                persisted=False,
                details={
                    "sop_id": procedure.procedure_id,
                    "sop_hash": sop_hash,
                    "status": "noop_already_baked",
                    "dedup": "persisted_sop_hash",
                },
            )
        if sop_hash in self._sop_write_hashes:
            return ProceduralBakeReceipt(
                status="noop_already_baked",
                procedure_id=procedure.procedure_id,
                kv_key=sop_key,
                skipped_count=1,
                persisted=False,
                details={
                    "sop_id": procedure.procedure_id,
                    "sop_hash": sop_hash,
                    "status": "noop_already_baked",
                    "dedup": "canonical_hash_in_process",
                },
            )
        payload = _distill_sop_payload(procedure, sop_hash)
        rec = None
        if vector_store is not None:
            try:
                rec, _embed_text = sop_vector_entry(procedure, sop_hash=sop_hash)
            except (ValueError, TypeError, KeyError, AttributeError, RuntimeError) as exc:
                log_event("l3_procedural", "WARNING", "SOP vector prep failed for %s: %s", procedure.procedure_id, exc)
        if kv_store is not None:
            wp = write_path or self.write_path or getattr(eng, "write_path", None) or getattr(kv_store, "write_path", None)
            if wp is None:
                wp = EpistemicWritePath(
                    kv_store=kv_store, vector_store=vector_store, graph_store=getattr(eng, "graph", None),
                    ttt_layer=ttt_layer or getattr(eng, "ttt", None), jepa_buffer=jepa_buffer or getattr(eng, "latent", None),
                )
            proc_meta = {
                "type": "baked_sop", "sop_hash": sop_hash, "source": SOP_BAKE_SOURCE,
                "source_code": SOP_BAKE_SOURCE_CODE, "origin": SOP_BAKE_ORIGIN, "is_procedural_write": bool(is_procedural_write),
            }
            cmd = WriteCommand(
                key=sop_key, value=payload, confidence=procedure.success_rate, metadata=proc_meta,
                source_type=SOP_BAKE_SOURCE, reason="sleep_baking_sop_compilation",
                vector_record=rec, is_procedural_write=bool(is_procedural_write),
            )
            if getattr(kv_store, "db_path", "") == ":memory:" or not callable(getattr(wp, "write_command_async", None)):
                wp.write_command(cmd, vector_record=rec, is_procedural_write=bool(is_procedural_write))
            else:
                await wp.write_command_async(cmd, vector_record=rec, is_procedural_write=bool(is_procedural_write))
            payload["vector_registered"] = bool(vector_store is not None)
        elif vector_store is not None and rec is not None:
            wp = write_path or self.write_path or EpistemicWritePath(
                kv_store=None, vector_store=vector_store,
                ttt_layer=ttt_layer or getattr(eng, "ttt", None),
                jepa_buffer=jepa_buffer or getattr(eng, "latent", None),
            )
            wp.write_command(
                WriteCommand(
                    key=f"sop::{procedure.procedure_id}", value=payload, confidence=procedure.success_rate,
                    metadata={"type": "baked_sop", "sop_hash": sop_hash, "source": SOP_BAKE_SOURCE, "origin": SOP_BAKE_ORIGIN, "is_procedural_write": bool(is_procedural_write)},
                    source_type=SOP_BAKE_SOURCE, reason="sleep_baking_sop_compilation",
                    vector_record=rec, is_procedural_write=bool(is_procedural_write),
                ),
                vector_record=rec, is_procedural_write=bool(is_procedural_write),
            )
            payload["vector_registered"] = True
        async with self._lock:
            self.baked_sops[procedure.procedure_id] = procedure
            self._sop_write_hashes.add(sop_hash)
        return ProceduralBakeReceipt(
            status="ok",
            procedure_id=procedure.procedure_id,
            kv_key=sop_key,
            baked_count=1,
            procedure_ids=(procedure.procedure_id,),
            procedures=(procedure,),
            persisted=bool(kv_store is not None or vector_store is not None),
            details={**payload, "status": "ok", "steps_count": len(procedure.steps)},
        )

    async def auto_consolidate_and_bake(
        self,
        trajectories: Sequence[TrajectorySession],
        kv_store: VerifiedKVStore | None = None,
        skills_dir: (str | Path) | None = None,
        vector_store: Any | None = None,
        ttt_layer: Any | None = None,
        jepa_buffer: Any | None = None,
        allow_single_session_skill_export: bool = False,
        write_path: Any | None = None,
        engine: Any | None = None,
    ) -> ProceduralBakeReceipt:
        """Consolidates trajectory batches, deduplicates via canonical SHA-256 SOP hash and compiles SOP skills."""
        sops = self.konsolidacja_sesji(trajectories)
        sops = sorted(
            sops,
            key=lambda s: (
                float(getattr(s, "invocations_count", 1))
                * resolve_score(getattr(s, "success_rate", None), default=MISSING_SOP_SUCCESS_RATE, unit_interval=True)
                * float((getattr(s, "metadata", {}) or {}).get("mdl_compression_gain", 1.0) or 1.0)
            ),
            reverse=True,
        )[:5]
        item_receipts: list[ProceduralBakeReceipt] = []
        newly_baked_count = 0
        noop_count = 0
        eng = engine or self.engine
        for sop in sops:
            sop_hash = compute_canonical_sop_hash(sop)
            if kv_store is not None:
                kv_key = f"sop:procedure:{sop.procedure_id}"
                existing_raw = kv_store.get_sync(kv_key) if callable(getattr(kv_store, "get_sync", None)) else kv_store.get(kv_key)
                existing = _unwrap_sop_payload(existing_raw) or (existing_raw if hasattr(existing_raw, "get") else None)
                if existing and existing.get("sop_hash") == sop_hash:
                    async with self._lock:
                        self.baked_sops[sop.procedure_id] = sop
                        self._sop_write_hashes.add(sop_hash)
                    item_receipts.append(
                        ProceduralBakeReceipt(
                            status="noop_already_baked",
                            procedure_id=sop.procedure_id,
                            kv_key=kv_key,
                            skipped_count=1,
                            persisted=False,
                            details={**existing, "status": "noop_already_baked"},
                        )
                    )
                    noop_count += 1
                    continue

            baked = await self.bake_into_sop(
                sop,
                kv_store=kv_store,
                vector_store=vector_store,
                write_path=write_path,
                engine=eng,
                ttt_layer=ttt_layer,
                jepa_buffer=jepa_buffer,
                is_procedural_write=True,
            )
            if baked.status == "noop_already_baked":
                item_receipts.append(baked)
                noop_count += 1
                continue
            newly_baked_count += 1
            if skills_dir is not None and not allow_single_session_skill_export:
                baked = msgspec.structs.replace(
                    baked,
                    details={**baked.details, "skill_registered": False, "skill_export_skipped": "single_session_export_disabled"},
                )
            elif skills_dir is not None:
                try:
                    skill_rcpt = compile_and_register_sop(sop, hermes_skills_root=Path(skills_dir))
                    baked = msgspec.structs.replace(
                        baked,
                        skill_path=skill_rcpt.skill_path,
                        details={**baked.details, "skill_registered": True},
                    )
                except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                    log_event("l3_procedural", "WARNING", "Could not auto-compile skill for SOP %s: %s", sop.procedure_id, exc)
                    baked = msgspec.structs.replace(baked, details={**baked.details, "skill_registered": False})
            item_receipts.append(baked)
        kv_active_count = 0
        if kv_store is not None and callable(getattr(kv_store, "count_prefix_keys_sync", None)):
            kv_active_count = int(kv_store.count_prefix_keys_sync("sop:procedure:"))
        total_active = max(len(self.baked_sops), kv_active_count)
        return ProceduralBakeReceipt(
            status="ok",
            baked_count=newly_baked_count,
            skipped_count=noop_count,
            procedure_ids=tuple(r.procedure_id for r in item_receipts if r.procedure_id),
            procedures=tuple(item_receipts),
            persisted=newly_baked_count > 0,
            details={
                "sops_newly_baked": newly_baked_count,
                "sops_total_active": total_active,
                "sops_noop_skipped": noop_count,
            },
        )


# V272 T2 (F-108): hydratacja procedural store z KV — append-only migracja.
def _resolve_hydrated_sop_axes(
    payload: dict[str, Any],
    outer_meta: dict[str, Any],
    pre: list[str],
    post: list[str],
) -> tuple[EpistemicStatus, ProvenanceGrade]:
    """Resolve disjoint ``EpistemicStatus`` (lifecycle) and ``ProvenanceGrade`` (evidence)."""
    ep_status = EpistemicStatus.ACTIVE
    for candidate_map in (payload, outer_meta):
        try:
            st = record_epistemic_status(candidate_map)
        except ValueError:
            st = EpistemicStatus.ACTIVE
        if not is_active_status(st):
            ep_status = st
            break
        raw_st = str(candidate_map.get("status") or "").strip().lower()
        if raw_st:
            try:
                st_sub = resolve_epistemic_status(raw_st)
                if not is_active_status(st_sub):
                    ep_status = st_sub
                    break
            except ValueError as exc:
                log_event("l3_procedural.sleep_baker", "DEBUG", "Ignoring unmapped SOP status %r: %s", raw_st, exc)
    raw_grade = payload.get("provenance_grade") or outer_meta.get("provenance_grade")
    if not raw_grade:
        for candidate_map in (payload, outer_meta):
            for val in candidate_map.values():
                if isinstance(val, str) and val.strip().upper() in ("CORROBORATED", "CORROBORATED_FACT", "HYPOTHESIS", "VERIFIED"):
                    raw_grade = val
                    break
            if raw_grade:
                break
    if not (pre or post) or not raw_grade:
        grade = ProvenanceGrade.HYPOTHESIS
    elif str(raw_grade).strip().upper() == "VERIFIED":
        grade = ProvenanceGrade.CORROBORATED_FACT
    else:
        try:
            grade = resolve_provenance_grade(raw_grade, default=ProvenanceGrade.HYPOTHESIS)
        except ValueError:
            grade = ProvenanceGrade.HYPOTHESIS
    return ep_status, grade


def _decode_sop_json_safe(raw: str) -> dict[str, Any] | None:
    """Decodes SOP JSON via msgspec.json with strict=False repair for legacy unescaped control chars."""
    try:
        obj = msgspec.json.decode(raw.encode("utf-8"))
        return obj if isinstance(obj, dict) else None
    except (msgspec.DecodeError, ValueError, TypeError) as dec_err:
        log_event("l3_procedural.sleep_baker", "DEBUG", "msgspec SOP decode fallback to tolerant parser: %s", dec_err)
    try:
        repaired = json.loads(raw, strict=False)
        return repaired if isinstance(repaired, dict) else None
    except (ValueError, TypeError) as exc:
        log_event("l3_procedural.sleep_baker", "DEBUG", "Quarantined corrupt legacy SOP payload (%s)", exc)
        return None


def _unwrap_sop_payload(payload: dict[str, Any] | str | None) -> dict[str, Any] | None:
    """Normalizes a KV record into the flat SOP payload dict (handles SAGA envelopes)."""
    if isinstance(payload, str):
        payload = _decode_sop_json_safe(payload)
        if payload is None:
            return None
    if not hasattr(payload, "get"):
        return None
    inner = payload.get("value")
    if hasattr(inner, "get") and ("sop_id" in inner or "steps" in inner):
        return inner
    if isinstance(inner, str):
        parsed = _decode_sop_json_safe(inner)
        if parsed is not None:
            return parsed
        return None
    if "sop_id" in payload or "steps" in payload:
        return payload
    return None


# Boundary I/O: hydrates SleepBaker from SQLite KV JSON dict rows
def hydrate_store_from_kv_records(records: dict[str, dict[str, Any]]) -> SleepBaker:
    """Builds a SleepBaker from KV `sop:procedure:*` records (V272 T2 / F-108).

    Legacy SOPy bez kontraktów dostają status \"HYPOTHESIS\" — democja w-pamięci,
    ZERO usunięć (append-only); SOPy z kontraktami zachowują zapisany status.
    """
    store = SleepBaker()
    for key, raw in (records or {}).items():
        payload = _unwrap_sop_payload(raw)
        if payload is None:
            continue
        pid = str(payload.get("sop_id") or payload.get("procedure_id") or str(key).split(":")[-1])
        if not pid:
            continue
        try:
            pre = [str(p) for p in (payload.get("precondition_predicates") or [])]
            post = [str(p) for p in (payload.get("postcondition_predicates") or [])]
            outer_meta = (raw.get("metadata") if raw else None) or {}
            ep_status, prov_grade = _resolve_hydrated_sop_axes(payload, outer_meta, pre, post)
            steps: list[Any] = []
            for s in (payload.get("steps") or []):
                try:
                    steps.append(s if isinstance(s, ProcedureStep) else ProcedureStep.model_validate(s))
                except (ValueError, TypeError, KeyError) as exc:
                    log_event("l3_procedural.sleep_baker", "WARNING", "Skipping malformed SOP step for %s: %s", pid, exc)
                    continue
            merged_meta = dict(payload.get("metadata") or {})
            if outer_meta:
                merged_meta.update(outer_meta)
            sop = StandardProcedure(
                procedure_id=pid, name=str(payload.get("name") or pid),
                signature=payload.get("signature") or None, steps=steps,
                success_rate=resolve_score(payload.get("success_rate"), default=MISSING_SOP_SUCCESS_RATE, unit_interval=True),
                invocations_count=int(payload.get("invocations_count") or 0),
                precondition_predicates=pre, postcondition_predicates=post,
                latent_action_vector=[float(v) for v in (payload.get("latent_action_vector") or [])],
                mean_free_energy_delta=float(payload.get("mean_free_energy_delta") or 0.0),
                popper_falsification_count=int(payload.get("popper_falsification_count") or 0),
                epistemic_status=ep_status,
                provenance_grade=prov_grade,
                metadata=merged_meta,
                beta_alpha=float(payload.get("beta_alpha") if payload.get("beta_alpha") is not None else merged_meta.get("beta_alpha", SOP_BETA_PRIOR_ALPHA)),
                beta_beta=float(payload.get("beta_beta") if payload.get("beta_beta") is not None else merged_meta.get("beta_beta", SOP_BETA_PRIOR_BETA)),
                beta_trials=int(payload.get("beta_trials") if payload.get("beta_trials") is not None else merged_meta.get("beta_trials", 0)),
            )
            store.baked_sops[pid] = sop
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            log_event("l3_procedural.sleep_baker", "WARNING", "Skipping malformed SOP %s during hydration: %s", pid, exc)
            continue
    return store

