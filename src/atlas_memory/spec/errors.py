"""Ring 0 (spec): Typed Fail-Fast Error Hierarchy for ATLAS."""
from __future__ import annotations


class AtlasError(RuntimeError):
    """Base exception for all ATLAS memory subsystem errors."""


class AtlasTransportError(AtlasError):
    """Domain exception for UDS transport errors with explicit reason classification."""

    def __init__(self, reason: str, detail: str = "", code: int | None = None) -> None:
        msg = f"AtlasTransportError({reason}): {detail}"
        if code is not None:
            msg += f" [code={int(code)}]"
        super().__init__(msg)
        self.reason = reason
        self.detail = detail
        self.code = int(code) if code is not None else None


class EAVValidationError(ValueError):
    """Błąd walidacji klucza EAV w trybie ścisłym."""


class InvariantViolation(AtlasError):
    """Production invariant violated — survives `python -O` / `PYTHONOPTIMIZE=2`."""

    def __init__(
        self,
        module: str,
        name: str,
        observed: int = -1,
        expected: int = -1,
        hint: str = "",
    ) -> None:
        msg = f"InvariantViolation[{module}:{name}] observed={observed} expected={expected}"
        if hint:
            msg += f" — {hint}"
        super().__init__(msg)
        self.module = module
        self.name = name
        self.observed = int(observed)
        self.expected = int(expected)
        self.hint = hint


class HippoRAGPPRUnavailable(AtlasError):
    """Raised when HippoRAG 2 PPR execution fails in the forward retrieval path (zero silent fallback)."""


class EncoderUnavailableError(AtlasError):
    """Raised when required ONNX dense encoder artifacts or session cannot be initialized."""


class SafetyViolationError(AtlasError):
    """Raised when compiled procedural skill AST violates sandbox security rules."""

    def __init__(self, violations: list[str] | str) -> None:
        self.violations = [violations] if isinstance(violations, str) else list(violations)
        super().__init__(f"Skill AST safety violation(s): {self.violations}")


__all__ = [
    "AtlasError",
    "AtlasTransportError",
    "EAVValidationError",
    "EncoderUnavailableError",
    "HippoRAGPPRUnavailable",
    "InvariantViolation",
    "SafetyViolationError",
]
