"""Ring 5 (runtime): pure task_feedback payload normalisation (G8/G3 contract).

No controller state, no I/O (the single log_event call is an explicit evidence
surface), no reflection: every collaborator is passed in as an argument so the
helpers stay unit-testable against all four client payload dialects
(``{key}``, ``{record_key}``, ``{subject, predicate, value}`` triple, ``{subject}``
alone) without touching a live KV store.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

from atlas_memory.spec.paths import parse_bool
from atlas_memory.telemetry.logging_sink import log_event

DEFAULT_FEEDBACK_DELTA = 0.05

_TRUTHY_TOKENS = frozenset({"1", "true", "yes", "y", "success", "successful", "ok", "pass", "passed", "win"})
_FALSY_TOKENS = frozenset({"0", "false", "no", "n", "failure", "failed", "fail", "error", "adverse", "loss"})


def coerce_tri_state_bool(val: Any) -> bool | None:
    """Truthiness of client-supplied flags: bool/int pass through, strings are parsed
    against explicit token sets; anything unrecognised returns None (no silent guess)."""
    if val is None:
        return None
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    token = str(val).strip().lower()
    if not token:
        return None
    if token in _TRUTHY_TOKENS:
        return True
    if token in _FALSY_TOKENS:
        return False
    return None


def coerce_task_success(params: dict[str, Any]) -> bool:
    """Normalizes every client feedback dialect (task_success / success / outcome) into
    one bool. An unparseable value never silently flips the sign of the update."""
    for field_name in ("task_success", "success"):
        if field_name in params:
            parsed = coerce_tri_state_bool(params.get(field_name))
            if parsed is not None:
                return parsed
    outcome = params.get("outcome")
    if outcome is not None and str(outcome).strip():
        parsed = coerce_tri_state_bool(outcome)
        if parsed is not None:
            return parsed
    return True


def _wire_bool(val: Any, default: bool = False) -> bool:
    """One strict boolean read for every client dialect: recognised tri-state tokens
    (incl. "success"/"failed"), then the canonical parser ("on"/"off"), and only then
    the caller's default. An unparseable value never defaults to truthy."""
    parsed = coerce_tri_state_bool(val)
    if parsed is not None:
        return parsed
    return parse_bool(val, default)


def bool_flag(params: dict[str, Any], *names: str, default: bool = False) -> bool:
    """Strict OR over wire flags: an explicit falsy token ("false"/"0"/"no"/"off") and
    anything unparseable are False, so no boolean param can be smuggled in as truthy."""
    present = [name for name in names if name in params]
    if not present:
        return default
    return any(_wire_bool(params[name], default) for name in present)


def task_success_flag(params: dict[str, Any]) -> bool:
    """Strict boolean read of the task-success dialect for write paths (audit P1):
    explicit `task_success`/`success` win, otherwise `outcome`; a falsy wire token is
    False and so is anything unparseable — garbage never pushes confidence UP."""
    for field_name in ("task_success", "success"):
        if field_name in params:
            return _wire_bool(params.get(field_name), False)
    outcome = params.get("outcome")
    if outcome is not None and str(outcome).strip():
        return _wire_bool(outcome, False)
    return False


def coerce_feedback_delta(raw: Any, default: float = DEFAULT_FEEDBACK_DELTA) -> float:
    """Tolerant delta coercion for client payloads: numbers and numeric strings are
    accepted; garbage or non-finite values degrade to the canonical default instead of
    turning a valid feedback payload into an RPC error."""
    try:
        val = float(raw)
    except (TypeError, ValueError):
        log_event("server.controllers.memory", "WARNING", "[COG:FEEDBACK] unparseable delta %r -> default %.3f", raw, default)
        return default
    if not math.isfinite(val):
        log_event("server.controllers.memory", "WARNING", "[COG:FEEDBACK] non-finite delta %r -> default %.3f", raw, default)
        return default
    # The update direction is owned by task_success, so magnitude is what matters here.
    return abs(val)


def feedback_key_candidates(params: dict[str, Any]) -> tuple[str, tuple[str, ...]]:
    """Deterministic candidate keys over the four client payload dialects.

    Returns ``(primary_key, ordered_candidates)``; exact-key resolution wins over the
    composed triple, and the triple is only formed when every component is present.
    """
    subject = str(params.get("subject") or "").strip()
    predicate_value = params.get("value")
    key = str(params.get("key") or params.get("record_key") or subject or "").strip()
    triple = (
        f"{subject}:{str(params.get('predicate') or '').strip()}:{predicate_value}"
        if subject and predicate_value is not None and str(predicate_value).strip()
        else ""
    )
    candidates: list[str] = []
    for cand in (key, triple):
        if cand and cand not in candidates:
            candidates.append(cand)
    return key, tuple(candidates)


def resolve_feedback_record(
    get_sync: Callable[[str], dict[str, Any] | None] | None,
    candidates: tuple[str, ...],
    canonical_resolver: Callable[[str, Any, Any], str] | None,
    kv: Any,
    predicate: Any,
) -> tuple[str, dict[str, Any] | None]:
    """Resolves the first stored record: exact candidates first, then canonical
    predicate variants through the injected resolver (parity with get/atlas_get/delete)."""
    if not callable(get_sync):
        return "", None
    for cand in candidates:
        record = get_sync(cand)
        if record:
            return cand, record
    if not callable(canonical_resolver):
        return "", None
    for cand in candidates:
        alt = canonical_resolver(cand, kv, predicate)
        if not alt or alt == cand:
            continue
        record = get_sync(alt)
        if record:
            return alt, record
    return "", None


def feedback_noop_response(key: str, task_success: bool) -> dict[str, Any]:
    """Acknowledged no-op for feedback on an unknown record: honest (applied=False,
    explicit reason), never an RPC error the client would have to retry."""
    return {"status": "ok", "key": key, "applied": False, "reason": "key_not_found", "task_success": task_success}


def feedback_applied_response(
    key: str,
    previous_confidence: float,
    confidence: float,
    delta: float,
    task_success: bool,
) -> dict[str, Any]:
    """Success envelope of the closed-loop feedback update (applied=True + signed delta)."""
    return {
        "status": "ok",
        "key": key,
        "applied": True,
        "previous_confidence": previous_confidence,
        "confidence": confidence,
        "delta": delta,
        "task_success": task_success,
    }
