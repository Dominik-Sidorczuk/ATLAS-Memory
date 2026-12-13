"""Ring 5 (runtime): Declarative Topological Boot-DAG & Algebraic System Health Reducer."""
from __future__ import annotations

import collections
import os
import sqlite3
import time
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from enum import Enum
from typing import Any

from atlas_memory.spec.events import LifecycleEvent, make_eid
from atlas_memory.spec.protocols import (
    current_request_context,
    emit_typed_event,
    request_context_scope,
)
from atlas_memory.telemetry.logging_sink import log_event


class SubsystemTier(str, Enum):
    MANDATORY = "MANDATORY"
    OPTIONAL = "OPTIONAL"


class SubsystemStatus(str, Enum):
    READY = "READY"
    RECONCILING = "RECONCILING"
    DEGRADED = "DEGRADED"
    DISABLED = "DISABLED"
    FAILED = "FAILED"


@dataclass(frozen=True, slots=True)
class ComponentResult:
    name: str
    tier: SubsystemTier
    status: SubsystemStatus
    duration_ms: float
    detail: str = ""
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "tier": self.tier.value,
            "status": self.status.value,
            "duration_ms": round(self.duration_ms, 2),
            "detail": self.detail,
        }
        if self.error is not None:
            out["error"] = self.error
        return out


MountProbeReturn = SubsystemStatus | tuple[SubsystemStatus, str] | None


@dataclass(frozen=True, slots=True)
class ComponentSpec:
    name: str
    tier: SubsystemTier
    depends_on: tuple[str, ...]
    mount_fn: Callable[[dict[str, Any]], MountProbeReturn]
    probe_fn: Callable[[dict[str, Any]], MountProbeReturn] | None = None


@dataclass(frozen=True, slots=True)
class SystemHealth:
    status: SubsystemStatus
    components: tuple[ComponentResult, ...]
    mandatory_ready: int
    mandatory_total: int
    optional_disabled: int
    failed: tuple[str, ...]
    degraded: tuple[str, ...]
    reconciling: tuple[str, ...]
    total_duration_ms: float

    def to_boot_validation_dict(self, *, mnemosyne: dict[str, Any] | None = None) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "mandatory_ready": self.mandatory_ready,
            "mandatory_total": self.mandatory_total,
            "optional_disabled": self.optional_disabled,
            "failed_modules": list(self.failed),
            "degraded_modules": list(self.degraded),
            "reconciling_modules": list(self.reconciling),
            "total_duration_ms": round(self.total_duration_ms, 2),
            "components": [c.to_dict() for c in self.components],
            "modules": {
                c.name: {
                    "tier": c.tier.value,
                    "status": c.status.value,
                    "duration_ms": round(c.duration_ms, 2),
                    "detail": c.detail,
                    **({"error": c.error} if c.error else {}),
                }
                for c in self.components
            },
            "mnemosyne": dict(mnemosyne) if mnemosyne else {},
        }


def reduce_system_health(
    results: Sequence[ComponentResult],
    *,
    total_duration_ms: float | None = None,
) -> SystemHealth:
    """Pure algebraic reducer mapping component states to canonical SystemHealth."""
    comps = tuple(results)
    mandatory = [c for c in comps if c.tier == SubsystemTier.MANDATORY]
    optional = [c for c in comps if c.tier == SubsystemTier.OPTIONAL]

    has_mandatory_failed = any(c.status == SubsystemStatus.FAILED for c in mandatory)
    has_degraded_or_opt_failed = (
        any(c.status == SubsystemStatus.DEGRADED for c in mandatory)
        or any(c.status in (SubsystemStatus.FAILED, SubsystemStatus.DEGRADED) for c in optional)
    )
    has_reconciling = any(c.status == SubsystemStatus.RECONCILING for c in comps)

    if has_mandatory_failed:
        status = SubsystemStatus.FAILED
    elif has_degraded_or_opt_failed:
        status = SubsystemStatus.DEGRADED
    elif has_reconciling:
        status = SubsystemStatus.RECONCILING
    else:
        status = SubsystemStatus.READY

    mandatory_ready = sum(1 for c in mandatory if c.status == SubsystemStatus.READY)
    optional_disabled = sum(1 for c in optional if c.status == SubsystemStatus.DISABLED)
    # R5-1-T3: a DEGRADED component (MANDATORY tolerated under allow_degraded=True) belongs to
    # `degraded` only; errored non-degraded components stay in `failed`.
    failed = tuple(
        c.name for c in comps
        if c.status != SubsystemStatus.DEGRADED
        and (c.status == SubsystemStatus.FAILED or c.error is not None)
    )
    degraded = tuple(c.name for c in comps if c.status == SubsystemStatus.DEGRADED)
    reconciling = tuple(c.name for c in comps if c.status == SubsystemStatus.RECONCILING)
    tot_ms = float(total_duration_ms) if total_duration_ms is not None else sum(c.duration_ms for c in comps)

    return SystemHealth(
        status=status,
        components=comps,
        mandatory_ready=mandatory_ready,
        mandatory_total=len(mandatory),
        optional_disabled=optional_disabled,
        failed=failed,
        degraded=degraded,
        reconciling=reconciling,
        total_duration_ms=tot_ms,
    )


def update_component_status(
    health: SystemHealth,
    name: str,
    status: SubsystemStatus,
    detail: str,
    *,
    error: str | None = None,
    duration_ms: float | None = None,
) -> SystemHealth:
    """Pure update returning recomputed SystemHealth after post-listen worker completion."""
    updated: list[ComponentResult] = []
    for comp in health.components:
        if comp.name == name:
            updated.append(
                ComponentResult(
                    name=comp.name,
                    tier=comp.tier,
                    status=status,
                    duration_ms=float(duration_ms) if duration_ms is not None else comp.duration_ms,
                    detail=detail,
                    error=error,
                )
            )
        else:
            updated.append(comp)
    return reduce_system_health(updated, total_duration_ms=health.total_duration_ms)


def _unpack_status(raw: MountProbeReturn, default_status: SubsystemStatus = SubsystemStatus.READY) -> tuple[SubsystemStatus, str]:
    if raw is None:
        return default_status, ""
    if isinstance(raw, SubsystemStatus):
        return raw, ""
    if isinstance(raw, tuple) and len(raw) == 2:
        st, det = raw
        if not isinstance(st, SubsystemStatus):
            raise TypeError(f"Expected SubsystemStatus, got {type(st).__name__}")
        return st, str(det or "")
    raise TypeError(f"Invalid component hook return value: {raw!r}")


class BootGraph:
    """Declarative acyclic boot dependency graph executing mount -> probe deterministically."""

    def __init__(self) -> None:
        self._specs: dict[str, ComponentSpec] = {}
        self._order_added: list[str] = []

    def add(self, spec: ComponentSpec) -> None:
        if spec.name in self._specs:
            raise ValueError(f"Duplicate BootDAG component: {spec.name!r}")
        self._specs[spec.name] = spec
        self._order_added.append(spec.name)

    def topological_order(self) -> list[ComponentSpec]:
        """Validates dependency existence & acyclicity via Kahn's algorithm before any execution."""
        in_degree: dict[str, int] = {name: 0 for name in self._order_added}
        dependents: dict[str, list[str]] = collections.defaultdict(list)
        for name in self._order_added:
            spec = self._specs[name]
            for dep in spec.depends_on:
                if dep not in self._specs:
                    raise ValueError(f"BootDAG component {name!r} depends on unknown component {dep!r}")
                dependents[dep].append(name)
                in_degree[name] += 1

        queue: collections.deque[str] = collections.deque(
            name for name in self._order_added if in_degree[name] == 0
        )
        ordered: list[ComponentSpec] = []
        while queue:
            cur = queue.popleft()
            ordered.append(self._specs[cur])
            for nxt in dependents[cur]:
                in_degree[nxt] -= 1
                if in_degree[nxt] == 0:
                    queue.append(nxt)

        if len(ordered) != len(self._order_added):
            cycle_nodes = [n for n, deg in in_degree.items() if deg > 0]
            raise ValueError(f"BootDAG dependency cycle detected involving: {cycle_nodes}")
        return ordered

    def run(
        self,
        ctx: dict[str, Any] | None = None,
        *,
        allow_degraded: bool = False,
        emit_logs: bool = True,
    ) -> tuple[SystemHealth, dict[str, Any]]:
        """Executes validated topological DAG and returns algebraic SystemHealth + context."""
        order = self.topological_order()
        state: dict[str, Any] = ctx if ctx is not None else {}
        results: list[ComponentResult] = []
        t_boot_start = time.perf_counter()

        cur_ctx = current_request_context()
        scope = (
            request_context_scope(session_id="boot")
            if cur_ctx.cid in ("", "00000000")
            else nullcontext()
        )
        with scope:
            active_ctx = current_request_context()
            for spec in order:
                t0 = time.perf_counter()
                status = SubsystemStatus.READY
                detail = ""
                err_str: str | None = None

                try:
                    m_status, m_detail = _unpack_status(spec.mount_fn(state))
                    status = m_status
                    detail = m_detail
                    if spec.probe_fn is not None and status not in (SubsystemStatus.FAILED, SubsystemStatus.DISABLED):
                        p_status, p_detail = _unpack_status(spec.probe_fn(state), default_status=status)
                        status = p_status
                        if p_detail:
                            detail = p_detail
                except (sqlite3.Error, RuntimeError, OSError, ValueError, TypeError, KeyError, AttributeError, ImportError) as exc:
                    status = SubsystemStatus.FAILED
                    err_str = f"{type(exc).__name__}: {exc}"
                    detail = err_str
                    log_event(
                        "runtime.boot_dag",
                        "ERROR" if spec.tier == SubsystemTier.MANDATORY else "WARNING",
                        "[BOOT:DAG] component=%s mount/probe exception: %s",
                        spec.name,
                        err_str,
                    )

                dur_ms = (time.perf_counter() - t0) * 1000.0

                if spec.tier == SubsystemTier.MANDATORY and status == SubsystemStatus.FAILED:
                    if not allow_degraded:
                        if emit_logs:
                            emit_typed_event(
                                LifecycleEvent(
                                    eid=make_eid(),
                                    cid=active_ctx.cid,
                                    pid=os.getpid(),
                                    session_id=active_ctx.session_id,
                                    subsystem="runtime.boot_dag",
                                    level="error",
                                    component=spec.name,
                                    tier=spec.tier.value,
                                    status=SubsystemStatus.FAILED.value,
                                    outcome="failed",
                                    duration_ms=round(dur_ms, 3),
                                    detail=detail,
                                    error=err_str or detail,
                                    mono_ns=time.monotonic_ns(),
                                    epoch_s=round(time.time(), 3),
                                )
                            )
                        raise RuntimeError(
                            f"Fail-Closed BootDAG aborted at mandatory component '{spec.name}': {err_str or detail}"
                        )
                    status = SubsystemStatus.DEGRADED
                    if not err_str:
                        err_str = detail or "mandatory_failed_allow_degraded"

                res = ComponentResult(
                    name=spec.name,
                    tier=spec.tier,
                    status=status,
                    duration_ms=dur_ms,
                    detail=detail,
                    error=err_str,
                )
                results.append(res)
                if emit_logs:
                    lvl = (
                        "WARNING"
                        if status in (SubsystemStatus.DEGRADED, SubsystemStatus.FAILED)
                        else "INFO"
                    )
                    emit_typed_event(
                        LifecycleEvent(
                            eid=make_eid(),
                            cid=active_ctx.cid,
                            pid=os.getpid(),
                            session_id=active_ctx.session_id,
                            subsystem="runtime.boot_dag",
                            level=lvl.lower(),
                            component=res.name,
                            tier=res.tier.value,
                            status=res.status.value,
                            outcome="failed" if res.status == SubsystemStatus.FAILED else "ok",
                            duration_ms=round(res.duration_ms, 3),
                            detail=res.detail,
                            error=res.error or "",
                            mono_ns=time.monotonic_ns(),
                            epoch_s=round(time.time(), 3),
                        )
                    )

            total_ms = (time.perf_counter() - t_boot_start) * 1000.0
            health = reduce_system_health(results, total_duration_ms=total_ms)
            if emit_logs:
                summary_lvl = "WARNING" if health.status in (SubsystemStatus.DEGRADED, SubsystemStatus.FAILED) else "INFO"
                emit_typed_event(
                    LifecycleEvent(
                        eid=make_eid(),
                        cid=active_ctx.cid,
                        pid=os.getpid(),
                        session_id=active_ctx.session_id,
                        subsystem="runtime.boot_dag",
                        level=summary_lvl.lower(),
                        component="system_health",
                        tier="SYSTEM",
                        status=health.status.value,
                        outcome="failed" if health.status == SubsystemStatus.FAILED else "ok",
                        duration_ms=round(health.total_duration_ms, 3),
                        detail=(
                            f"mandatory={health.mandatory_ready}/{health.mandatory_total} "
                            f"optional_disabled={health.optional_disabled} reconciling={len(health.reconciling)}"
                        ),
                        error=",".join(health.failed),
                        mono_ns=time.monotonic_ns(),
                        epoch_s=round(time.time(), 3),
                    )
                )
            return health, state
