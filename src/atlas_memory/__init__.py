"""ATLAS Memory: 6-Ring DAG Cognitive Memory Architecture (spec -> math -> substrate -> cognition -> telemetry -> runtime)."""
from __future__ import annotations

import importlib
import sys
from typing import Any

# V362-F2 (ruff E402): budget watkow przeniesiony do runtime/thread_env.py jako
# side-effect importu — ustawiany przed ladowaniem bibliotek natywnych (semantyka dawna).
import atlas_memory.runtime.thread_env  # noqa: F401

try:
    import simsimd as _simsimd  # noqa: F401
except ImportError:
    _simsimd = None

from atlas_memory.runtime.boot import initialize_process_bindings
from atlas_memory.runtime.ipc_client import AtlasDaemonClient
from atlas_memory.spec import models as _spec_models
from atlas_memory.spec.models import (
    ActionPlan,
    CausalEdge,
    CausalPath,
    ConflictReport,
    ConsolidationStats,
    EpistemicSource,
    LatentState,
    MemoryRecord,
    PredictedTransition,
    WhatIfResult,
)
from atlas_memory.spec.protocols import emit_log_event

__version__ = "4.0.0"

sys.modules.setdefault("ATLAS_memory", sys.modules[__name__])
sys.modules.setdefault("atlas_memory.models", _spec_models)

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "HybridMemoryEngine": ("atlas_memory.cognition.engine", "HybridMemoryEngine"),
    "MemoryOrchestrator": ("atlas_memory.cognition.write_pipeline", "MemoryOrchestrator"),
    "AtlasDaemon": ("atlas_memory.runtime.daemon", "AtlasDaemon"),
    "AtlasDaemonClient": ("atlas_memory.runtime.ipc_client", "AtlasDaemonClient"),
    "AtlasMemoryProvider": ("atlas_memory.runtime.hermes_plugin", "AtlasMemoryProvider"),
    "compile_sop_to_skill": ("atlas_memory.cognition.sop_baker", "compile_sop_to_skill"),
    "register_in_hermes_environment": ("atlas_memory.cognition.sop_baker", "register_in_hermes_environment"),
    "compile_and_register_sop": ("atlas_memory.cognition.sop_baker", "compile_and_register_sop"),
    "ASTSafetyScanner": ("atlas_memory.cognition.sop_baker", "ASTSafetyScanner"),
    "SleepBaker": ("atlas_memory.cognition.sop_baker", "SleepBaker"),
    "StandardProcedure": ("atlas_memory.cognition.sop_baker", "StandardProcedure"),
    "ProcedureStep": ("atlas_memory.cognition.sop_baker", "ProcedureStep"),
    "MemoryAuditor": ("atlas_memory.cognition.sleep_pipeline", "MemoryAuditor"),
    "RetroCausalEngine": ("atlas_memory.math.causal", "RetroCausalEngine"),
    "ActiveSensingEngine": ("atlas_memory.cognition.active_sensing", "ActiveSensingEngine"),
    "PredictionCheck": ("atlas_memory.cognition.active_sensing", "PredictionCheck"),
    "PredictionError": ("atlas_memory.cognition.active_sensing", "PredictionError"),
    "OmniRouteShadowWorker": ("atlas_memory.cognition.active_sensing", "OmniRouteShadowWorker"),
    "TTTLayer": ("atlas_memory.math.ttt", "TTTLayer"),
    "JEPALatentBuffer": ("atlas_memory.math.dynamics", "JEPALatentBuffer"),
    "ArrowTrajectoryBuffer": ("atlas_memory.substrate.checkpoints", "ArrowTrajectoryBuffer"),
    "USearchVectorStore": ("atlas_memory.substrate.vector_index", "USearchVectorStore"),
    "OnnxDenseEncoder": ("atlas_memory.substrate.vector_index", "OnnxDenseEncoder"),
    "LadybugGraphStore": ("atlas_memory.substrate.graph_store", "LadybugGraphStore"),
    "VerifiedKVStore": ("atlas_memory.substrate.kv_wal", "VerifiedKVStore"),
    "SalienceDecayEngine": ("atlas_memory.math.optimization", "SalienceDecayEngine"),
    "EntityCanonicalizer": ("atlas_memory.spec.text", "EntityCanonicalizer"),
    "EntityEntry": ("atlas_memory.spec.text", "EntityEntry"),
    "PrefixCacheGuard": ("atlas_memory.substrate.hot_buffer", "PrefixCacheGuard"),
    "HermesSessionHook": ("atlas_memory.substrate.hot_buffer", "HermesSessionHook"),
    "SEARCH_MEMORY_SCHEMA": ("atlas_memory.runtime.hermes_tools", "SEARCH_MEMORY_SCHEMA"),
    "COMMIT_OBSERVATION_SCHEMA": ("atlas_memory.runtime.hermes_tools", "COMMIT_OBSERVATION_SCHEMA"),
    "create_hermes_tool_handlers": ("atlas_memory.runtime.hermes_tools", "create_hermes_tool_handlers"),
    "register_hermes_memory_tools": ("atlas_memory.runtime.hermes_tools", "register_hermes_memory_tools"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        mod_name, attr_name = _LAZY_EXPORTS[name]
        try:
            mod = importlib.import_module(mod_name)
            val = getattr(mod, attr_name)
            globals()[name] = val
            return val
        except ImportError as _err:
            emit_log_event("atlas_memory", "DEBUG", "Module unavailable", fields={"module": mod_name, "error": repr(_err)})
            raise AttributeError(f"module {__name__!r} attribute {name!r} unavailable: {_err}") from _err
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "__version__",
    "initialize_process_bindings",
    "HybridMemoryEngine",
    "MemoryOrchestrator",
    "AtlasDaemon",
    "AtlasDaemonClient",
    "AtlasMemoryProvider",
    "MemoryRecord",
    "EpistemicSource",
    "LatentState",
    "ActionPlan",
    "PredictedTransition",
    "ConflictReport",
    "ConsolidationStats",
    "CausalPath",
    "CausalEdge",
    "WhatIfResult",
    "compile_sop_to_skill",
    "register_in_hermes_environment",
    "compile_and_register_sop",
    "ASTSafetyScanner",
    "SleepBaker",
    "StandardProcedure",
    "ProcedureStep",
    "MemoryAuditor",
    "RetroCausalEngine",
    "ActiveSensingEngine",
    "PredictionCheck",
    "PredictionError",
    "OmniRouteShadowWorker",
    "TTTLayer",
    "JEPALatentBuffer",
    "ArrowTrajectoryBuffer",
    "USearchVectorStore",
    "OnnxDenseEncoder",
    "LadybugGraphStore",
    "VerifiedKVStore",
    "SalienceDecayEngine",
    "EntityCanonicalizer",
    "EntityEntry",
    "PrefixCacheGuard",
    "HermesSessionHook",
    "SEARCH_MEMORY_SCHEMA",
    "COMMIT_OBSERVATION_SCHEMA",
    "create_hermes_tool_handlers",
    "register_hermes_memory_tools",
]
