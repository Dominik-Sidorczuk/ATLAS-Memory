"""Ring 0 (spec): Single Path Resolution Choke-Point & Pure Runtime Configuration Model.

Disk `.env` reading is forbidden in Ring 0 (`spec/`) and performed solely by `runtime/boot.py`
which passes parsed dictionaries into `AtlasConfig.from_env(env_dict=...)` / `reset_config(...)`.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

_CONFIG_OVERRIDE: "AtlasConfig" | None = None
_CONFIG_CACHE: "AtlasConfig" | None = None
_LAST_ENV_SNAPSHOT: tuple | None = None


def resolve_hermes_home(explicit: str | Path | None = None) -> Path:
    """Atomowy punkt resolucji katalogu domowego Hermes (priority: param > HERMES_HOME env > ~/.hermes)."""
    if explicit:
        return Path(explicit).expanduser()
    env = os.environ.get("HERMES_HOME", "")
    if env.strip():
        return Path(env).expanduser()
    return Path.home() / ".hermes"


def resolve_atlas_data_root(explicit: str | Path | None = None) -> Path:
    """Atomowy punkt resolucji katalogu substratu (priority: param > ATLAS_DIR env > HERMES_HOME/atlas)."""
    if explicit:
        return Path(explicit)
    env = os.environ.get("ATLAS_DIR", "")
    if env.strip():
        return Path(env)
    return resolve_hermes_home() / "atlas"


def resolve_default_socket_path() -> Path:
    env = os.environ.get("ATLAS_SOCKET_PATH", "").strip()
    if env:
        return Path(env).expanduser()
    return resolve_atlas_data_root() / "atlas.sock"


def resolve_default_pid_path() -> Path:
    env = os.environ.get("ATLAS_PID_PATH", "").strip()
    if env:
        return Path(env).expanduser()
    return resolve_atlas_data_root() / "atlas.pid"


def parse_bool(val: Any, default: bool = False) -> bool:
    """Robust, canonical boolean parser for environment variables and CLI inputs."""
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    s = str(val).strip().lower()
    if s in ("1", "true", "yes", "t", "on", "y", "enable", "enabled"):
        return True
    if s in ("0", "false", "no", "f", "off", "n", "disable", "disabled", "none", "stop"):
        return False
    return default


class AtlasConfig(BaseModel):
    """Canonical ATLAS runtime configuration model (pure Pydantic v2, zero disk I/O)."""

    ppr_tau_base: float = Field(
        default=40.0,
        description="V151.4: base PPR budget in ms — adaptive budget = max(tau_base, tau_base + gamma*ln(V+E))",
    )
    ppr_gamma: float = Field(
        default=8.0,
        description="V151.4: logarithmic PPR budget growth coefficient per graph size (V+E)",
    )
    ppr_budget_floor_ms: float = Field(
        default=200.0,
        description="V151.2: hard floor for the PPR budget in ms.",
    )
    axiom_theta_min: float = Field(
        default=0.05,
        description="V151.5: minimum sim(query_stems, axiom_stems) for axiom tunneling energy.",
    )
    knapsack_dedup_sim: float = Field(
        default=0.88,
        description="V151.6: semantic dedup threshold in pack_knapsack_01.",
    )
    ttt_lr: float = Field(
        default=0.05,
        description="V189: L0-TTT online adaptation learning rate (env: ATLAS_TTT_LR)",
    )
    ttt_weight_decay: float = Field(
        default=0.001,
        description="V189: L0-TTT online adaptation weight decay (env: ATLAS_TTT_WD)",
    )
    model_config = ConfigDict(arbitrary_types_allowed=True, validate_assignment=True)

    # --- System & IPC Paths ---
    socket_path: Path = Field(default_factory=resolve_default_socket_path)
    pid_path: Path = Field(default_factory=resolve_default_pid_path)
    hermes_home: Path = Field(default_factory=resolve_hermes_home)
    hermes_skills_dir: Path = Field(
        default_factory=lambda: Path(os.environ.get("HERMES_SKILLS_DIR") or (resolve_hermes_home() / "skills")),
    )

    # --- Storage & Backends ---
    ladybug_buffer_mb: int = Field(default=1024)
    vector_backend_config: Path = Field(
        default_factory=lambda: resolve_hermes_home() / "atlas" / "vector_backend.json",
    )
    embed_model_dir: Path = Field(
        default_factory=lambda: resolve_hermes_home() / "atlas" / "models" / "poldense68",
    )
    swallow_ledger_path: Path | None = Field(default=None)

    # --- Cognitive Retrieval & Fusion ---
    hipporag_enabled: bool = Field(default=False)
    hipporag_rm_enabled: bool = Field(default=False)
    ppr_backend: str = Field(default="igraph")
    enable_calibrated_thresholds: bool = Field(default=True)

    # --- Active Sensing, Shadow Worker & Synchronization ---
    shadow_rpc_enabled: bool = Field(default=True)
    shadow_worker_enabled: bool = Field(default=True)
    shadow_model: str = Field(default="auto/best-fast")
    omniroute_url: str = Field(default="http://127.0.0.1:8000/v1")
    sync_psk: str | None = Field(default=None)
    debug: bool = Field(default=False)
    mcts_trigger_keywords: tuple[str, ...] = Field(
        default=(
            "przyczyn", "skutek", "ryzyk", "modyfik", "usun", "usuń", "delete",
            "zmian", "architektur", "wpływ", "awari", "what_if", "causal", "epistemic",
        ),
    )
    mcts_simulations: int = Field(default=128, ge=16, le=1024)

    # API:reserved (Pydantic model_validator)
    @model_validator(mode="after")
    def _sync_paths_with_hermes_home(self) -> "AtlasConfig":
        default_base = resolve_hermes_home()
        if self.hermes_home != default_base:
            if self.socket_path == default_base / "atlas" / "atlas.sock":
                self.socket_path = self.hermes_home / "atlas" / "atlas.sock"
            if self.pid_path == default_base / "atlas" / "atlas.pid":
                self.pid_path = self.hermes_home / "atlas" / "atlas.pid"
            if self.vector_backend_config == default_base / "atlas" / "vector_backend.json":
                self.vector_backend_config = self.hermes_home / "atlas" / "vector_backend.json"
            if self.embed_model_dir == default_base / "atlas" / "models" / "poldense68":
                self.embed_model_dir = self.hermes_home / "atlas" / "models" / "poldense68"
            if self.hermes_skills_dir == default_base / "skills":
                self.hermes_skills_dir = self.hermes_home / "skills"
        return self

    @classmethod
    def from_env(
        cls,
        env_dict: dict[str, str] | None = None,
        **overrides: Any,
    ) -> "AtlasConfig":
        """Constructs AtlasConfig merging environment vars and explicit overrides (pure, zero disk I/O)."""
        source: dict[str, str] = dict(os.environ) if env_dict is None else dict(env_dict)

        hermes_home_raw = source.get("HERMES_HOME")
        hermes_home = Path(hermes_home_raw) if hermes_home_raw else resolve_hermes_home()

        atlas_dir_raw = source.get("ATLAS_DIR", "").strip()
        atlas_root = Path(atlas_dir_raw).expanduser() if atlas_dir_raw else (hermes_home / "atlas")

        socket_raw = source.get("ATLAS_SOCKET_PATH")
        socket_path = Path(socket_raw) if socket_raw else atlas_root / "atlas.sock"

        pid_raw = source.get("ATLAS_PID_PATH")
        pid_path = Path(pid_raw) if pid_raw else atlas_root / "atlas.pid"

        hermes_skills_raw = source.get("HERMES_SKILLS_DIR")
        hermes_skills = Path(hermes_skills_raw) if hermes_skills_raw else hermes_home / "skills"

        ladybug_raw = source.get("ATLAS_LADYBUG_BUFFER_MB") or source.get("ATLAS_KUZU_BUFFER_MB")
        try:
            ladybug_buffer = max(64, int(ladybug_raw)) if ladybug_raw else 1024
        except ValueError:
            ladybug_buffer = 1024

        vb_raw = source.get("ATLAS_VECTOR_CONFIG")
        vb_config = Path(vb_raw) if vb_raw else hermes_home / "atlas" / "vector_backend.json"

        model_raw = source.get("ATLAS_EMBED_MODEL_DIR")
        embed_dir = Path(model_raw) if model_raw else hermes_home / "atlas" / "models" / "poldense68"

        swallow_raw = source.get("ATLAS_SWALLOW_LEDGER")
        swallow_path = Path(swallow_raw) if swallow_raw else None

        hipporag_on = parse_bool(source.get("ATLAS_HIPPORAG"), default=False)
        hipporag_rm_on = parse_bool(source.get("ATLAS_HIPPORAG_RM"), default=False)
        ppr_engine = (source.get("ATLAS_PPR_BACKEND") or "igraph").strip().lower()
        calib_gate_on = parse_bool(source.get("ATLAS_ENABLE_CALIBRATED_THRESHOLDS"), default=True)

        shadow_rpc_on = parse_bool(source.get("ATLAS_SHADOW_RPC"), default=True)
        shadow_worker_on = parse_bool(source.get("ATLAS_SHADOW_WORKER"), default=True)
        shadow_model_str = (source.get("ATLAS_SHADOW_MODEL") or "auto/best-fast").strip()

        omni_url = (
            source.get("ATLAS_OMNIRROUTE_URL")
            or source.get("ATLAS_OMNIRUTE_URL")
            or "http://127.0.0.1:8000/v1"
        ).strip().rstrip("/")

        sync_key = source.get("ATLAS_SYNC_PSK")
        debug_mode = parse_bool(source.get("ATLAS_DEBUG"), default=False)

        ttt_lr_raw = source.get("ATLAS_TTT_LR")
        try:
            ttt_lr_val = float(ttt_lr_raw) if ttt_lr_raw is not None and str(ttt_lr_raw).strip() else 0.05
        except ValueError:
            ttt_lr_val = 0.05

        ttt_wd_raw = source.get("ATLAS_TTT_WD") or source.get("ATLAS_TTT_WEIGHT_DECAY")
        try:
            ttt_wd_val = float(ttt_wd_raw) if ttt_wd_raw is not None and str(ttt_wd_raw).strip() else 0.001
        except ValueError:
            ttt_wd_val = 0.001

        mcts_kw_raw = source.get("ATLAS_MCTS_KEYWORDS")
        mcts_keywords: tuple[str, ...] | None = None
        if mcts_kw_raw is not None and str(mcts_kw_raw).strip():
            mcts_keywords = tuple(k.strip().lower() for k in str(mcts_kw_raw).split(",") if k.strip())

        mcts_sims_raw = source.get("ATLAS_MCTS_SIMS")
        mcts_sims: int | None = None
        try:
            if mcts_sims_raw is not None and str(mcts_sims_raw).strip():
                mcts_sims = max(16, min(1024, int(mcts_sims_raw)))
        except ValueError:
            mcts_sims = None

        payload: dict[str, Any] = {
            "socket_path": socket_path,
            "pid_path": pid_path,
            "hermes_home": hermes_home,
            "hermes_skills_dir": hermes_skills,
            "ladybug_buffer_mb": ladybug_buffer,
            "vector_backend_config": vb_config,
            "embed_model_dir": embed_dir,
            "swallow_ledger_path": swallow_path,
            "hipporag_enabled": hipporag_on,
            "hipporag_rm_enabled": hipporag_rm_on,
            "ppr_backend": ppr_engine,
            "enable_calibrated_thresholds": calib_gate_on,
            "shadow_rpc_enabled": shadow_rpc_on,
            "shadow_worker_enabled": shadow_worker_on,
            "shadow_model": shadow_model_str,
            "omniroute_url": omni_url,
            "sync_psk": sync_key,
            "debug": debug_mode,
            "ttt_lr": ttt_lr_val,
            "ttt_weight_decay": ttt_wd_val,
        }
        if mcts_keywords is not None:
            payload["mcts_trigger_keywords"] = mcts_keywords
        if mcts_sims is not None:
            payload["mcts_simulations"] = mcts_sims
        payload.update(overrides)
        return cls(**payload)


def get_config() -> AtlasConfig:
    """Returns the singleton AtlasConfig instance, auto-refreshing when ATLAS/HERMES env vars mutate."""
    global _CONFIG_OVERRIDE, _CONFIG_CACHE, _LAST_ENV_SNAPSHOT
    if _CONFIG_OVERRIDE is not None:
        return _CONFIG_OVERRIDE

    env_snapshot = tuple(
        (k, os.environ[k]) for k in sorted(os.environ) if k.startswith(("ATLAS_", "HERMES_"))
    )
    if _CONFIG_CACHE is None or _LAST_ENV_SNAPSHOT != env_snapshot:
        _LAST_ENV_SNAPSHOT = env_snapshot
        _CONFIG_CACHE = AtlasConfig.from_env()
    return _CONFIG_CACHE


def reset_config(new_config: AtlasConfig | None = None) -> AtlasConfig:
    """Sets or clears an explicit configuration override (injected by runtime/boot.py or tests)."""
    global _CONFIG_OVERRIDE, _CONFIG_CACHE, _LAST_ENV_SNAPSHOT
    _CONFIG_OVERRIDE = new_config
    if new_config is None:
        _CONFIG_CACHE = None
        _LAST_ENV_SNAPSHOT = None
    return get_config()


def is_strict_write_trap_enabled() -> bool:
    """Checks whether `ATLAS_STRICT_WRITE_TRAP` enforcement is active."""
    return os.environ.get("ATLAS_STRICT_WRITE_TRAP", "1") == "1"
