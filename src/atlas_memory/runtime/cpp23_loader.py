"""Ring 5 (runtime): C++23 Shared Library Compiler, Cache Manager & Loader."""
from __future__ import annotations

import ctypes
import fcntl
import hashlib
import math
import os
import shutil
import subprocess
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

from atlas_memory.math.cpp23.bridge import bind_native_lib, get_cpp23_lib
from atlas_memory.spec.paths import resolve_atlas_data_root
from atlas_memory.telemetry.logging_sink import log_event

CPP23_SO_PREFIX: str = "libatlas_sota2028_cpp23_"
# The advisory flock file is hidden: `.cpp23_compile.lock` inside the cache directory, shared by pruning and publication.
CPP23_CACHE_LOCK_NAME: str = ".cpp23_compile.lock"
CPP23_CACHE_LOCK_TIMEOUT_S: float = 120.0
# Full compiler stderr of the last failed build. COG log lines truncate `detail` to 240 chars,
# which is not enough to diagnose a toolchain mismatch (e.g. a g++ without <mdspan>), so the
# complete diagnostics are persisted next to the cache and exposed via `last_compile_diagnostics()`.
CPP23_COMPILE_DIAG_NAME: str = ".cpp23_last_compile_error.txt"


def _compiler_version(gpp_bin: str) -> str:
    """Returns the compiler banner for diagnostics; never raises."""
    try:
        res = subprocess.run([gpp_bin, "--version"], capture_output=True, text=True, check=False, timeout=15)
    except (OSError, subprocess.SubprocessError) as exc:
        return f"version unavailable: {exc}"
    return (res.stdout or res.stderr or "").strip().splitlines()[0] if (res.stdout or res.stderr) else "version unknown"


def _write_compile_diagnostics(out_so: Path, chunks: Sequence[str]) -> Path | None:
    """Persists the full compiler diagnostics next to the build target; returns the path on success."""
    diag_path = out_so.parent / CPP23_COMPILE_DIAG_NAME
    try:
        diag_path.write_text("\n".join(chunks) + "\n", encoding="utf-8")
    except OSError as exc:
        log_event("runtime.cpp23_loader", "DEBUG", "Cannot persist C++23 compile diagnostics: %s", exc)
        return None
    return diag_path


def last_compile_diagnostics() -> str:
    """Returns the full stderr of the last failed C++23 build (empty string when nothing was recorded)."""
    diag_path = resolve_atlas_data_root() / "cache" / CPP23_COMPILE_DIAG_NAME
    try:
        return diag_path.read_text(encoding="utf-8") if diag_path.is_file() else ""
    except OSError as exc:
        log_event("runtime.cpp23_loader", "DEBUG", "Cannot read C++23 compile diagnostics: %s", exc)
        return ""


def _cpp23_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "math" / "cpp23"


def _collect_cpp_source() -> str:
    cpp_dir = _cpp23_dir()
    parts: list[str] = []
    cpp_file = cpp_dir / "cpp23_kernels.cpp"
    if cpp_file.is_file():
        parts.append(cpp_file.read_text(encoding="utf-8"))
    for hpp in sorted(cpp_dir.glob("*.hpp")):
        parts.append(hpp.read_text(encoding="utf-8"))
    return "".join(parts)


def _key_bytes(source: str, flags: Sequence[str]) -> bytes:
    """Serializes the cache-key material: pure source when no flags are set, source plus tagged flags otherwise."""
    if not flags:
        return source.encode("utf-8")
    joined = "\x00".join(str(flag) for flag in flags)
    return source.encode("utf-8") + b"\x00atlas.cpp23.extra_flags\x00" + joined.encode("utf-8")


def cpp23_build_key(extra_flags: Sequence[str] = (), source: str = "") -> str:
    """Returns the cache key: the source hash when no flags are set, source+flags otherwise.

    Hashing only the source let a build with different `extra_flags` (march, defines,
    sanitizer, probe overrides) silently load a `.so` compiled with other flags. The
    flag-free case keeps the pure source hash so already published artifacts — and the
    production compile — stay byte-stable instead of being invalidated by this change.
    """
    flags = [str(flag) for flag in extra_flags]
    return hashlib.sha256(_key_bytes(source, flags)).hexdigest()[:16]


def _cache_lock_timeout_s() -> float:
    """Returns the flock wait bound, `ATLAS_CPP23_CACHE_LOCK_TIMEOUT_S` clamped to a positive range."""
    raw_env = os.environ.get("ATLAS_CPP23_CACHE_LOCK_TIMEOUT_S", "").strip()
    if not raw_env:
        return CPP23_CACHE_LOCK_TIMEOUT_S
    try:
        parsed = float(raw_env)
    except ValueError as exc:
        log_event(
            "runtime.cpp23_loader",
            "WARNING",
            "Ignoring non-numeric ATLAS_CPP23_CACHE_LOCK_TIMEOUT_S=%r: %s",
            raw_env,
            exc,
        )
        return CPP23_CACHE_LOCK_TIMEOUT_S
    if not math.isfinite(parsed) or parsed <= 0.0:
        log_event(
            "runtime.cpp23_loader",
            "WARNING",
            "Ignoring non-positive ATLAS_CPP23_CACHE_LOCK_TIMEOUT_S=%r (stays %.1fs)",
            raw_env,
            CPP23_CACHE_LOCK_TIMEOUT_S,
        )
        return CPP23_CACHE_LOCK_TIMEOUT_S
    return parsed


@contextmanager
def _cache_lock(cache_dir: Path, timeout_s: float | None = None) -> Iterator[bool]:
    """Serializes `.so` mutation across processes; yields True only while the exclusive flock is held."""
    lock_path = cache_dir / CPP23_CACHE_LOCK_NAME
    bound = _cache_lock_timeout_s() if timeout_s is None else float(timeout_s)
    deadline = time.monotonic() + bound
    fd: int = -1
    while True:
        try:
            candidate_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o644)
        except OSError as open_exc:
            log_event(
                "runtime.cpp23_loader",
                "WARNING",
                "Cannot open C++23 cache lock %s: %s",
                lock_path,
                open_exc,
            )
            yield False
            return
        try:
            fcntl.flock(candidate_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fd = candidate_fd
            break
        except OSError as busy_exc:
            os.close(candidate_fd)
            if time.monotonic() >= deadline:
                log_event(
                    "runtime.cpp23_loader",
                    "WARNING",
                    "C++23 cache lock %s busy for %.1fs (%s); skipping serialized .so work",
                    lock_path,
                    bound,
                    busy_exc,
                )
                yield False
                return
            time.sleep(0.05)
    try:
        yield True
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError as unlock_exc:
            log_event(
                "runtime.cpp23_loader",
                "WARNING",
                "Failed unlocking C++23 cache lock %s: %s",
                lock_path,
                unlock_exc,
            )
        os.close(fd)


def prune_stale_cpp23_artifacts(cache_dir: Path, keep_so: Path) -> int:
    """Deletes cached kernel `.so` files that do not match `keep_so`, serialized by flock.

    Without the lock a parallel process could unlink a `.so` between another process
    publishing it and dlopen-ing it, forcing redundant recompiles of the same key.
    """
    removed = 0
    with _cache_lock(cache_dir) as locked:
        if not locked:
            return 0
        for stale_so in sorted(cache_dir.glob(f"{CPP23_SO_PREFIX}*.so")):
            if stale_so.name == keep_so.name:
                continue
            try:
                stale_so.unlink(missing_ok=True)
                removed += 1
            except OSError as prune_exc:
                log_event(
                    "runtime.cpp23_loader",
                    "DEBUG",
                    "Could not remove stale .so %s: %s",
                    stale_so,
                    prune_exc,
                )
    if removed:
        log_event(
            "runtime.cpp23_loader",
            "DEBUG",
            "Pruned %d stale C++23 .so artifact(s) from %s (kept %s)",
            removed,
            cache_dir,
            keep_so.name,
        )
    return removed


def compile_cpp23_shared_lib(
    out_so: Path,
    extra_flags: Sequence[str] = (),
    timeout_s: float | None = None,
) -> subprocess.CompletedProcess[str]:
    """Compiles C++23 kernels into `out_so`, preferring `.pixi` g++ with system g++ fallback."""
    cpp_src_path = _cpp23_dir() / "cpp23_kernels.cpp"
    if timeout_s is not None:
        try:
            eff_timeout = float(timeout_s)
            if not math.isfinite(eff_timeout) or eff_timeout <= 0.0:
                raise ValueError(f"non-positive or non-finite timeout_s={timeout_s!r}")
        except (ValueError, TypeError) as exc:
            log_event(
                "runtime.cpp23_loader",
                "WARNING",
                "Invalid compile timeout_s=%r; falling back to 60.0s: %s",
                timeout_s,
                exc,
            )
            eff_timeout = 60.0
    else:
        raw_env_timeout = os.environ.get("ATLAS_CPP23_COMPILE_TIMEOUT_S", "60")
        try:
            parsed_timeout = float(raw_env_timeout)
            if not math.isfinite(parsed_timeout) or parsed_timeout <= 0.0:
                log_event(
                    "runtime.cpp23_loader",
                    "WARNING",
                    "Non-positive or non-finite ATLAS_CPP23_COMPILE_TIMEOUT_S=%r; falling back to 60.0s",
                    raw_env_timeout,
                )
                eff_timeout = 60.0
            else:
                eff_timeout = max(1.0, parsed_timeout)
        except (ValueError, TypeError) as exc:
            log_event(
                "runtime.cpp23_loader",
                "WARNING",
                "Invalid ATLAS_CPP23_COMPILE_TIMEOUT_S=%r; falling back to 60.0s: %s",
                raw_env_timeout,
                exc,
            )
            eff_timeout = 60.0
    candidates: list[str] = []
    for raw in (shutil.which("g++"), os.environ.get("CXX"), "/usr/bin/g++", "g++"):
        if raw and raw not in candidates:
            candidates.append(raw)
    last_res: subprocess.CompletedProcess[str] | None = None
    diag_chunks: list[str] = []
    for gpp_bin in candidates:
        cmd = [
            gpp_bin, "-std=c++23", "-O3", "-march=native",
            *list(extra_flags),
            "-shared", "-fPIC",
            f"-I{_cpp23_dir()}",
            str(cpp_src_path), "-o", str(out_so),
        ]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=eff_timeout)
        except subprocess.TimeoutExpired as exc:
            log_event("runtime.cpp23_loader", "WARNING", "C++23 compile timed out after %.1fs with %s", eff_timeout, gpp_bin)
            return subprocess.CompletedProcess(
                cmd,
                returncode=124,
                stdout=str(exc.stdout or ""),
                stderr=f"compile timeout after {eff_timeout:.1f}s",
            )
        last_res = res
        if res.returncode == 0 and out_so.is_file():
            return res
        log_event("runtime.cpp23_loader", "DEBUG", "C++23 compile failed with %s: %s", gpp_bin, res.stderr[:500])
        diag_chunks.append(
            f"=== compiler: {gpp_bin} ({_compiler_version(gpp_bin)}) ===\n"
            f"command: {' '.join(cmd)}\n"
            f"returncode: {res.returncode}\n"
            f"stderr:\n{res.stderr or '(empty)'}\n"
        )
    if last_res is None:
        raise RuntimeError("No C++23 compiler candidates available")
    diag_path = _write_compile_diagnostics(out_so, diag_chunks)
    if diag_path is not None:
        log_event("runtime.cpp23_loader", "DEBUG", "Full C++23 compile diagnostics written to %s", diag_path)
    return last_res


def ensure_loaded(
    *,
    force_recompile: bool = False,
    extra_flags: Sequence[str] = (),
) -> ctypes.CDLL | None:
    """Compiles (on build-key miss), caches, loads, and binds the C++23 kernel `.so`.

    `extra_flags` participates in the cache key, so a flag change (or a probe build
    carrying its own defines) never reuses a `.so` produced with a different toolchain
    configuration, and stale artifacts are pruned only under the cache flock.
    """
    existing = None if force_recompile else get_cpp23_lib()
    if existing is not None:
        return existing

    source = _collect_cpp_source()
    if not source:
        return None

    cache_dir = resolve_atlas_data_root() / "cache"
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
    except OSError as mkdir_exc:
        log_event(
            "runtime.cpp23_loader",
            "DEBUG",
            "Cannot create C++23 cache dir %s (%s); falling back to /tmp",
            cache_dir,
            mkdir_exc,
        )
        cache_dir = Path("/tmp")

    flags = tuple(str(flag) for flag in extra_flags)
    src_hash = cpp23_build_key(extra_flags=flags, source=source)
    so_path = cache_dir / f"{CPP23_SO_PREFIX}{src_hash}.so"

    prune_stale_cpp23_artifacts(cache_dir, keep_so=so_path)

    if so_path.is_file() and so_path.stat().st_size > 0 and not force_recompile:
        try:
            lib = ctypes.CDLL(str(so_path))
            return bind_native_lib(lib)
        except OSError as load_exc:
            log_event(
                "runtime.cpp23_loader",
                "DEBUG",
                "Failed loading cached C++23 .so %s: %s",
                so_path,
                load_exc,
            )

    tmp_so = cache_dir / f".tmp_cpp23_{os.getpid()}_{src_hash}.so"
    try:
        res = compile_cpp23_shared_lib(tmp_so, extra_flags=flags)
        if res.returncode == 0 and tmp_so.is_file():
            with _cache_lock(cache_dir) as locked:
                if locked:
                    os.replace(tmp_so, so_path)
                else:
                    log_event(
                        "runtime.cpp23_loader",
                        "WARNING",
                        "C++23 cache lock busy; publishing %s deferred to the peer holding it",
                        so_path.name,
                    )
                    tmp_so.unlink(missing_ok=True)
                    if not so_path.is_file():
                        return None
            lib = ctypes.CDLL(str(so_path))
            return bind_native_lib(lib)
        tmp_so.unlink(missing_ok=True)
        log_event("runtime.cpp23_loader", "WARNING", "C++23 kernel compilation failed: %s",
                  res.stderr[:500] if res.stderr else f"returncode={res.returncode}")
        return None
    except (OSError, RuntimeError, ValueError) as exc:
        tmp_so.unlink(missing_ok=True)
        log_event("runtime.cpp23_loader", "WARNING", "C++23 kernel compilation error: %s", exc)
        return None
    finally:
        try:
            if tmp_so.exists():
                tmp_so.unlink(missing_ok=True)
        except OSError as cleanup_exc:
            log_event(
                "runtime.cpp23_loader",
                "DEBUG",
                "Could not remove temporary .so %s: %s",
                tmp_so,
                cleanup_exc,
            )
