"""Ring 5 (runtime): pre-import thread-budget environment (V225 WIP, budget Threads<=36).

Side-effect at import time: enforce native 1-thread BLAS/polars/rayon/numba/arrow
caps (`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, etc.) so host
or pixi defaults (e.g., 6 threads/worker) cannot inflate worker-pool thread counts.
Imported as the FIRST atlas_memory import from the package __init__ so it lands
before numpy/polars/pyarrow/ORT load their native runtimes.

Explicit opt-out contract: set ``ATLAS_ALLOW_HOST_THREAD_ENV=1`` in the process
environment to preserve pre-existing host thread env variables via ``setdefault``
instead of overwriting them with ``1``.
"""
from __future__ import annotations

import os

THREAD_BUDGET_DEFAULTS: dict[str, str] = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "POLARS_MAX_THREADS": "1",
    "RAYON_NUM_THREADS": "1",
    "NUMBA_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "BLIS_NUM_THREADS": "1",
    "ARROW_NUM_THREADS": "1",
    "ARROW_IO_THREADS": "1",
    "TOKIO_WORKER_THREADS": "1",
    "LOKY_MAX_CPU_COUNT": "1",
}


def apply_thread_budget_defaults() -> None:
    """Force single-thread native budgets over host/pixi defaults unless ``ATLAS_ALLOW_HOST_THREAD_ENV=1``."""
    allow_host = os.environ.get("ATLAS_ALLOW_HOST_THREAD_ENV") == "1"
    for env_name, env_value in THREAD_BUDGET_DEFAULTS.items():
        if allow_host:
            os.environ.setdefault(env_name, env_value)
        else:
            os.environ[env_name] = env_value


apply_thread_budget_defaults()
