"""Ring 0 (spec): read-activity quiescence signal shared by read pipeline and sleep watcher.

Pure stdlib, zero IO, zero imports from higher rings (ring-0 purity contract).
"""
from __future__ import annotations

import time

_LAST_READ_MONO: float = 0.0
_ACTIVE_READS: int = 0


def mark_read_activity() -> None:
    """Mark the start of a read (recall/prefetch) in this process."""
    global _ACTIVE_READS, _LAST_READ_MONO
    _ACTIVE_READS += 1
    _LAST_READ_MONO = time.monotonic()


def mark_read_complete() -> None:
    """Mark the end of a read started by mark_read_activity (call exactly once from finally)."""
    global _ACTIVE_READS
    if _ACTIVE_READS > 0:
        _ACTIVE_READS -= 1


def reads_quiet(grace_s: float) -> bool:
    """True when no read is in flight and the last read ended at least grace_s ago."""
    return _ACTIVE_READS <= 0 and (time.monotonic() - _LAST_READ_MONO) >= float(grace_s)
