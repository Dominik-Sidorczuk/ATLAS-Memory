"""Ring 1 (math): O(1) Streaming Concept-Drift Monitoring via river ADWIN/PageHinkley."""
from __future__ import annotations

import math
import threading

from river.drift import ADWIN, PageHinkley


class OnlineDriftMonitor:
    """Streaming online change-point detector over Free Energy and JEPA divergence."""

    def __init__(
        self,
        *,
        delta: float = 0.01,
        clock: int = 16,
        min_window_length: int = 5,
        grace_period: int = 10,
    ) -> None:
        self._fe_adwin = ADWIN(
            delta=float(delta),
            clock=int(clock),
            min_window_length=int(min_window_length),
            grace_period=int(grace_period),
        )
        self._jepa_adwin = ADWIN(
            delta=float(delta),
            clock=int(clock),
            min_window_length=int(min_window_length),
            grace_period=int(grace_period),
        )
        self._fe_ph = PageHinkley(min_instances=15, delta=0.005, threshold=15.0)
        self._lock = threading.Lock()
        self.samples_seen: int = 0
        self.drift_count: int = 0
        self.last_fe: float = 0.0
        self.last_jepa: float = 0.0

    def update(self, *, free_energy_f: float, jepa_divergence: float = 0.0) -> dict[str, bool | int]:
        """O(1) amortized stream update returning online drift status."""
        try:
            fe = float(free_energy_f)
            jd = float(jepa_divergence)
        except (TypeError, ValueError):
            fe = float("nan")
            jd = float("nan")
        with self._lock:
            if not (math.isfinite(fe) and math.isfinite(jd)):
                return {
                    "drift_detected": False,
                    "fe_drift": False,
                    "jepa_drift": False,
                    "drift_count": self.drift_count,
                    "samples_seen": self.samples_seen,
                    "skipped_nonfinite": True,
                }
            self.samples_seen += 1
            self.last_fe = fe
            self.last_jepa = jd

            self._fe_adwin.update(fe)
            self._jepa_adwin.update(jd)
            self._fe_ph.update(fe)

            fe_drift = bool(self._fe_adwin.drift_detected or self._fe_ph.drift_detected)
            jepa_drift = bool(self._jepa_adwin.drift_detected)
            drift = fe_drift or jepa_drift
            if drift:
                self.drift_count += 1
            return {
                "drift_detected": drift,
                "fe_drift": fe_drift,
                "jepa_drift": jepa_drift,
                "drift_count": self.drift_count,
                "samples_seen": self.samples_seen,
            }

    def snapshot(self) -> dict[str, int | float]:
        """Returns read-only telemetry summary without mutating detectors."""
        with self._lock:
            return {
                "samples_seen": self.samples_seen,
                "drift_count": self.drift_count,
                "last_fe": round(self.last_fe, 6),
                "last_jepa": round(self.last_jepa, 6),
            }


__all__ = ["OnlineDriftMonitor"]
