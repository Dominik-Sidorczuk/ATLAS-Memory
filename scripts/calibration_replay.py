#!/usr/bin/env python
"""Konsolowy wejście producenta kalibracji (V330-C F-09).

    python scripts/calibration_replay.py [ścieżka artefaktu]

Przelicza artefakt kalibracji bramek prefetch z REALNEJ telemetrii lakehouse
(``metrics.jsonl`` — bounded tail). Tryby:
  * refit pełny (dwie klasy, n >= próg) -> nowe progi pod bramką bounds;
  * fallback: artefakt stanu bazowego (zero opublikowanych progów, zero dryfu).
Na końcu weryfikuje artefakt bramką bounds i wypisuje raport JSON.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from atlas_memory.math import inference as refit_producer  # noqa: E402
from atlas_memory.math.inference import CalibrationEngine  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Replay producenta kalibracji (F-09).")
    parser.add_argument("artifact", nargs="?", default=None, help="ścieżka artefaktu (default: data root ~/.hermes/atlas)")
    parser.add_argument("--min-samples", type=int, default=refit_producer.MIN_CALIB_SAMPLES)
    parser.add_argument("--metrics", default=None, help="nadpisanie ścieżki metrics.jsonl")
    args = parser.parse_args()

    artifact_path = Path(args.artifact) if args.artifact else refit_producer.canonical_artifact_path()
    pairs, stats = refit_producer.read_calibration_pairs(args.metrics)
    print(json.dumps({"telemetry_stats": stats, "pairs_collected": len(pairs)}, indent=2, sort_keys=True))
    result = refit_producer.build_initial_artifact(artifact_path, min_samples=args.min_samples)
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    ok, violations = CalibrationEngine.validate_artifact(artifact_path)
    print(json.dumps({"bounds_guard": "PASS" if ok else f"FAIL: {violations}", "artifact": str(artifact_path)}))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
