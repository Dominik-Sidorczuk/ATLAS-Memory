"""Fala 1 konsolidacji scripts/ -> atlas_ds (2026-12-08).

Bramka RED->GREEN: (1) P0 — atlas_backup_audit NIGDY nie otwiera bazy źródłowej
w trybie RW (checkpoint usunięty; kopia przez Online Backup API na mode=ro);
(2) porty zdolności legacy: HEXAD, paradoks Simpsona, HHI, KS-2samp, MI-binned
(stats_core / agi_eval) oraz sekcje census: objaśnienia per kolumna,
missingness wg zdarzenia, mediany per PID, kolumny stałe (census.py).
Jeśli te testy czerwone, usunięcie plików legacy w tym samym commicie jest
ZABRONIONE (Fala 2).
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "scripts"))


def test_backup_audit_never_checkpoints_readonly_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import atlas_backup_audit

    source = tmp_path / "atlas_audit.db"
    with sqlite3.connect(source) as conn:
        conn.execute("CREATE TABLE state_audit_log (id INTEGER PRIMARY KEY, payload TEXT)")
        conn.execute("INSERT INTO state_audit_log(payload) VALUES ('preserve')")
    source.chmod(0o444)

    monkeypatch.setattr(atlas_backup_audit, "daemon_lock_active", lambda: (False, "inactive"))
    real_connect = sqlite3.connect
    source_attempts: list[tuple[str, bool]] = []

    def guarded_connect(database: object, *args: object, **kwargs: object) -> sqlite3.Connection:
        db = str(database)
        is_source = db == str(source) or db.startswith(f"file:{source}?")
        if is_source:
            uri = bool(kwargs.get("uri", False))
            source_attempts.append((db, uri))
            assert uri and "mode=ro" in db, f"source must be opened read-only, got {db!r}"
        return real_connect(database, *args, **kwargs)

    monkeypatch.setattr(atlas_backup_audit.sqlite3, "connect", guarded_connect)
    target = tmp_path / "backup.db"
    atlas_backup_audit.backup_audit_database(source, target, checkpoint=True)

    assert source_attempts, "expected the Online Backup API to read the source"
    assert all(uri and "mode=ro" in db for db, uri in source_attempts)
    assert target.exists() and target.stat().st_size > 0
    with real_connect(f"file:{target}?mode=ro", uri=True) as conn:
        assert conn.execute("SELECT payload FROM state_audit_log").fetchone() == ("preserve",)



def test_two_group_nonparametric_detects_shift() -> None:
    from atlas_ds.stats_core import two_group_nonparametric

    rng = np.random.default_rng(7)
    a = rng.normal(0.0, 1.0, size=120)
    b = rng.normal(1.5, 1.0, size=120)
    out = two_group_nonparametric(a, b)
    assert out["status"] == "ok"
    assert out["mann_whitney_p"] < 1e-6
    assert out["ks_stat"] > 0.3
    assert out["cliffs_delta"] > 0.5
    assert out["rank_biserial"] > 0.4


def test_two_group_nonparametric_insufficient_data() -> None:
    from atlas_ds.stats_core import two_group_nonparametric

    out = two_group_nonparametric(np.array([1.0]), np.array([2.0]))
    assert out["status"] == "insufficient_data"


def test_simpsons_paradox_check_reverses_on_aggregation() -> None:
    from atlas_ds.stats_core import simpsons_paradox_check

    # 3 groups: within each group X,Y positively correlated, but group means flip sign.
    rng = np.random.default_rng(11)
    xs, ys, gs = [], [], []
    for g, mu in zip((0, 1, 2), (-3.0, 0.0, 3.0), strict=True):
        x = rng.normal(0.0, 1.0, size=200) + mu
        y = x * 0.8 + rng.normal(0.0, 0.2, size=200) - 2.0 * mu
        xs.append(x)
        ys.append(y)
        gs.append(np.full(200, g, dtype=np.int64))
    out = simpsons_paradox_check(np.concatenate(xs), np.concatenate(ys), np.concatenate(gs))
    assert out["n_total"] == 600
    assert out["raw_pearson_r"] < -0.5  # aggregate correlation negative
    assert out["partial_r_controlling_group"] > 0.5  # within-group positive
    # Negative suppression = the aggregate correlation MASKS the true within-group relation
    # (sign convention: (1 - |partial|/|raw|) * 100).
    assert out["confounding_suppression_pct"] < 0.0
    assert out["reversal_detected"] is True
    assert len(out["per_group"]) == 3
    assert all("q_bh" in row for row in out["per_group"])


def test_simpsons_paradox_check_insufficient() -> None:
    from atlas_ds.stats_core import simpsons_paradox_check

    out = simpsons_paradox_check(np.arange(5, dtype=float), np.arange(5, dtype=float), np.zeros(5))
    assert out["status"] == "insufficient_data"


def test_hhi_and_channel_divergence() -> None:
    from atlas_ds.stats_core import channel_divergence_stats, hhi_concentration

    assert hhi_concentration([1.0 / 3, 1.0 / 3, 1.0 / 3]) == pytest.approx(1.0 / 3, abs=1e-9)
    assert hhi_concentration([1.0, 0.0, 0.0]) == pytest.approx(1.0, abs=1e-9)

    p_act = np.array([0.6, 0.25, 0.15])
    p_prior = np.array([1.0 / 3, 1.0 / 3, 1.0 / 3])
    out = channel_divergence_stats(p_act, p_prior)
    assert out["kl_divergence_nats"] > 0.0
    assert 0.0 <= out["jensen_shannon_distance"] <= 1.0
    assert out["hhi_unit"] == "normalized_0_1"
    identical = channel_divergence_stats(p_prior, p_prior)
    assert identical["kl_divergence_nats"] == pytest.approx(0.0, abs=1e-12)
    assert identical["jensen_shannon_distance"] == pytest.approx(0.0, abs=1e-12)


def test_mi_quartile_binned_symmetry_and_zero() -> None:
    from atlas_ds.stats_core import mi_quartile_binned

    rng = np.random.default_rng(3)
    x = rng.normal(size=400)
    assert mi_quartile_binned(x, (x > 0).astype(int)) > 0.5  # sign carries info
    assert mi_quartile_binned(x, rng.normal(size=400)) < 0.15  # independence
    assert mi_quartile_binned(np.zeros(10), np.zeros(10)) == 0.0  # degenerate -> 0


def test_census_explanations_and_missingness() -> None:
    from atlas_ds import census

    assert census.explain_column("fields.jepa_divergence")  # non-empty explanation
    assert census.explain_column("no_such_column_xyz") is None
    assert len(census.COLUMN_EXPLANATIONS) >= 40

    tables = {
        "ops_recall": pl.DataFrame(
            {
                "pid": [7, 7, 7],
                "latency_ms": [1.0, None, 3.0],
                "ch_kv": [1, 2, None],
                "event": ["recall"] * 3,
            }
        ),
        "ops_sleep": pl.DataFrame(
            {
                "pid": [7, 7],
                "latency_ms": [None, None],
                "event": ["sleep"] * 2,
            }
        ),
    }
    miss = census.missingness_by_event(tables)
    assert miss["ops_recall"]["latency_ms"] == pytest.approx(1.0 / 3.0, abs=1e-5)
    assert miss["ops_sleep"]["latency_ms"] == pytest.approx(1.0, abs=1e-5)
    assert "ch_kv" not in miss["ops_sleep"]  # column absent in that table

    consts = census.constant_columns_values(tables, min_rows=2)
    assert consts["ops_sleep"]["event"] == "sleep"

    meds = census.per_pid_medians(tables, min_rows=2)
    assert "latency_ms" in meds  # present in both tables
    assert "ch_kv" not in meds  # absent in ops_sleep


def test_hexad_pillars_telemetry_bundle() -> None:
    from atlas_ds.agi_eval import hexad_pillars_telemetry

    class _Bundle:
        def tables(self) -> dict[str, pl.DataFrame]:
            return {
                "state_ticks": pl.DataFrame(
                    {"stiefel_evr_gain": [0.5], "stiefel_ortho_err": [1e-6], "hierarchy_coherence_l0_l1": [0.9]}
                ),
                "ops_sleep": pl.DataFrame(
                    {"notears_edges_discovered": [8, 4], "notears_acyclicity_h": [0.01, 0.02]}
                ),
                "ops_system2": pl.DataFrame({"expected_free_energy_G": [42.0, 58.0]}),
            }

    out = hexad_pillars_telemetry(_Bundle())
    assert out["stiefel_mean_devr"] == pytest.approx(0.5, abs=1e-6)
    assert out["sleep_count"] == 2
    assert out["notears_edges_total"] == 12
    assert out["notears_max_h"] == pytest.approx(0.02, abs=1e-9)
    assert out["what_if_count"] == 2
    assert out["mcts_g_mean"] == pytest.approx(50.0, abs=1e-6)


def test_census_render_markdown_sections() -> None:
    from atlas_ds.census import render_census_markdown

    md = render_census_markdown(
        {"events": 1900, "columns": 182, "pids": {28335: 3148}, "sla_checks": []},
        missingness={"ops_recall": {"latency_ms": 0.0833}},
        per_pid_medians={"latency_ms": {28335: 12.07}},
        constants={"state_ticks": {"pid": 28335}},
    )
    assert "SLA" in md and "Missingness" in md and "Mediany per PID" in md and "Kolumny stałe" in md
