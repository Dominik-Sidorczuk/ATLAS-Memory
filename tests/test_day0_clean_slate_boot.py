"""Day-0 Clean-Slate (N=0) Cold-Start Contract & DS Telemetry Integration Tests."""
from __future__ import annotations

import json
import os
import socket
import sqlite3
import struct
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import spacy

from atlas_memory.runtime.boot import run_mandatory_boot_smoke_gate
from tests.conftest import make_short_uds_socket_path

REPO_ROOT = Path(__file__).resolve().parents[1]
PROD_MODELS_DIR = Path.home() / ".hermes" / "atlas" / "models"


def _uds_rpc(sock_path: Path, method: str, params: dict[str, Any] | None = None, timeout: float = 30.0) -> dict[str, Any]:
    payload = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}}).encode("utf-8")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(timeout)
        s.connect(str(sock_path))
        s.sendall(struct.pack(">I", len(payload)) + payload)
        hdr = b""
        while len(hdr) < 4:
            chunk = s.recv(4 - len(hdr))
            if not chunk:
                break
            hdr += chunk
        if len(hdr) < 4:
            raise ConnectionError("Incomplete UDS header")
        n = struct.unpack(">I", hdr)[0]
        buf = b""
        while len(buf) < n:
            chunk = s.recv(n - len(buf))
            if not chunk:
                break
            buf += chunk
        return json.loads(buf.decode("utf-8"))


def test_day0_smoke_gate_rejects_spacy_blank_non_lemmatizer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Smoke gate must fail-closed if spaCy falls back to blank non-lemmatizing pipe."""
    if not (PROD_MODELS_DIR / "poldense68" / "onnx" / "model.onnx").is_file():
        pytest.skip("PolDense-68M not installed locally; run pixi run bootstrap --repair first")

    atlas_dir = tmp_path / "atlas"
    atlas_dir.mkdir(parents=True)
    (atlas_dir / "models").symlink_to(PROD_MODELS_DIR)

    class _HealthyRealLikeEncoder:
        def encode(self, text: str) -> np.ndarray:
            rng = np.random.default_rng(abs(hash(text)) % (2**32))
            v = rng.standard_normal(512).astype(np.float32)
            return v / float(np.linalg.norm(v))

    _HealthyRealLikeEncoder.__name__ = "OnnxDenseEncoder"
    monkeypatch.setattr(
        "atlas_memory.runtime.boot.get_spacy_nlp",
        lambda lang, fast_lemma_only=True: spacy.blank("pl" if str(lang).startswith("pl") else "en"),
    )

    with pytest.raises(RuntimeError, match="nlp_spacy_or_morfeusz2_failed"):
        run_mandatory_boot_smoke_gate(
            atlas_dir,
            SimpleNamespace(encoder=_HealthyRealLikeEncoder()),
            vector_dim=512,
            allow_degraded=False,
            poldense_dir=atlas_dir / "models" / "poldense68",
        )


def test_day0_clean_slate_cold_start_and_ds_smoke(tmp_path: Path) -> None:
    """Zero-mock Day-0 cold start (only models/ symlink -> GREEN 18/18, audit seq=1, DS rc==0)."""
    if not (PROD_MODELS_DIR / "poldense68" / "onnx" / "model.onnx").is_file():
        pytest.skip("PolDense-68M not installed locally; run pixi run bootstrap --repair first")

    iso_home = tmp_path / "home"
    iso_hermes = iso_home / ".hermes"
    data_dir = iso_hermes / "atlas"
    data_dir.mkdir(parents=True)
    (data_dir / "models").symlink_to(PROD_MODELS_DIR)

    # Confirm strictly empty Day-0 substrate (only models/ symlink before boot)
    assert sorted(p.name for p in data_dir.iterdir()) == ["models"]

    sock_path = make_short_uds_socket_path("atlas-day0")
    pid_path = tmp_path / "day0.pid"
    daemon_log = data_dir / "daemon.log"

    env = os.environ.copy()
    pp_parts = [str(REPO_ROOT / "src"), str(REPO_ROOT)]
    if env.get("PYTHONPATH"):
        pp_parts.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(pp_parts)
    for leaky in (
        "ATLAS_DIR",
        "ATLAS_DATA_DIR",
        "ATLAS_DB_PATH",
        "ATLAS_AUDIT_DIR",
        "ATLAS_AUDIT_PATH",
        "ATLAS_METRICS_DIR",
        "ATLAS_METRICS_PATH",
        "ATLAS_LOCK_PATH",
        "ATLAS_ALLOW_DEGRADED",
        "ATLAS_TELEMETRY_DIR",
        "MNEMOSYNE_DB_PATH",
        "PYTEST_CURRENT_TEST",
    ):
        env.pop(leaky, None)
    env.update(
        {
            "HOME": str(iso_home),
            "HERMES_HOME": str(iso_hermes),
            "ATLAS_SOCKET_PATH": str(sock_path),
            "ATLAS_PID_PATH": str(pid_path),
            "ATLAS_REQUIRE_DISK": "1",
            "ATLAS_HIPPORAG": "1",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "MNEMOSYNE_NO_EMBEDDINGS": "1",
            "MNEMOSYNE_SKIP_EMBEDDINGS": "1",
        }
    )

    runner = (
        "import asyncio\n"
        "from atlas_memory.runtime.daemon import AtlasDaemon\n"
        "async def _run():\n"
        f"    d = AtlasDaemon.create_default(socket_path={str(sock_path)!r}, pid_path={str(pid_path)!r}, ingest_mnemosyne_on_start=False)\n"
        "    await d.start()\n"
        "    await asyncio.Event().wait()\n"
        "asyncio.run(_run())\n"
    )
    t_boot = time.perf_counter()
    log_fh = daemon_log.open("ab")
    proc: subprocess.Popen[bytes] | None = None
    try:
        proc = subprocess.Popen(
            [sys.executable, "-c", runner],
            cwd=str(REPO_ROOT),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
        )
        log_fh.close()

        # 1. Boot reaches GREEN 18/18 in < 10.0s
        ready_stats: dict[str, Any] = {}
        while (time.perf_counter() - t_boot) < 10.0:
            if proc.poll() is not None:
                log_tail = daemon_log.read_text(encoding="utf-8", errors="replace")[-1200:]
                raise AssertionError(f"Day-0 daemon exited prematurely rc={proc.returncode}:\n{log_tail}")
            if sock_path.exists():
                try:
                    ping_r = _uds_rpc(sock_path, "ping", {}, timeout=3.0)
                    if (ping_r.get("result") or {}).get("status") == "ok":
                        st_r = _uds_rpc(sock_path, "get_stats", {}, timeout=5.0)
                        ready_stats = st_r.get("result") or {}
                        bv = ready_stats.get("boot_validation") or {}
                        if (
                            bv.get("status") == "READY"
                            and (bv.get("failed_modules") or []) == []
                            and int(bv.get("mandatory_total") or 0) > 0
                            and int(bv.get("mandatory_ready") or 0) == int(bv.get("mandatory_total") or 0)
                        ):
                            break
                except (OSError, ValueError, KeyError, json.JSONDecodeError, ConnectionError):
                    pass
            time.sleep(0.1)
        boot_elapsed = time.perf_counter() - t_boot
        bv = ready_stats.get("boot_validation") or {}
        assert (
            bv.get("status") == "READY"
            and (bv.get("failed_modules") or []) == []
            and int(bv.get("mandatory_total") or 0) > 0
            and int(bv.get("mandatory_ready") or 0) == int(bv.get("mandatory_total") or 0)
        ), f"Day-0 boot failed/slow ({boot_elapsed:.2f}s): {bv}"
        assert boot_elapsed < 10.0, f"Day-0 boot took {boot_elapsed:.2f}s >= 10.0s"

        # Verify thread budget, onnx_real, onnx_relex.ready, index_meta
        status_txt = Path(f"/proc/{proc.pid}/status").read_text(encoding="utf-8")
        threads_line = next((ln for ln in status_txt.splitlines() if ln.startswith("Threads:")), "Threads: 999")
        thread_cnt = int(threads_line.split(":", 1)[1].strip())
        assert thread_cnt <= 36, f"Day-0 thread budget exceeded: {thread_cnt} > 36"
        assert ready_stats.get("encoder_backend") == "onnx_real", ready_stats.get("encoder_backend")
        assert ((ready_stats.get("onnx_relex") or {}).get("ready")) is True, ready_stats.get("onnx_relex")

        meta_db = data_dir / "qdrant" / "metadata.sqlite"
        assert meta_db.is_file(), f"Missing {meta_db}"
        with sqlite3.connect(f"file:{meta_db}?mode=ro", uri=True) as mconn:
            idx_rows = mconn.execute("SELECT key, value FROM index_meta").fetchall()
        idx_map = dict(idx_rows)
        assert idx_map.get("encoder_backend") == "onnx_real", idx_map

        # 2. Day-0 lifecycle: remember (3 PL/EN facts) -> recall -> what_if -> sleep
        facts = [
            ("day0:fw:brama", "Brama sieciowa Alfa obsługuje routing VLAN i inspekcję TLS na porcie 443."),
            ("day0:db:ladybug", "LadybugDB przechowuje graf przyczynowy oraz węzły Entity i Passage."),
            ("day0:auth:token", "Service gateway validates signed JWT tokens before forwarding requests."),
        ]
        for k, val in facts:
            rem = (_uds_rpc(sock_path, "remember", {"key": k, "value": val, "confidence": 0.92, "session_id": "day0-s1"})).get("result") or {}
            assert rem.get("status") in ("ok", "created", "stored"), rem

        rec = (_uds_rpc(sock_path, "recall", {"query": "routing VLAN Alfa 443", "session_id": "day0-s1", "limit": 5})).get("result") or {}
        assert int(rec.get("count") or 0) >= 1, rec

        wi = (_uds_rpc(sock_path, "what_if", {"entity": "Alfa", "action": "restart_gateway", "depth": 2})).get("result") or {}
        assert wi.get("status") != "error", wi

        slp = (_uds_rpc(sock_path, "trigger_sleep_consolidation", {"dry_run": False, "session_id": "day0-s1"}, timeout=45.0)).get("result") or {}
        assert slp.get("status") == "ok", slp

        # 3. Audit log deep check from seq=1, parity, zero errors, Arrow Parquet telemetry
        aud = (_uds_rpc(sock_path, "verify_audit_log", {"deep": True})).get("result") or {}
        assert aud.get("valid") is True and int(aud.get("broken_seq") or 0) == 0, aud
        audit_db = data_dir / "atlas_audit.db"
        with sqlite3.connect(f"file:{audit_db}?mode=ro", uri=True) as aconn:
            min_seq = aconn.execute("SELECT MIN(seq) FROM state_audit_log").fetchone()[0]
        assert int(min_seq) == 1, f"Expected audit log to start at seq=1, got {min_seq}"

        post_stats = (_uds_rpc(sock_path, "get_stats", {})).get("result") or {}
        assert int(post_stats.get("kv_vector_divergence") or 0) == 0, post_stats
        assert int(post_stats.get("graph_drift") or 0) == 0, post_stats

        # Flush telemetry sink cleanly by checking Arrow WAL / Parquet files & running DS on fresh telemetry dir
        tel_dir = data_dir / "telemetry"
        deadline_tel = time.monotonic() + 5.0
        tel_files: list[Path] = []
        while time.monotonic() < deadline_tel:
            if tel_dir.is_dir():
                tel_files = list(tel_dir.rglob("*.arrow")) + list(tel_dir.rglob("*.parquet"))
                if tel_files:
                    break
            time.sleep(0.2)
        assert tel_files, f"Expected Arrow/Parquet telemetry files under {tel_dir}"
        assert not (data_dir / "metrics.jsonl").exists(), "Legacy metrics.jsonl must not be created"

        log_txt = daemon_log.read_text(encoding="utf-8", errors="replace")
        assert "[ERROR]" not in log_txt and "Traceback" not in log_txt, f"Errors in Day-0 daemon.log:\n{log_txt[-1500:]}"

        # 4. Run V364 DS platform on small Day-0 window
        ds_out = tmp_path / "ds_out"
        ds_proc = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts" / "atlas_ds_cli.py"),
                "run",
                "--metrics-path",
                str(tel_dir),
                "--db",
                str(data_dir / "atlas.db"),
                "--export-dir",
                str(ds_out),
                "--overwrite",
            ],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert ds_proc.returncode == 0, f"DS failed rc={ds_proc.returncode}\nstdout={ds_proc.stdout}\nstderr={ds_proc.stderr}"
        assert (ds_out / "executive_scorecard.md").is_file() and (ds_out / "executive_scorecard.md").stat().st_size > 0
        assert (ds_out / "ds_contract.json").is_file() and (ds_out / "ds_contract.json").stat().st_size > 0
    finally:
        if not log_fh.closed:
            log_fh.close()
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=6.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=3.0)
        sock_path.unlink(missing_ok=True)
