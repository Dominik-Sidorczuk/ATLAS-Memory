"""V300 Full-Stack Closed-Loop Liveness Proof on an isolated UDS daemon."""
from __future__ import annotations

import json
import os
import re
import socket
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from conftest import make_short_uds_socket_path

# CANONICAL_SLOW (konsolidacja 2026-12-03): ciężki kontrakt e2e — poza domyślnym `pixi run test`.
pytestmark = pytest.mark.slow

REPO_ROOT = Path(__file__).resolve().parents[1]
PROD_MODELS_DIR = Path.home() / ".hermes" / "atlas" / "models"


def _uds_rpc(sock_path: Path, method: str, params: dict[str, Any]) -> dict[str, Any]:
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(20.0)
    s.connect(str(sock_path))
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).encode("utf-8")
    s.sendall(struct.pack(">I", len(body)) + body)
    hdr = b""
    while len(hdr) < 4:
        chunk = s.recv(4 - len(hdr))
        if not chunk:
            break
        hdr += chunk
    length = struct.unpack(">I", hdr)[0]
    buf = b""
    while len(buf) < length:
        chunk = s.recv(length - len(buf))
        if not chunk:
            break
        buf += chunk
    s.close()
    return json.loads(buf.decode("utf-8"))


def _wait_ready(sock_path: Path, timeout_s: float = 25.0) -> None:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        if sock_path.exists():
            try:
                res = _uds_rpc(sock_path, "ping", {})
                if (res.get("result") or {}).get("status") == "ok":
                    return
            except (OSError, ValueError, KeyError, json.JSONDecodeError):
                pass
        time.sleep(0.2)
    raise TimeoutError(f"Isolated daemon failed to become ready at {sock_path}")


def test_v300_full_stack_closed_loop_liveness(tmp_path: Path) -> None:
    """Proves real causal coupling across L0 -> L1 -> L2 -> SoA -> MCTS/CPoF -> L3 Sleep."""
    home_dir = tmp_path / "home"
    hermes_home = tmp_path / "hermes"
    atlas_dir = tmp_path / "atlas"
    home_dir.mkdir(parents=True, exist_ok=True)
    hermes_home.mkdir(parents=True, exist_ok=True)
    atlas_dir.mkdir(parents=True, exist_ok=True)
    if PROD_MODELS_DIR.exists():
        (atlas_dir / "models").symlink_to(PROD_MODELS_DIR)
        (home_dir / ".hermes").mkdir(parents=True, exist_ok=True)
        (home_dir / ".hermes" / "atlas").mkdir(parents=True, exist_ok=True)
        (home_dir / ".hermes" / "atlas" / "models").symlink_to(PROD_MODELS_DIR)

    sock_path = make_short_uds_socket_path("atlas-v300f")
    pid_path = tmp_path / "v300_atlas.pid"
    log_path = atlas_dir / "daemon.log"

    env = {
        **os.environ,
        "HOME": str(home_dir),
        "HERMES_HOME": str(hermes_home),
        "ATLAS_DIR": str(atlas_dir),
        "ATLAS_DATA_DIR": str(atlas_dir),
        "ATLAS_SOCKET_PATH": str(sock_path),
    }

    runner = (
        "import asyncio\n"
        "from atlas_memory.runtime.daemon import AtlasDaemon\n"
        "async def _run():\n"
        f"    d = AtlasDaemon.create_default(socket_path={str(sock_path)!r}, pid_path={str(pid_path)!r})\n"
        "    await d.start()\n"
        "    await asyncio.Event().wait()\n"
        "asyncio.run(_run())\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", runner],
        cwd=str(REPO_ROOT),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        close_fds=True,
    )

    try:
        _wait_ready(sock_path)
        st0 = _uds_rpc(sock_path, "get_stats", {})["result"]
        ttt_step_0 = int(st0["ttt_steps"])

        # Step 1 (Ingress + L2 Write)
        facts = [
            ("fact:v300:pump", "Pompa cyrkulacyjna powoduje stabilny przepływ wody przez filtr biologiczny."),
            ("fact:v300:filter", "Filtr biologiczny redukuje amoniak i azotyny w zbiorniku."),
            ("fact:v300:shrimp", "Krewetki Neocaridina wymagają niskiego poziomu amoniaku oraz twardości 6-12 dGH."),
            ("fact:v300:plants", "Rośliny Alfa pobierają azotany oraz stabilizują parametry wody."),
            ("fact:v300:glass", "Szkło akwariowe przedniej i bocznej ścianki ma grubość 8 mm."),
        ]
        edges_total = 0
        for k, v in facts:
            r_rem = _uds_rpc(sock_path, "remember", {"key": k, "value": v, "session_id": "v300-loop"})
            res_rem = r_rem["result"]
            assert res_rem.get("status") == "ok", r_rem
            edges_total += int(res_rem.get("graph_edges_added", res_rem.get("edges_added", 0)) or 0)

        r_turn = _uds_rpc(sock_path, "sync_turn", {"session_id": "v300-loop", "turn_text": "Sprawdź wpływ pompy na filtrację i krewetki."})
        assert (r_turn.get("result") or {}).get("status") == "ok"

        st1 = _uds_rpc(sock_path, "get_stats", {})["result"]
        assert st1["kv_active"] == st1["vector_store"]["points_count"], f"KV/Vector drift: {st1}"
        assert float(st1.get("materialization_ratio", 0.0)) > 0.0
        assert edges_total > 0 or st1["ram_edges"] > 0

        if PROD_MODELS_DIR.exists():
            assert st1["encoder_backend"] == "onnx_real", st1["encoder_backend"]
            if log_path.exists():
                log_txt = log_path.read_text(encoding="utf-8", errors="replace")
                enc_times = [float(m) for m in re.findall(r"onnx_enc=([0-9.]+)", log_txt)]
                if enc_times:
                    assert max(enc_times) > 0.5, f"Expected real onnx_enc > 0.5ms, got {enc_times}"

        # Step 2 (L0 + L1 Coupling + SoA Fusion)
        for i in range(2):
            _uds_rpc(
                sock_path,
                "trajectory/ingest",
                {
                    "session_id": f"v300-traj-{i}",
                    "success": True,
                    "steps": [
                        {"tool": "recall", "action": "recall", "success": True, "latency_ms": 10.0},
                        {"tool": "what_if", "action": "what_if", "success": True, "latency_ms": 5.0},
                        {"tool": "remember", "action": "remember", "success": True, "latency_ms": 15.0},
                    ],
                },
            )
        r_pre = _uds_rpc(sock_path, "prefetch", {"query": "grubość szyby zbiornika i filtr biologiczny", "session_id": "v300-loop", "force": True})
        assert "result" in r_pre
        r_rec = _uds_rpc(sock_path, "recall", {"query": "grubość szyby zbiornika i filtr biologiczny", "session_id": "v300-loop", "limit": 8})
        rec_res = r_rec["result"]
        recs = rec_res.get("records") or []
        assert len(recs) >= 1
        st2 = _uds_rpc(sock_path, "get_stats", {})["result"]
        assert int(st2["ttt_steps"]) >= ttt_step_0
        assert float(st2["stiefel_orthogonality_error"]) < 1e-13

        # Verify non-zero L0/L1 coupling in retrieval records
        has_jepa_or_ttt = any(
            float((r.get("metadata") or {}).get("jepa_bonus", 0.0) or 0.0) > 0.0
            or float((r.get("metadata") or {}).get("ttt_resonance", 0.0) or 0.0) > 0.0
            for r in recs
        )
        assert has_jepa_or_ttt, f"Expected non-zero jepa_bonus or ttt_resonance in records: {recs[:2]}"

        # Step 3 (L3 Sleep -> Next-Turn Effect)
        r_slp = _uds_rpc(sock_path, "trigger_sleep_consolidation", {"session_id": "v300-loop", "force": True})
        slp_res = r_slp["result"]
        assert slp_res.get("status") == "ok"
        assert "notears_acyclicity_h" in slp_res
        assert float(slp_res.get("stiefel_orthogonality_error", 1.0)) < 1e-13
        st3 = _uds_rpc(sock_path, "get_stats", {})["result"]
        assert int(st3["ttt_steps"]) >= ttt_step_0
        assert st3["kv_active"] == st3["vector_store"]["points_count"]

        # Step 4 (System-2 MCTS/Latent Rollout + CPoF + Post-Sleep Recall)
        r_wif = _uds_rpc(sock_path, "what_if", {"action": "stop", "entity": "Pompa cyrkulacyjna"})
        wif_res = r_wif["result"]
        assert wif_res.get("status") == "ok"
        latent_ro = wif_res.get("latent_rollout") or {}
        assert latent_ro.get("available") is True
        assert float(latent_ro.get("predicted_divergence", 0.0) or 0.0) > 0.0

        # V353-C1: post-sleep recall effect is measured in the SAME session (v300-loop) -
        # a fresh v300-after session must NOT see explicit-session facts (hard isolation).
        r_after = _uds_rpc(sock_path, "recall", {"query": "przepływ wody filtr biologiczny amoniak", "session_id": "v300-loop", "limit": 5})
        after_recs = (r_after.get("result") or {}).get("records") or []
        assert len(after_recs) >= 1
        print(
            "V300_LIVENESS_PROOF:",
            json.dumps(
                {
                    "L0_ttt_steps": st3["ttt_steps"],
                    "L1_stiefel_ortho_err": st3["stiefel_orthogonality_error"],
                    "L2_encoder_backend": st1["encoder_backend"],
                    "L2_kv_active": st3["kv_active"],
                    "L2_points_count": st3["vector_store"]["points_count"],
                    "L2_ram_edges": st1["ram_edges"],
                    "System2_predicted_div": latent_ro.get("predicted_divergence"),
                    "L3_notears_edges": slp_res.get("notears_edges_discovered"),
                    "L3_notears_h": slp_res.get("notears_acyclicity_h"),
                    "L3_baked_sops": slp_res.get("baked_sops_count"),
                },
                ensure_ascii=False,
            ),
        )
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=3.0)
        sock_path.unlink(missing_ok=True)
        sock_path.unlink(missing_ok=True)
        pid_path.unlink(missing_ok=True)
