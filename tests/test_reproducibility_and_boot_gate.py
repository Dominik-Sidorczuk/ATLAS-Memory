"""Behavioral Zero-Trust Tests for Artifact Manifest, Air-Gapped Boot Gate & Bootstrapper."""
from __future__ import annotations

import os
import shutil
import sqlite3
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from atlas_memory.math.manifolds import DeterministicFallbackEncoder
from atlas_memory.math.ppr import _GraphTripleIndex
from atlas_memory.runtime.boot import run_mandatory_boot_smoke_gate
from atlas_memory.runtime.daemon import AtlasDaemon
from atlas_memory.spec.artifacts import default_manifest_path, verify_artifact_manifest
from atlas_memory.substrate.vector_index import OnnxDenseEncoder, USearchVectorStore

REPO_ROOT = Path(__file__).resolve().parents[1]
PROD_MODELS_DIR = Path.home() / ".hermes" / "atlas" / "models"


def _copy_or_seed_poldense(dst_atlas: Path) -> bool:
    """Copies real PolDense-68M into isolated tmp_path if installed locally."""
    src_pd = PROD_MODELS_DIR / "poldense68"
    if not (src_pd / "onnx" / "model.onnx").is_file():
        return False
    dst_pd = dst_atlas / "models" / "poldense68"
    (dst_pd / "onnx").mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_pd / "onnx" / "model.onnx", dst_pd / "onnx" / "model.onnx")
    for fname in ("tokenizer.json", "config.json", "isotropic_center.npy"):
        fp = src_pd / fname
        if fp.is_file():
            shutil.copy2(fp, dst_pd / fname)
    return True


def test_t1_missing_model_fail_closed_and_airgapped_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """T1: Missing model.onnx blocks startup BEFORE UDS bind, enforces offline flags, points to repair."""
    empty_home = tmp_path / "empty_home"
    empty_hermes = empty_home / ".hermes"
    empty_atlas = empty_hermes / "atlas"
    empty_atlas.mkdir(parents=True, exist_ok=True)
    sock_p = tmp_path / "t1_missing.sock"
    pid_p = tmp_path / "t1_missing.pid"

    monkeypatch.setenv("HOME", str(empty_home))
    monkeypatch.setenv("HERMES_HOME", str(empty_hermes))
    monkeypatch.setenv("ATLAS_DIR", str(empty_atlas))
    monkeypatch.delenv("ATLAS_ALLOW_DEGRADED", raising=False)
    monkeypatch.delenv("ATLAS_EMBED_MODEL_DIR", raising=False)

    with pytest.raises(RuntimeError) as exc_info:
        AtlasDaemon.create_default(
            socket_path=sock_p,
            pid_path=pid_p,
            atlas_dir=empty_atlas,
            ingest_mnemosyne_on_start=False,
        )

    msg = str(exc_info.value)
    assert "pixi run bootstrap --repair" in msg, msg
    assert not sock_p.exists(), "UDS socket must NEVER be opened when mandatory model is missing"
    assert os.environ.get("HF_HUB_OFFLINE") == "1"
    assert os.environ.get("TRANSFORMERS_OFFLINE") == "1"
    assert os.environ.get("MNEMOSYNE_NO_EMBEDDINGS") == "1"


def test_t2_corrupted_sha256_fail_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """T2: 1-byte corruption in model.onnx is caught by SHA-256 manifest verifier and blocks boot."""
    atlas_root = tmp_path / "corrupt_atlas"
    if not _copy_or_seed_poldense(atlas_root):
        pytest.skip("PolDense-68M not installed locally; run pixi run bootstrap --repair first")

    onnx_p = atlas_root / "models" / "poldense68" / "onnx" / "model.onnx"
    os.chmod(onnx_p, 0o644)
    raw = bytearray(onnx_p.read_bytes())
    raw[-1] ^= 0xFF
    onnx_p.write_bytes(raw)

    report = verify_artifact_manifest(atlas_root, default_manifest_path(), verify_sha256=True)
    assert report.mandatory_ok is False
    assert any("model.onnx" in c and "sha256_mismatch" in c for c in report.corrupted_mandatory), report

    sock_p = tmp_path / "t2_corrupt.sock"
    pid_p = tmp_path / "t2_corrupt.pid"
    monkeypatch.setenv("ATLAS_DIR", str(atlas_root))
    monkeypatch.delenv("ATLAS_ALLOW_DEGRADED", raising=False)
    with pytest.raises(RuntimeError, match="pixi run bootstrap --repair"):
        AtlasDaemon.create_default(
            socket_path=sock_p,
            pid_path=pid_p,
            atlas_dir=atlas_root,
            ingest_mnemosyne_on_start=False,
        )
    assert not sock_p.exists()


def test_t3_vector_space_poison_guard_blocks_fallback_into_onnx_index(tmp_path: Path) -> None:
    """T3: Writing fallback_crc32 vectors into an index stamped onnx_real raises RuntimeError."""
    if not (PROD_MODELS_DIR / "poldense68" / "onnx" / "model.onnx").is_file():
        pytest.skip("PolDense-68M not installed locally; run pixi run bootstrap --repair first")

    vec_dir = tmp_path / "qdrant_poison_guard"
    real_enc = OnnxDenseEncoder(
        dimension=512,
        model_dir=str(PROD_MODELS_DIR / "poldense68"),
        lazy_init=False,
        corpus_centering=True,
    )
    vs_real = USearchVectorStore(location=str(vec_dir), dimension=512, encoder=real_enc)
    v_real = real_enc.encode("Brama sieciowa Alfa 192.0.2.10")
    vs_real.upsert_sync("fact:w4:poison_seed", v_real, {"key": "fact:w4:poison_seed"})
    vs_real.close()

    meta_db = vec_dir / "metadata.sqlite"
    with sqlite3.connect(str(meta_db)) as conn:
        pre_count = int(conn.execute("SELECT COUNT(*) FROM vector_payloads").fetchone()[0])
        backend_stamp = conn.execute("SELECT value FROM index_meta WHERE key = 'encoder_backend'").fetchone()
    assert backend_stamp == ("onnx_real",)

    fb_enc = DeterministicFallbackEncoder(dimension=512)
    vs_fb = USearchVectorStore(location=str(vec_dir), dimension=512, encoder=fb_enc)
    try:
        with pytest.raises(RuntimeError, match="Vector Space Poison Guard"):
            vs_fb.upsert_sync("fact:w4:poison_bad", fb_enc.encode("bad hash vector"), {"key": "fact:w4:poison_bad"})
        with sqlite3.connect(str(meta_db)) as conn:
            post_count = int(conn.execute("SELECT COUNT(*) FROM vector_payloads").fetchone()[0])
        assert post_count == pre_count, "Poisoned write altered metadata.sqlite despite guard"
    finally:
        vs_fb.close()


def test_t4_smoke_inference_contract_distinguishes_real_from_collapsed(tmp_path: Path) -> None:
    """T4: Smoke gate accepts valid PolDense-68M and rejects constant/collapsed OnnxDenseEncoder."""
    src_pd = PROD_MODELS_DIR / "poldense68"
    if not (src_pd / "onnx" / "model.onnx").is_file():
        pytest.skip("PolDense-68M not installed locally; run pixi run bootstrap --repair first")

    atlas_root = PROD_MODELS_DIR.parent
    real_enc = OnnxDenseEncoder(dimension=512, model_dir=str(src_pd), lazy_init=False, corpus_centering=True)
    res_ok = run_mandatory_boot_smoke_gate(
        atlas_root,
        SimpleNamespace(encoder=real_enc),
        vector_dim=512,
        allow_degraded=False,
        poldense_dir=src_pd,
    )
    assert res_ok["status"] == "READY"
    assert res_ok["mandatory_ok"] is True
    assert float(res_ok["smoke_cos12"]) < 0.99

    # Subclass retaining type name OnnxDenseEncoder that returns collapsed constant unit vectors
    class _BrokenConstantOnnx(OnnxDenseEncoder):
        def __init__(self) -> None:
            self._initialized = True

        def encode(self, text: str) -> list[float]:
            val = 1.0 / np.sqrt(512.0)
            return [float(val)] * 512

    _BrokenConstantOnnx.__name__ = "OnnxDenseEncoder"
    broken_enc = _BrokenConstantOnnx()
    with pytest.raises(RuntimeError, match="smoke_collapsed_constant_output"):
        run_mandatory_boot_smoke_gate(
            atlas_root,
            SimpleNamespace(encoder=broken_enc),
            vector_dim=512,
            allow_degraded=False,
            poldense_dir=src_pd,
        )


def test_t5_idempotent_bootstrap_verify_fast_offline() -> None:
    """T5: `bootstrap --verify-only` completes cleanly with rc==0 under 6.0s in air-gapped env.

    SLA 2026-12-03: cold .pth/ONNX-import to ok. 2.8 s przy pustym cache interpretera
    (pomiar 4x: 2.80-2.87 s pod obciążeniem, pojedynczo); 3.0 s = margines 0.13 s =>
    flake. rc==0 i offline env pozostają twardą częścią kontraktu.
    """
    if not (PROD_MODELS_DIR / "poldense68" / "onnx" / "model.onnx").is_file():
        pytest.skip("PolDense-68M not installed locally; run pixi run bootstrap --repair first")

    env: dict[str, Any] = {
        **os.environ,
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "MNEMOSYNE_NO_EMBEDDINGS": "1",
    }
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "atlas_bootstrap.py"), "--verify-only"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )
    elapsed = time.perf_counter() - t0
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert elapsed < 6.0, f"verify-only took {elapsed:.3f}s >= 6.0s (SLA cold-boot 2026-12-03)"


def test_t6_aho_corasick_token_length_cap_prevents_sigsegv() -> None:
    """T6: Undersized C-thread stack must never overflow in pyahocorasick clear_aux on oversized tokens."""
    oversized = "x" * 20_000

    def _run_in_worker() -> tuple[bool, bool]:
        idx = _GraphTripleIndex(
            sig=(1, 1, 0),
            passage_entries=[],
            stem_to_passages={"pod": [0], oversized: [0]},
            edge_entries=[],
            stem_to_edges={"oomkilled": [0], oversized: [0]},
        )
        idx.build_automaton()
        idx.sig = (2, 2, 0)
        idx.build_automaton()
        keys_set = idx.auto_keys_set or set()
        return ("pod" in keys_set, oversized not in keys_set)

    with ThreadPoolExecutor(max_workers=1) as pool:
        has_pod, excluded_oversized = pool.submit(_run_in_worker).result(timeout=10.0)
    assert has_pod is True
    assert excluded_oversized is True
