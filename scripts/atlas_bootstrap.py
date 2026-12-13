#!/usr/bin/env python3
"""ATLAS Reproducible Bootstrapper & Offline Artifact Verifier (SOTA 2028).

Supports:
    pixi run bootstrap --verify-only   # Strict air-gapped SHA-256 + smoke verification (< 3s)
    pixi run bootstrap --repair        # Atomic repair (.partial -> SHA-256 -> os.replace -> chmod 0444)
    pixi run bootstrap                 # Equivalent to verify + repair if needed
"""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import os
import shutil
import stat
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from atlas_memory.spec.artifacts import (  # noqa: E402
    ArtifactVerificationReport,
    compute_file_sha256,
    default_manifest_path,
    load_artifact_manifest,
    verify_artifact_manifest,
)
from atlas_memory.spec.paths import resolve_atlas_data_root  # noqa: E402

IMMUTABLE_EXTS = (".onnx", "tokenizer.json", "tokenizer_config.json", "config.json")


def _enforce_offline_env() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["MNEMOSYNE_NO_EMBEDDINGS"] = "1"
    os.environ["MNEMOSYNE_SKIP_EMBEDDINGS"] = "1"


def _check_environment() -> tuple[bool, list[str]]:
    """Verifies Python version, native compiler, and required runtime packages."""
    errors: list[str] = []
    if sys.version_info < (3, 12):
        errors.append(f"python={sys.version_info.major}.{sys.version_info.minor} (< 3.12)")

    gpp_pixi = Path(sys.executable).resolve().parent / "g++"
    gpp_sys = shutil.which("g++")
    if not (gpp_pixi.is_file() or gpp_sys):
        errors.append("g++ compiler missing (.pixi/envs/default/bin/g++ and PATH)")

    required_mods = (
        "uvloop",
        "onnxruntime",
        "tokenizers",
        "real_ladybug",
        "usearch",
        "z3",
        "pyagrum",
        "river",
        "ot",
        "polars",
        "duckdb",
        "spacy",
        "morfeusz2",
        "pl_core_news_sm",
        "en_core_web_sm",
    )
    for mod in required_mods:
        try:
            spec = importlib.util.find_spec(mod)
        except (ImportError, ValueError):
            spec = None
        if spec is None:
            if mod == "real_ladybug" and importlib.util.find_spec("ladybug") is not None:
                continue
            errors.append(f"missing_package:{mod}")
    return (len(errors) == 0), errors


def _unlock_if_readonly(path: Path) -> None:
    if path.exists():
        os.chmod(path, stat.S_IRUSR | stat.S_IWUSR | stat.S_IRGRP | stat.S_IROTH)


def _apply_immutable_mode(path: Path) -> None:
    if path.name.endswith(".onnx") or path.name in ("tokenizer.json", "tokenizer_config.json", "config.json"):
        os.chmod(path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)


def _atomic_install_stream(src_stream: Any, dest: Path, expected_sha256: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(f".{dest.name}.partial.{os.getpid()}")
    try:
        with partial.open("wb") as out:
            shutil.copyfileobj(src_stream, out, length=1024 * 1024)
        if expected_sha256:
            got_sha = compute_file_sha256(partial)
            if got_sha != expected_sha256:
                raise RuntimeError(
                    f"SHA-256 mismatch while staging {dest}: got={got_sha}, expected={expected_sha256}"
                )
        _unlock_if_readonly(dest)
        os.replace(partial, dest)
        _apply_immutable_mode(dest)
    finally:
        if partial.exists():
            partial.unlink(missing_ok=True)


def _find_backup_archives() -> list[Path]:
    env_arch = os.environ.get("ATLAS_BOOTSTRAP_ARCHIVE", "").strip()
    candidates: list[Path] = []
    if env_arch:
        p = Path(env_arch).expanduser()
        if p.is_file():
            candidates.append(p)
    backup_dir = Path.home() / ".hermes" / "cache" / "atlas-backups"
    if backup_dir.is_dir():
        candidates.extend(sorted(backup_dir.glob("atlas-pre-cutover-*.tar.gz"), reverse=True))
    return candidates


def _restore_from_archives(
    *,
    archives: list[Path],
    target_relpath: str,
    file_entries: list[dict[str, Any]],
    dest_dir: Path,
) -> dict[str, bool]:
    """Restores matching files from trusted local backup archive with pre-install SHA-256 verification."""
    restored: dict[str, bool] = {}
    wanted = {f"atlas/{target_relpath}/{f['relpath']}": f for f in file_entries}
    for arch in archives:
        if all(restored.get(f["relpath"]) for f in file_entries):
            break
        try:
            with tarfile.open(arch, "r:gz") as tf:
                for arch_name, f_entry in wanted.items():
                    rel = str(f_entry["relpath"])
                    if restored.get(rel):
                        continue
                    try:
                        member = tf.extractfile(arch_name)
                    except KeyError:
                        member = None
                    if member is None:
                        continue
                    dest = dest_dir / rel
                    _atomic_install_stream(member, dest, str(f_entry.get("sha256") or "").lower())
                    restored[rel] = True
                    print(f"[REPAIR:ARCHIVE] Restored {dest} from {arch.name} (sha256 verified)", flush=True)
        except (tarfile.TarError, OSError, RuntimeError) as exc:
            print(f"[REPAIR:WARN] Archive {arch} note: {exc}", flush=True)
    return restored


def _download_poldense_pinned_hf(art: dict[str, Any], dest_dir: Path, missing_rels: set[str]) -> None:
    """Downloads missing PolDense-68M artifacts from pinned HF revision (runs only during explicit --repair)."""
    hf_repo = str(art["hf_repo"])
    revision = str(art["revision"])
    try:
        from huggingface_hub import hf_hub_download  # noqa: PLC0415
    except ImportError as exc:
        raise RuntimeError(f"huggingface_hub unavailable to repair {hf_repo}: {exc}") from exc

    # Temporarily lift offline guard only inside explicit network repair path
    prev_offline = os.environ.pop("HF_HUB_OFFLINE", None)
    try:
        for f_entry in art.get("files", []):
            rel = str(f_entry["relpath"])
            if rel not in missing_rels or f_entry.get("regenerable"):
                continue
            dest = dest_dir / rel
            cached_path = Path(
                hf_hub_download(
                    repo_id=hf_repo,
                    filename=rel,
                    revision=revision,
                    local_files_only=False,
                )
            )
            with cached_path.open("rb") as src_f:
                _atomic_install_stream(src_f, dest, str(f_entry.get("sha256") or "").lower())
            print(f"[REPAIR:HF] Restored {dest} ({hf_repo}@{revision[:10]})", flush=True)
    finally:
        if prev_offline is not None:
            os.environ["HF_HUB_OFFLINE"] = prev_offline


def _export_relex_isolated(art: dict[str, Any], dest_dir: Path) -> None:
    """Exports optional relex_onnx in an isolated /tmp venv (never touches Pixi env)."""
    exp_rel = str(art.get("export_script") or "scripts/export_relex_onnx.py")
    exp_script = REPO_ROOT / exp_rel
    if not exp_script.is_file():
        raise FileNotFoundError(f"Missing export script: {exp_script}")
    venv_dir = Path("/tmp") / f"atlas_relex_export_venv_{os.getpid()}"
    try:
        subprocess.run([sys.executable, "-m", "venv", str(venv_dir)], check=True)
        pip_bin = venv_dir / "bin" / "pip"
        py_bin = venv_dir / "bin" / "python"
        subprocess.run(
            [str(pip_bin), "install", "-q", "torch", "transformers", "safetensors", "huggingface_hub", "onnx", "onnxruntime"],
            check=True,
        )
        subprocess.run(
            [str(py_bin), str(exp_script), "--model-id", str(art["hf_repo"]), "--output-dir", str(dest_dir)],
            check=True,
        )
        for f_entry in art.get("files", []):
            fp = dest_dir / str(f_entry["relpath"])
            if fp.is_file():
                _apply_immutable_mode(fp)
    finally:
        shutil.rmtree(venv_dir, ignore_errors=True)


def _repair_artifacts(
    *,
    atlas_dir: Path,
    manifest_path: Path,
    skip_optional: bool,
) -> None:
    data = load_artifact_manifest(manifest_path)
    archives = _find_backup_archives()
    report = verify_artifact_manifest(atlas_dir, manifest_path, verify_sha256=True, repo_root=REPO_ROOT)

    for art in data.get("artifacts", []):
        art_id = str(art.get("id") or "")
        tier = str(art.get("tier") or "mandatory")
        if skip_optional and tier != "mandatory":
            continue
        status = report.get_artifact(art_id)
        if status is not None and status.ok:
            continue

        scope = str(art.get("scope") or "atlas_dir")
        target_rel = str(art.get("target_relpath") or "")
        base_root = REPO_ROOT if scope == "repo" else atlas_dir
        dest_dir = base_root / target_rel if target_rel else base_root
        file_entries = list(art.get("files") or [])
        if status is not None:
            bad_rels = {c.relpath for c in status.files if not c.ok}
        else:
            bad_rels = {str(f["relpath"]) for f in file_entries}

        if bad_rels and file_entries and scope == "atlas_dir":
            need_entries = [f for f in file_entries if str(f["relpath"]) in bad_rels]
            restored = _restore_from_archives(
                archives=archives,
                target_relpath=target_rel,
                file_entries=need_entries,
                dest_dir=dest_dir,
            )
            bad_rels = {r for r in bad_rels if not restored.get(r)}

        if bad_rels:
            if art_id == "poldense68":
                non_regen = {
                    str(f["relpath"])
                    for f in file_entries
                    if str(f["relpath"]) in bad_rels and not f.get("regenerable")
                }
                if non_regen:
                    _download_poldense_pinned_hf(art, dest_dir, non_regen)
            elif art_id == "relex_onnx":
                _export_relex_isolated(art, dest_dir)
            elif art_id == "calibration_artifact":
                cal_script = REPO_ROOT / "scripts" / "calibration_replay.py"
                if not cal_script.is_file():
                    raise FileNotFoundError(f"Missing calibration generator script: {cal_script}")
                subprocess.run([sys.executable, str(cal_script)], cwd=str(REPO_ROOT), check=True)
                print(f"[REPAIR:CALIB] Regenerated {dest_dir / 'calibration_artifact.json'}", flush=True)
            elif tier == "mandatory":
                raise RuntimeError(f"Cannot auto-repair mandatory artifact '{art_id}' missing={sorted(bad_rels)}")

    # Ensure permissions on immutable artifacts & regenerate isotropic_center.npy if missing
    poldense_dir = atlas_dir / "models" / "poldense68"
    if poldense_dir.is_dir():
        for f_name in ("onnx/model.onnx", "tokenizer.json", "config.json"):
            fp = poldense_dir / f_name
            if fp.is_file():
                _apply_immutable_mode(fp)
        center_p = poldense_dir / "isotropic_center.npy"
        if not center_p.is_file():
            from atlas_memory.substrate.vector_index import OnnxDenseEncoder  # noqa: PLC0415

            enc = OnnxDenseEncoder(dimension=512, model_dir=poldense_dir, lazy_init=False, corpus_centering=True)
            enc._fit_centering_mean()
            print(f"[REPAIR:CENTER] Regenerated {center_p}", flush=True)

    # Compile / load C++23 kernels
    old_atlas_env = os.environ.get("ATLAS_DIR")
    os.environ["ATLAS_DIR"] = str(atlas_dir)
    try:
        from atlas_memory.runtime.cpp23_loader import ensure_loaded  # noqa: PLC0415

        lib = ensure_loaded()
        if lib is None:
            raise RuntimeError("C++23 native kernel compilation/load failed during bootstrap")
    finally:
        if old_atlas_env is None:
            os.environ.pop("ATLAS_DIR", None)
        else:
            os.environ["ATLAS_DIR"] = old_atlas_env


def _run_smoke_tests(atlas_dir: Path, *, skip_optional: bool = False) -> tuple[bool, list[str]]:
    """Runs live offline inference smoke checks across PolDense-68M, C++23 .so, spaCy/Morfeusz2, and Relex."""
    import numpy as np  # noqa: PLC0415
    import spacy  # noqa: PLC0415

    notes: list[str] = []
    old_atlas_env = os.environ.get("ATLAS_DIR")
    os.environ["ATLAS_DIR"] = str(atlas_dir)
    try:
        from atlas_memory.runtime.cpp23_loader import ensure_loaded  # noqa: PLC0415
        from atlas_memory.substrate.onnx_relex import OnnxRelexAdapter  # noqa: PLC0415
        from atlas_memory.substrate.vector_index import OnnxDenseEncoder  # noqa: PLC0415

        model_dir = atlas_dir / "models" / "poldense68"
        enc = OnnxDenseEncoder(dimension=512, model_dir=model_dir, lazy_init=False, corpus_centering=True)
        v1 = np.asarray(enc.encode("Brama sieciowa Alfa działa na porcie 443."), dtype=np.float32)
        v2 = np.asarray(enc.encode("Quantum annealing optimizes spin glasses in physics."), dtype=np.float32)
        if v1.shape != (512,) or v2.shape != (512,):
            raise RuntimeError(f"PolDense shape invalid: {v1.shape} / {v2.shape}")
        if not (np.all(np.isfinite(v1)) and np.all(np.isfinite(v2))):
            raise RuntimeError("PolDense produced non-finite embeddings")
        n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
        if abs(n1 - 1.0) >= 1e-4 or abs(n2 - 1.0) >= 1e-4:
            raise RuntimeError(f"PolDense unit-norm violation: {n1:.6f}, {n2:.6f}")
        cos12 = float(np.dot(v1, v2))
        if cos12 >= 0.99:
            raise RuntimeError(f"PolDense collapsed embeddings detected (cos={cos12:.6f} >= 0.99)")
        notes.append(f"poldense68=PASS(dim=512, norm={n1:.6f}, cos12={cos12:.4f})")

        lib = ensure_loaded()
        if lib is None:
            raise RuntimeError("C++23 shared library failed to load")
        notes.append("cpp23=PASS")

        nlp_pl = spacy.load("pl_core_news_sm", exclude=["ner", "parser", "senter"])
        nlp_en = spacy.load("en_core_web_sm", exclude=["ner", "parser", "senter"])
        toks_pl = [t.lemma_ for t in nlp_pl("Bramy sieciowe działają poprawnie.")]
        toks_en = [t.lemma_ for t in nlp_en("Firewalls are running reliably.")]
        morfeusz_mod = importlib.import_module("morfeusz2")
        m_ana = morfeusz_mod.Morfeusz().analyse("działają")
        if not toks_pl or not toks_en or not m_ana:
            raise RuntimeError("spaCy/Morfeusz2 lemmatization returned empty output")
        notes.append("spacy_pl_en_morfeusz2=PASS")

        if not skip_optional:
            relex = OnnxRelexAdapter(model_dir=atlas_dir / "models" / "relex_onnx")
            relex_st = relex.get_status()
            notes.append(f"relex_onnx={'PASS' if relex_st.get('ready') else 'DEGRADED_OPTIONAL'}({relex_st.get('reason', 'unknown')})")
        return True, notes
    except Exception as exc:
        notes.append(f"SMOKE_FAIL:{exc}")
        return False, notes
    finally:
        if old_atlas_env is None:
            os.environ.pop("ATLAS_DIR", None)
        else:
            os.environ["ATLAS_DIR"] = old_atlas_env


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ATLAS Reproducible Bootstrapper & SHA-256 Lockfile Gate")
    parser.add_argument("--verify-only", action="store_true", help="Air-gapped SHA-256 + smoke verification only")
    parser.add_argument("--repair", action="store_true", help="Repair missing/corrupted artifacts atomically")
    parser.add_argument("--skip-optional", action="store_true", help="Skip optional shadow artifact verification")
    parser.add_argument("--atlas-dir", default=None, help="Override ATLAS root directory (default: ~/.hermes/atlas)")
    parser.add_argument("--manifest", default=None, help="Override models_manifest.json path")
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    atlas_dir = resolve_atlas_data_root(args.atlas_dir)
    manifest_path = Path(args.manifest) if args.manifest else default_manifest_path()

    env_ok, env_errors = _check_environment()
    if not env_ok:
        print(f"[BOOTSTRAP:ENV_FAIL] {env_errors}", file=sys.stderr, flush=True)
        return 2

    if args.verify_only:
        _enforce_offline_env()
    else:
        _repair_artifacts(atlas_dir=atlas_dir, manifest_path=manifest_path, skip_optional=args.skip_optional)
        _enforce_offline_env()

    report: ArtifactVerificationReport = verify_artifact_manifest(
        atlas_dir=atlas_dir,
        manifest_path=manifest_path,
        verify_sha256=True,
        repo_root=REPO_ROOT,
    )
    for line in report.summary_lines():
        print(line, flush=True)

    regen_missing = [
        f"{a.artifact_id}:{f}"
        for a in report.artifacts
        if a.tier == "mandatory"
        for f in a.regenerable_missing_files
    ]
    if not report.mandatory_ok or regen_missing:
        print(
            f"[BOOTSTRAP:FAIL] Mandatory artifact verification failed: "
            f"missing={report.missing_mandatory + regen_missing}, corrupted={report.corrupted_mandatory}. "
            f"Run: {report.repair_command}",
            file=sys.stderr,
            flush=True,
        )
        return 1

    smoke_ok, smoke_notes = _run_smoke_tests(atlas_dir, skip_optional=args.skip_optional)
    elapsed_s = time.perf_counter() - t0
    print(f"[BOOTSTRAP:SMOKE] ok={smoke_ok} elapsed_s={elapsed_s:.3f} details={smoke_notes}", flush=True)
    return 0 if smoke_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
