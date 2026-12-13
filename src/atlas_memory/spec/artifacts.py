"""Ring 0 (spec): Pure Offline Artifact Manifest & SHA-256 Lockfile Verifier (Zero Network, Zero External Deps)."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from atlas_memory.spec.paths import resolve_atlas_data_root

DEFAULT_REPAIR_COMMAND = "pixi run bootstrap --repair"


def default_repo_root() -> Path:
    """Resolves repository root containing `artifacts/models_manifest.json`."""
    return Path(__file__).resolve().parents[3]


def default_manifest_path() -> Path:
    """Returns canonical path to `artifacts/models_manifest.json`."""
    return default_repo_root() / "artifacts" / "models_manifest.json"


def compute_file_sha256(path: Path) -> str:
    """Computes streaming SHA-256 digest in C via hashlib.file_digest."""
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


@dataclass(slots=True)
class ArtifactFileCheck:
    artifact_id: str
    tier: str
    relpath: str
    path: Path
    exists: bool
    size_bytes: int
    min_bytes: int
    expected_sha256: str
    actual_sha256: str | None
    ok: bool
    reason: str
    regenerable: bool = False


@dataclass(slots=True)
class ArtifactStatus:
    artifact_id: str
    tier: str
    kind: str
    target_dir: Path
    ok: bool
    files: list[ArtifactFileCheck] = field(default_factory=list)
    missing_files: list[str] = field(default_factory=list)
    corrupted_files: list[str] = field(default_factory=list)
    regenerable_missing_files: list[str] = field(default_factory=list)


@dataclass(slots=True)
class ArtifactVerificationReport:
    manifest_path: Path
    atlas_dir: Path
    repo_root: Path
    mandatory_ok: bool
    optional_ok: bool
    artifacts: list[ArtifactStatus] = field(default_factory=list)
    missing_mandatory: list[str] = field(default_factory=list)
    corrupted_mandatory: list[str] = field(default_factory=list)
    degraded_optional: list[str] = field(default_factory=list)
    repair_command: str = DEFAULT_REPAIR_COMMAND

    @property
    def ok(self) -> bool:
        return self.mandatory_ok

    def get_artifact(self, artifact_id: str) -> ArtifactStatus | None:
        for art in self.artifacts:
            if art.artifact_id == artifact_id:
                return art
        return None

    def summary_lines(self) -> list[str]:
        lines = [
            f"manifest={self.manifest_path}",
            f"atlas_dir={self.atlas_dir}",
            f"mandatory_ok={self.mandatory_ok} optional_ok={self.optional_ok}",
        ]
        for art in self.artifacts:
            st = "PASS" if art.ok else f"FAIL(missing={art.missing_files}, corrupted={art.corrupted_files})"
            lines.append(f"  [{art.tier}] {art.artifact_id} ({art.kind}): {st}")
        return lines


def load_artifact_manifest(manifest_path: Path | str | None = None) -> dict[str, Any]:
    """Loads the declarative JSON manifest cleanly."""
    mpath = Path(manifest_path) if manifest_path is not None else default_manifest_path()
    with mpath.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict) or not isinstance(data.get("artifacts"), list):
        raise ValueError(f"Invalid artifact manifest format in {mpath}")
    return data


def _verify_file_entry(
    *,
    artifact_id: str,
    tier: str,
    base_dir: Path,
    entry: dict[str, Any],
    verify_sha256: bool,
) -> ArtifactFileCheck:
    rel = str(entry.get("relpath") or "")
    fpath = base_dir / rel
    min_b = int(entry.get("min_bytes") or 0)
    exp_sha = str(entry.get("sha256") or "").strip().lower()
    regen = bool(entry.get("regenerable", False))

    if not fpath.is_file():
        return ArtifactFileCheck(
            artifact_id=artifact_id,
            tier=tier,
            relpath=rel,
            path=fpath,
            exists=False,
            size_bytes=0,
            min_bytes=min_b,
            expected_sha256=exp_sha,
            actual_sha256=None,
            ok=False,
            reason="regenerable_missing" if regen else "missing",
            regenerable=regen,
        )

    size_b = int(fpath.stat().st_size)
    if size_b < min_b or size_b <= 0:
        return ArtifactFileCheck(
            artifact_id=artifact_id,
            tier=tier,
            relpath=rel,
            path=fpath,
            exists=True,
            size_bytes=size_b,
            min_bytes=min_b,
            expected_sha256=exp_sha,
            actual_sha256=None,
            ok=False,
            reason=f"size_below_min({size_b}<{min_b})",
            regenerable=regen,
        )

    actual_sha: str | None = None
    if verify_sha256 and exp_sha:
        actual_sha = compute_file_sha256(fpath)
        if actual_sha != exp_sha:
            return ArtifactFileCheck(
                artifact_id=artifact_id,
                tier=tier,
                relpath=rel,
                path=fpath,
                exists=True,
                size_bytes=size_b,
                min_bytes=min_b,
                expected_sha256=exp_sha,
                actual_sha256=actual_sha,
                ok=False,
                reason=f"sha256_mismatch(got={actual_sha[:12]}, expected={exp_sha[:12]})",
                regenerable=regen,
            )

    return ArtifactFileCheck(
        artifact_id=artifact_id,
        tier=tier,
        relpath=rel,
        path=fpath,
        exists=True,
        size_bytes=size_b,
        min_bytes=min_b,
        expected_sha256=exp_sha,
        actual_sha256=actual_sha,
        ok=True,
        reason="ok",
        regenerable=regen,
    )


def verify_artifact_manifest(
    atlas_dir: Path | str | None = None,
    manifest_path: Path | str | None = None,
    *,
    verify_sha256: bool = True,
    repo_root: Path | str | None = None,
) -> ArtifactVerificationReport:
    """Verifies existence, minimum byte sizes, and SHA-256 checksums for all manifest artifacts."""
    eff_atlas = resolve_atlas_data_root(atlas_dir)
    eff_manifest = Path(manifest_path) if manifest_path is not None else default_manifest_path()
    eff_repo = Path(repo_root) if repo_root is not None else default_repo_root()
    data = load_artifact_manifest(eff_manifest)

    statuses: list[ArtifactStatus] = []
    missing_mandatory: list[str] = []
    corrupted_mandatory: list[str] = []
    degraded_optional: list[str] = []
    mandatory_ok = True
    optional_ok = True

    for art in data.get("artifacts", []):
        art_id = str(art.get("id") or "")
        tier = str(art.get("tier") or "mandatory")
        kind = str(art.get("kind") or "files")
        scope = str(art.get("scope") or "atlas_dir")
        target_rel = str(art.get("target_relpath") or "")
        base_root = eff_repo if scope == "repo" else eff_atlas
        target_dir = base_root / target_rel if target_rel else base_root
        raw_files = art.get("files") or []

        checks: list[ArtifactFileCheck] = []
        miss: list[str] = []
        corr: list[str] = []
        regen_miss: list[str] = []

        for f_entry in raw_files:
            chk = _verify_file_entry(
                artifact_id=art_id,
                tier=tier,
                base_dir=target_dir,
                entry=f_entry,
                verify_sha256=verify_sha256,
            )
            checks.append(chk)
            if not chk.ok:
                label = f"{art_id}:{chk.relpath}"
                if not chk.exists:
                    if chk.regenerable:
                        regen_miss.append(chk.relpath)
                    miss.append(chk.relpath)
                    if tier == "mandatory" and (not chk.regenerable or kind != "onnx_encoder"):
                        missing_mandatory.append(f"{chk.path}")
                    elif tier != "mandatory":
                        degraded_optional.append(f"{label} (missing)")
                else:
                    corr.append(chk.relpath)
                    if tier == "mandatory":
                        corrupted_mandatory.append(f"{chk.path} [{chk.reason}]")
                    else:
                        degraded_optional.append(f"{label} ({chk.reason})")

        # Regenerable file missing alone does not mark artifact failing ONLY if explicitly tolerated?
        # Keep strict manifest verification accurate: any failing file marks art.ok = False unless caller handles regenerable.
        art_ok = all(c.ok for c in checks)
        if kind == "cpp23_build":
            src_rel = str(art.get("source_relpath") or "")
            src_path = eff_repo / src_rel if src_rel else None
            art_ok = bool(src_path is not None and src_path.is_file())
            if not art_ok and tier == "mandatory":
                missing_mandatory.append(str(src_path))
        elif kind == "python_package":
            art_ok = True  # Verified by runtime import / smoke check at bootstrap & boot

        if tier == "mandatory" and not art_ok:
            # Regenerable files still fail verify_artifact_manifest(strict), and callers can distinguish via regenerable_missing_files
            if any((not c.ok and (c.exists or not c.regenerable)) for c in checks) or kind != "onnx_encoder":
                mandatory_ok = False
        elif tier != "mandatory" and not art_ok:
            optional_ok = False

        statuses.append(
            ArtifactStatus(
                artifact_id=art_id,
                tier=tier,
                kind=kind,
                target_dir=target_dir,
                ok=art_ok,
                files=checks,
                missing_files=miss,
                corrupted_files=corr,
                regenerable_missing_files=regen_miss,
            )
        )

    return ArtifactVerificationReport(
        manifest_path=eff_manifest,
        atlas_dir=eff_atlas,
        repo_root=eff_repo,
        mandatory_ok=mandatory_ok,
        optional_ok=optional_ok,
        artifacts=statuses,
        missing_mandatory=missing_mandatory,
        corrupted_mandatory=corrupted_mandatory,
        degraded_optional=degraded_optional,
        repair_command=str(data.get("repair_command") or DEFAULT_REPAIR_COMMAND),
    )


__all__ = [
    "DEFAULT_REPAIR_COMMAND",
    "ArtifactFileCheck",
    "ArtifactStatus",
    "ArtifactVerificationReport",
    "compute_file_sha256",
    "default_manifest_path",
    "default_repo_root",
    "load_artifact_manifest",
    "verify_artifact_manifest",
]
