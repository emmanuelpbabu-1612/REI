"""Fail-safe provenance, environment capture, and canonical hashing."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def canonical_json(obj: Any) -> str:
    """Serialize a JSON-compatible object deterministically for hashing."""
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def config_hash(config: Mapping[str, Any]) -> str:
    """Compute SHA-256 hex digest of canonical JSON representation of a config."""
    return hashlib.sha256(canonical_json(config).encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def md5_file(path: Path) -> str:
    """Compute MD5 hex digest of a file."""
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def _run_git(args: Sequence[str], *, cwd: Path | None = None) -> tuple[str | None, str | None]:
    """Run a read-only git command with a short timeout."""
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(cwd) if cwd is not None else None,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return None, str(exc)
    if proc.returncode != 0:
        return None, proc.stderr.strip() or f"git exited {proc.returncode}"
    return proc.stdout.strip(), None


def _pkg_version(name: str) -> tuple[str | None, str | None]:
    try:
        return importlib.metadata.version(name), None
    except importlib.metadata.PackageNotFoundError as exc:
        return None, str(exc)


def collect_provenance(
    *,
    argv: Sequence[str] | None = None,
    manifest_sha256: str | None = None,
    repo_dir: Path | None = None,
) -> dict[str, Any]:
    """Collect runtime provenance without crashing if any external lookup fails."""
    errors: dict[str, str] = {}

    git_commit, err = _run_git(["rev-parse", "HEAD"], cwd=repo_dir)
    if err:
        errors["git_commit"] = err
    git_branch, err = _run_git(["rev-parse", "--abbrev-ref", "HEAD"], cwd=repo_dir)
    if err:
        errors["git_branch"] = err
    status_out, err = _run_git(["status", "--porcelain"], cwd=repo_dir)
    if err:
        errors["git_dirty"] = err
        git_dirty: bool | None = None
    else:
        git_dirty = bool(status_out)

    numpy_ver, err = _pkg_version("numpy")
    if err:
        errors["numpy_version"] = err
    scipy_ver, err = _pkg_version("scipy")
    if err:
        errors["scipy_version"] = err
    webrtc_ver, err = _pkg_version("webrtcvad-wheels")
    if err:
        errors["webrtc_version"] = err
    rei_ver, err = _pkg_version("rei-vad")
    if err:
        errors["rei_version"] = err

    return {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "argv": list(argv) if argv is not None else list(sys.argv),
        "git_commit": git_commit,
        "git_branch": git_branch,
        "git_dirty": git_dirty,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "numpy_version": numpy_ver,
        "scipy_version": scipy_ver,
        "webrtc_version": webrtc_ver,
        "rei_version": rei_ver,
        "manifest_sha256": manifest_sha256,
        "lookup_errors": errors or None,
    }
