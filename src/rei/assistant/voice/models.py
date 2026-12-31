"""Explicit offline-first model/voice asset fetcher and SHA-256 lockfile manager."""

from __future__ import annotations

import hashlib
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..core.network import NetworkGateway, NetworkMode

DEFAULT_MODELS_DIR = Path.home() / ".local/share/rei/models"
DEFAULT_LOCK_PATH = Path("docs/assistant/voice_assets.lock.json")

ALLOWED_ASSET_HOSTS: frozenset[str] = frozenset(
    {
        "huggingface.co",
        "cdn-lfs.huggingface.co",
        "cdn-lfs-us-1.huggingface.co",
        "cdn-lfs-eu-1.huggingface.co",
        "cas-bridge.xethub.hf.co",
        "us.gcp.cdn.hf.co",
        "us.aws.cdn.hf.co",
    }
)


@dataclass(frozen=True)
class AssetSpec:
    asset_id: str
    repo_id: str
    revision: str
    files: tuple[str, ...]
    subdir: str
    licence: str


ASSETS: dict[str, AssetSpec] = {
    "whisper-base": AssetSpec(
        asset_id="whisper-base",
        repo_id="Systran/faster-whisper-base",
        revision="ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66",
        files=("config.json", "model.bin", "tokenizer.json", "vocabulary.txt"),
        subdir="whisper/base",
        licence="MIT",
    ),
    "whisper-small": AssetSpec(
        asset_id="whisper-small",
        repo_id="Systran/faster-whisper-small",
        revision="536b0662742c02347bc0e980a01041f333bce120",
        files=("config.json", "model.bin", "tokenizer.json", "vocabulary.txt"),
        subdir="whisper/small",
        licence="MIT",
    ),
    "piper-kristin": AssetSpec(
        asset_id="piper-kristin",
        repo_id="rhasspy/piper-voices",
        revision="8d2c956a41f53fda9e69322732b123196795ab29",
        files=(
            "en/en_US/kristin/medium/en_US-kristin-medium.onnx",
            "en/en_US/kristin/medium/en_US-kristin-medium.onnx.json",
            "en/en_US/kristin/medium/MODEL_CARD",
        ),
        subdir="piper/en_US-kristin-medium",
        licence="Public domain per MODEL_CARD",
    ),
}


@dataclass(frozen=True)
class UpstreamEvidence:
    """Content identity obtained from the upstream Hugging Face tree API."""

    kind: str  # "lfs_sha256" or "git_blob_oid"
    value: str
    revision: str
    source: str = "Hugging Face model tree API"


# Evidence captured from `huggingface.co/api/models/<repo>/tree/<revision>`.
# LFS files expose an upstream SHA-256 (lfs.oid); non-LFS files expose a git
# blob object ID which is reproducible locally as SHA-1("blob <size>\0" + bytes).
# Without matching evidence here a lockfile hash is trust-on-first-use (TOFU).
UPSTREAM_EVIDENCE: dict[str, dict[str, UpstreamEvidence]] = {
    "whisper-base": {
        "config.json": UpstreamEvidence(
            "git_blob_oid",
            "867cf1a0fece1394e01d55e287ba2f09a577c046",
            "ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66",
        ),
        "model.bin": UpstreamEvidence(
            "lfs_sha256",
            "d01c3014881c9c6f3133c182f3d2887eb6ca1c789a7538c5c007196857a0a6a9",
            "ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66",
        ),
        "tokenizer.json": UpstreamEvidence(
            "git_blob_oid",
            "7818adb6de9fa3064d3ff81226fdd675be1f6344",
            "ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66",
        ),
        "vocabulary.txt": UpstreamEvidence(
            "git_blob_oid",
            "c9074644d9d1205686f16d411564729461324b75",
            "ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66",
        ),
    },
    "whisper-small": {
        "config.json": UpstreamEvidence(
            "git_blob_oid",
            "e5047537059bd8f182d9ca64c470201585015187",
            "536b0662742c02347bc0e980a01041f333bce120",
        ),
        "model.bin": UpstreamEvidence(
            "lfs_sha256",
            "3e305921506d8872816023e4c273e75d2419fb89b24da97b4fe7bce14170d671",
            "536b0662742c02347bc0e980a01041f333bce120",
        ),
        "tokenizer.json": UpstreamEvidence(
            "git_blob_oid",
            "7818adb6de9fa3064d3ff81226fdd675be1f6344",
            "536b0662742c02347bc0e980a01041f333bce120",
        ),
        "vocabulary.txt": UpstreamEvidence(
            "git_blob_oid",
            "c9074644d9d1205686f16d411564729461324b75",
            "536b0662742c02347bc0e980a01041f333bce120",
        ),
    },
    "piper-kristin": {
        "en_US-kristin-medium.onnx": UpstreamEvidence(
            "lfs_sha256",
            "5849957f929cbf720c258f8458692d6103fff2f0e3d3b19c8259474bb06a18d4",
            "8d2c956a41f53fda9e69322732b123196795ab29",
        ),
        "en_US-kristin-medium.onnx.json": UpstreamEvidence(
            "git_blob_oid",
            "e94be84ab0dc3532b4b2b48cbb1f5d4a8746bedd",
            "8d2c956a41f53fda9e69322732b123196795ab29",
        ),
        "MODEL_CARD": UpstreamEvidence(
            "git_blob_oid",
            "40000a8e64cf5deb284a999cda92af78cdae783a",
            "8d2c956a41f53fda9e69322732b123196795ab29",
        ),
    },
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def git_blob_oid(path: Path) -> str:
    """Compute Git's blob object ID (SHA-1) for a file."""
    path = Path(path)
    digest = hashlib.sha1()
    digest.update(f"blob {path.stat().st_size}\0".encode("ascii"))
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def observed_upstream_value(path: Path, kind: str) -> str:
    if kind == "lfs_sha256":
        return sha256_file(path)
    if kind == "git_blob_oid":
        return git_blob_oid(path)
    raise ValueError(f"Unsupported upstream evidence kind: {kind!r}")


def verify_assets_report(
    lock_path: Path = DEFAULT_LOCK_PATH,
    *,
    evidence: dict[str, dict[str, UpstreamEvidence]] | None = None,
) -> tuple[bool, list[str], list[dict[str, Any]]]:
    """Return per-file verification status with upstream vs TOFU labels.

    ``upstream-verified`` means the local bytes match both the lockfile SHA-256
    and an independently recorded upstream object identity (LFS SHA-256 or Git
    blob OID). ``TOFU`` means only the lockfile hash is available, so the file
    is trusted from first download rather than authenticated upstream.
    """
    evidence_map = UPSTREAM_EVIDENCE if evidence is None else evidence
    if not lock_path.exists():
        return False, [f"lockfile missing: {lock_path}"], []
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    issues: list[str] = []
    reports: list[dict[str, Any]] = []
    for asset_id, entry in lock.get("assets", {}).items():
        for fmeta in entry.get("files", []):
            path = Path(fmeta["path"])
            name = path.name
            expected_lock = str(fmeta.get("sha256", ""))
            item: dict[str, Any] = {
                "asset_id": asset_id,
                "file": name,
                "path": str(path),
                "lock_sha256": expected_lock,
                "upstream_kind": None,
                "upstream_expected": None,
                "upstream_observed": None,
                "upstream_revision": None,
                "status": "TOFU",
            }
            if not path.exists():
                item["status"] = "missing"
                issues.append(f"{asset_id}: missing {path}")
                reports.append(item)
                continue
            actual_sha = sha256_file(path)
            item["sha256"] = actual_sha
            if actual_sha != expected_lock:
                item["status"] = "mismatch"
                issues.append(f"{asset_id}: sha256 mismatch on {path.name}")
                reports.append(item)
                continue
            ev = evidence_map.get(asset_id, {}).get(name)
            if ev is None:
                reports.append(item)
                continue
            observed = observed_upstream_value(path, ev.kind)
            item.update(
                {
                    "upstream_kind": ev.kind,
                    "upstream_expected": ev.value,
                    "upstream_observed": observed,
                    "upstream_revision": ev.revision,
                    "upstream_source": ev.source,
                }
            )
            if observed != ev.value:
                item["status"] = "mismatch"
                issues.append(
                    f"{asset_id}: upstream {ev.kind} mismatch on {name} "
                    f"({observed} != {ev.value})"
                )
            else:
                item["status"] = "upstream-verified"
            reports.append(item)
    return len(issues) == 0, issues, reports


class _RecordingRedirectHandler(urllib.request.HTTPRedirectHandler):
    def __init__(
        self,
        gateway: NetworkGateway,
        redirect_hosts: list[str],
    ) -> None:
        super().__init__()
        self.gateway = gateway
        self.redirect_hosts = redirect_hosts

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        resolved = urllib.parse.urljoin(req.full_url, newurl)
        host = (urllib.parse.urlparse(resolved).hostname or "").lower()
        self.gateway.check_url(resolved)
        if host not in self.redirect_hosts:
            self.redirect_hosts.append(host)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _download_with_resume(
    url: str,
    dest: Path,
    gateway: NetworkGateway,
    redirect_hosts: list[str],
    timeout_s: float = 60.0,
) -> tuple[int, str | None]:
    gateway.check_url(url)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    existing = part.stat().st_size if part.exists() else 0
    headers: dict[str, str] = {}
    mode = "wb"
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"
        mode = "ab"

    opener = urllib.request.build_opener(_RecordingRedirectHandler(gateway, redirect_hosts))
    req = urllib.request.Request(url, headers=headers, method="GET")
    with opener.open(req, timeout=timeout_s) as resp:
        final_url = resp.geturl()
        gateway.check_url(final_url)
        final_host = (urllib.parse.urlparse(final_url).hostname or "").lower()
        if final_host not in redirect_hosts:
            redirect_hosts.append(final_host)
        etag = resp.headers.get("X-Linked-ETag") or resp.headers.get("ETag")
        if existing > 0 and resp.status == 200:
            mode = "wb"
        with part.open(mode) as out:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
    os.replace(part, dest)
    return dest.stat().st_size, etag


def fetch_asset(
    asset_id: str,
    *,
    models_dir: Path = DEFAULT_MODELS_DIR,
    lock_path: Path = DEFAULT_LOCK_PATH,
    allowed_hosts: frozenset[str] = ALLOWED_ASSET_HOSTS,
) -> dict[str, Any]:
    """Download an approved model/voice asset and record SHA-256 hashes in the lock."""
    if asset_id not in ASSETS:
        raise ValueError(f"Unknown asset_id {asset_id!r}. Approved: {sorted(ASSETS)}")
    spec = ASSETS[asset_id]
    gateway = NetworkGateway(
        mode=NetworkMode.ALLOW_LISTED_PROVIDERS,
        allowed_providers=tuple(allowed_hosts),
    )

    lock: dict[str, Any] = {"schema_version": "rei.voice_assets_lock/1", "assets": {}}
    if lock_path.exists():
        lock = json.loads(lock_path.read_text(encoding="utf-8"))

    target_dir = Path(models_dir) / spec.subdir
    files_meta: list[dict[str, Any]] = []
    redirect_hosts: list[str] = []
    total_bytes = 0

    for rel in spec.files:
        url = f"https://huggingface.co/{spec.repo_id}/resolve/{spec.revision}/{rel}"
        out_path = target_dir / Path(rel).name
        if not out_path.exists():
            size, etag = _download_with_resume(url, out_path, gateway, redirect_hosts)
        else:
            size = out_path.stat().st_size
            etag = None
        digest = sha256_file(out_path)
        total_bytes += size
        files_meta.append(
            {
                "path": str(out_path),
                "source_url": url,
                "size_bytes": size,
                "sha256": digest,
                "linked_etag": etag,
            }
        )

    entry = {
        "asset_id": spec.asset_id,
        "repo_id": spec.repo_id,
        "revision": spec.revision,
        "licence": spec.licence,
        "local_dir": str(target_dir),
        "total_bytes": total_bytes,
        "redirect_hosts_seen": sorted(set(redirect_hosts)),
        "fetched_utc": datetime.now(UTC).isoformat(),
        "files": files_meta,
    }
    lock.setdefault("assets", {})[asset_id] = entry
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    return entry


def verify_assets_lock(
    lock_path: Path = DEFAULT_LOCK_PATH,
) -> tuple[bool, list[str]]:
    """Verify every locked model/voice file exists and matches its SHA-256."""
    ok, issues, _reports = verify_assets_report(lock_path)
    return ok, issues
