"""AVA-Speech video acquisition, ffprobe inspection, FFmpeg extraction, and verification."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from rei.evaluation.datasets.ava_manifest import (
    DEFAULT_SUBSET_CONFIG_PATH,
    SubsetConfig,
    SubsetEntry,
    load_subset_config,
)

DEFAULT_RAW_VIDEO_DIR = Path("data/raw/ava_speech/videos")
DEFAULT_AUDIO_DIR = Path("data/processed/ava_speech")
DEFAULT_VIDEO_LOCK_PATH = Path("data/local/ava_video_lock.json")
DEFAULT_AUDIO_LOCK_PATH = Path("data/local/ava_audio_lock.json")
DEFAULT_PROBE_PATH = Path("data/local/ava_probe.json")
DEFAULT_ALLOWED_HOSTS: frozenset[str] = frozenset({"s3.amazonaws.com"})

DEFAULT_SEEK_SECONDS = 900.0
DEFAULT_DURATION_SECONDS = 900.0
DEFAULT_SAMPLE_RATE = 16000
DEFAULT_CHANNELS = 1
DEFAULT_SUBTYPE = "PCM_16"
DEFAULT_FRAME_TOLERANCE = 160  # 10 ms at 16 kHz
DEFAULT_MIN_RMS_DBFS = -80.0
DEFAULT_ZERO_RUN_SECONDS = 1.0
DEFAULT_START_TIME_TOL_S = 0.05
DEFAULT_MIN_AUDIO_DURATION_S = 1800.0

EXIT_OK = 0
EXIT_RUNTIME = 1
EXIT_USAGE = 2
EXIT_LOCK_MISMATCH = 3
EXIT_DISK_OR_BUDGET = 7
EXIT_NETWORK_POLICY = 8


class NetworkPolicyError(PermissionError):
    """Raised when a URL or redirect violates the host allow-list."""


class DiskPreflightError(RuntimeError):
    """Raised when free disk space is insufficient for downloads plus margin."""


class LockMismatchError(RuntimeError):
    """Raised when a file on disk disagrees with its recorded lock entry."""


class AcquisitionError(RuntimeError):
    """Raised on HTTP, extraction, or probe failures."""


@dataclass(frozen=True)
class HeadInfo:
    """Metadata returned by an HTTP HEAD preflight request."""

    video_id: str
    filename: str
    url: str
    final_url: str
    final_host: str
    status: int
    content_length: int
    accept_ranges: bool
    content_type: str | None


@dataclass(frozen=True)
class AudioVerifyResult:
    """Acoustic and format verification metrics for an extracted WAV file."""

    video_id: str
    wav_path: str
    passed: bool
    issues: tuple[str, ...]
    sample_rate: int
    channels: int
    subtype: str
    frames: int
    expected_frames: int
    frame_diff: int
    duration_s: float
    rms_dbfs: float | None
    peak_abs: float
    clipping_fraction: float
    dc_offset: float
    zero_run_total_s: float
    zero_run_count: int
    sha256: str
    size_bytes: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "video_id": self.video_id,
            "wav_path": self.wav_path,
            "passed": self.passed,
            "issues": list(self.issues),
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "subtype": self.subtype,
            "frames": self.frames,
            "expected_frames": self.expected_frames,
            "frame_diff": self.frame_diff,
            "duration_s": self.duration_s,
            "rms_dbfs": self.rms_dbfs,
            "peak_abs": self.peak_abs,
            "clipping_fraction": self.clipping_fraction,
            "dc_offset": self.dc_offset,
            "zero_run_total_s": self.zero_run_total_s,
            "zero_run_count": self.zero_run_count,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
        }


def sha256_file_stream(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest using streaming reads."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    os.replace(tmp, path)


def load_json_lock(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"schema_version": "rei.ava_lock/1", "entries": {}}
    return json.loads(path.read_text(encoding="utf-8"))


def select_entries(
    config: SubsetConfig,
    *,
    split: str = "all",
    video_id: str | None = None,
) -> list[SubsetEntry]:
    """Select subset entries filtered by split and optional video ID."""
    if split == "development":
        entries = list(config.development)
    elif split == "held_out":
        entries = list(config.held_out)
    elif split == "all":
        entries = [*config.development, *config.held_out]
    else:
        raise ValueError(f"Unknown split {split!r}; expected development, held_out, or all.")

    if video_id is not None:
        matched = [e for e in entries if e.video_id == video_id]
        if not matched:
            raise ValueError(f"Video ID {video_id!r} not found in split {split!r}.")
        return matched
    return entries


def _check_host(url: str, allowed_hosts: frozenset[str]) -> str:
    parsed = urllib.parse.urlparse(url)
    host = parsed.hostname or ""
    if parsed.scheme not in ("http", "https"):
        raise NetworkPolicyError(f"Disallowed URL scheme in {url!r}.")
    if host not in allowed_hosts:
        raise NetworkPolicyError(
            f"Host {host!r} is not in allowed_download_hosts {sorted(allowed_hosts)}."
        )
    return host


class _AllowListRedirectHandler(urllib.request.HTTPRedirectHandler):
    def __init__(self, allowed_hosts: frozenset[str]) -> None:
        super().__init__()
        self.allowed_hosts = allowed_hosts

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        resolved = urllib.parse.urljoin(req.full_url, newurl)
        _check_host(resolved, self.allowed_hosts)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _build_opener(allowed_hosts: frozenset[str]) -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(_AllowListRedirectHandler(allowed_hosts))


def build_source_url(base_url: str | None, filename: str) -> str:
    if not base_url:
        raise AcquisitionError(
            "source_base_url is not set in subset config. Refusing to guess a URL."
        )
    return f"{base_url.rstrip('/')}/{filename}"


def head_video(
    entry: SubsetEntry,
    url: str,
    *,
    allowed_hosts: frozenset[str] = DEFAULT_ALLOWED_HOSTS,
    timeout_s: float = 20.0,
) -> HeadInfo:
    """Issue a metadata-only HEAD request respecting the host allow-list."""
    _check_host(url, allowed_hosts)
    opener = _build_opener(allowed_hosts)
    req = urllib.request.Request(url, method="HEAD")
    try:
        with opener.open(req, timeout=timeout_s) as resp:
            final_url = resp.geturl()
            final_host = _check_host(final_url, allowed_hosts)
            status = int(resp.status)
            cl_header = resp.headers.get("Content-Length")
            if cl_header is None or not cl_header.strip().isdigit():
                raise AcquisitionError(
                    f"HEAD {url} missing valid Content-Length header (got {cl_header!r})."
                )
            ar_header = (resp.headers.get("Accept-Ranges") or "").lower()
            return HeadInfo(
                video_id=entry.video_id,
                filename=entry.filename,
                url=url,
                final_url=final_url,
                final_host=final_host,
                status=status,
                content_length=int(cl_header),
                accept_ranges="bytes" in ar_header,
                content_type=resp.headers.get("Content-Type"),
            )
    except NetworkPolicyError:
        raise
    except urllib.error.HTTPError as exc:
        raise AcquisitionError(f"HEAD {url} returned HTTP {exc.code}: {exc.reason}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise AcquisitionError(f"HEAD {url} failed: {exc}") from exc


def default_free_bytes(path: Path) -> int:
    probe = path if path.exists() else path.parent
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    return shutil.disk_usage(probe).free


def check_disk_budget(
    total_download_bytes: int,
    target_dir: Path,
    *,
    min_free_disk_gb: float,
    free_bytes_fn: Callable[[Path], int] = default_free_bytes,
) -> tuple[int, int]:
    """Verify free disk accommodates ``total_download_bytes`` plus ``min_free_disk_gb``."""
    free_bytes = int(free_bytes_fn(target_dir))
    margin_bytes = int(min_free_disk_gb * (1024**3))
    required_bytes = total_download_bytes + margin_bytes
    if free_bytes < required_bytes:
        raise DiskPreflightError(
            f"Insufficient free disk at {target_dir}: "
            f"free={free_bytes / 1024**3:.2f} GiB, "
            f"needed={total_download_bytes / 1024**3:.2f} GiB + "
            f"{min_free_disk_gb:.2f} GiB margin = {required_bytes / 1024**3:.2f} GiB."
        )
    return free_bytes, required_bytes


def download_resumable(
    url: str,
    dest: Path,
    *,
    expected_size: int,
    allowed_hosts: frozenset[str] = DEFAULT_ALLOWED_HOSTS,
    timeout_s: float = 60.0,
    max_retries: int = 4,
    chunk_size: int = 1024 * 1024,
    progress_fn: Callable[[str], None] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> int:
    """Download ``url`` to ``dest`` via ``.part`` with HTTP Range resume and retries."""
    _check_host(url, allowed_hosts)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest.with_name(dest.name + ".part")
    opener = _build_opener(allowed_hosts)
    rng = random.Random(0)

    for attempt in range(max_retries + 1):
        existing = part_path.stat().st_size if part_path.exists() else 0
        if existing > expected_size:
            part_path.unlink()
            existing = 0
        if existing == expected_size:
            break

        headers: dict[str, str] = {}
        mode = "wb"
        if existing > 0:
            headers["Range"] = f"bytes={existing}-"
            mode = "ab"

        req = urllib.request.Request(url, headers=headers, method="GET")
        try:
            with opener.open(req, timeout=timeout_s) as resp:
                _check_host(resp.geturl(), allowed_hosts)
                status = int(resp.status)
                if existing > 0 and status == 200:
                    # Server ignored Range; restart cleanly.
                    existing = 0
                    mode = "wb"
                elif existing > 0 and status != 206:
                    raise AcquisitionError(f"Unexpected HTTP {status} for Range request on {url}.")
                elif existing == 0 and status != 200:
                    raise AcquisitionError(f"Unexpected HTTP {status} for GET {url}.")

                downloaded = existing
                last_pct = -10
                with part_path.open(mode) as out:
                    while True:
                        chunk = resp.read(chunk_size)
                        if not chunk:
                            break
                        out.write(chunk)
                        downloaded += len(chunk)
                        if progress_fn and expected_size > 0:
                            pct = int(downloaded * 100 // expected_size)
                            if pct >= last_pct + 20 or pct == 100:
                                last_pct = pct
                                progress_fn(
                                    f"  {dest.name}: {pct:>3}% "
                                    f"({downloaded / 1024**2:.1f}/{expected_size / 1024**2:.1f} MiB)"
                                )

            final_part = part_path.stat().st_size
            if final_part != expected_size:
                raise AcquisitionError(
                    f"Size mismatch for {dest.name}: got {final_part} bytes, "
                    f"expected {expected_size} bytes."
                )
            break
        except NetworkPolicyError:
            raise
        except urllib.error.HTTPError as exc:
            retryable = exc.code in (429, 500, 502, 503, 504)
            if not retryable or attempt >= max_retries:
                raise AcquisitionError(
                    f"GET {url} failed with HTTP {exc.code}: {exc.reason}"
                ) from exc
        except (urllib.error.URLError, TimeoutError, OSError, AcquisitionError) as exc:
            if attempt >= max_retries:
                raise AcquisitionError(
                    f"GET {url} failed after {max_retries + 1} attempts: {exc}"
                ) from exc

        delay = min(16.0, (2.0**attempt)) + rng.uniform(0.0, 0.5)
        if progress_fn:
            progress_fn(f"  {dest.name}: retrying in {delay:.1f}s (attempt {attempt + 2})")
        sleep_fn(delay)

    os.replace(part_path, dest)
    return dest.stat().st_size


def fetch_videos(
    entries: Sequence[SubsetEntry],
    *,
    base_url: str | None,
    video_dir: Path = DEFAULT_RAW_VIDEO_DIR,
    lock_path: Path = DEFAULT_VIDEO_LOCK_PATH,
    allowed_hosts: frozenset[str] = DEFAULT_ALLOWED_HOSTS,
    min_free_disk_gb: float = 30.0,
    dry_run: bool = False,
    force: bool = False,
    free_bytes_fn: Callable[[Path], int] = default_free_bytes,
    progress_fn: Callable[[str], None] | None = print,
    timeout_s: float = 60.0,
    max_retries: int = 4,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Preflight HEAD, verify disk budget, download videos, and write TOFU SHA-256 lock."""
    lock = load_json_lock(lock_path)
    lock_entries: dict[str, Any] = lock.setdefault("entries", {})

    pending: list[tuple[SubsetEntry, str, Path]] = []
    verified_existing = 0

    for entry in entries:
        url = build_source_url(base_url, entry.filename)
        _check_host(url, allowed_hosts)
        dest = video_dir / entry.filename
        if dest.exists() and not force:
            existing_lock = lock_entries.get(entry.video_id)
            actual_size = dest.stat().st_size
            if existing_lock is not None:
                if existing_lock.get("size_bytes") != actual_size:
                    raise LockMismatchError(
                        f"Video {entry.filename} size mismatch against lock: "
                        f"disk={actual_size} != lock={existing_lock.get('size_bytes')}"
                    )
                actual_sha = sha256_file_stream(dest)
                if existing_lock.get("sha256") != actual_sha:
                    raise LockMismatchError(
                        f"Video {entry.filename} SHA-256 mismatch against lock: "
                        f"disk={actual_sha} != lock={existing_lock.get('sha256')}"
                    )
            if progress_fn:
                progress_fn(f"[SKIP] {entry.filename} already exists ({actual_size} bytes)")
            verified_existing += 1
            continue
        pending.append((entry, url, dest))

    heads: list[tuple[SubsetEntry, HeadInfo, Path]] = []
    total_bytes = 0
    for entry, url, dest in pending:
        info = head_video(entry, url, allowed_hosts=allowed_hosts, timeout_s=min(20.0, timeout_s))
        if info.status != 200:
            raise AcquisitionError(f"HEAD {url} returned status {info.status}, expected 200.")
        heads.append((entry, info, dest))
        total_bytes += info.content_length

    free_bytes, required_bytes = check_disk_budget(
        total_bytes,
        video_dir,
        min_free_disk_gb=min_free_disk_gb,
        free_bytes_fn=free_bytes_fn,
    )
    if progress_fn:
        progress_fn(
            f"Download plan: {len(heads)} file(s), "
            f"{total_bytes:,} bytes ({total_bytes / 1024**3:.3f} GiB) | "
            f"Free disk: {free_bytes / 1024**3:.2f} GiB | "
            f"Required (incl. {min_free_disk_gb:.1f} GiB margin): "
            f"{required_bytes / 1024**3:.2f} GiB"
        )

    if dry_run:
        return {
            "dry_run": True,
            "verified_existing": verified_existing,
            "pending_count": len(heads),
            "total_download_bytes": total_bytes,
            "free_bytes": free_bytes,
            "required_bytes": required_bytes,
        }

    for entry, info, dest in heads:
        if progress_fn:
            progress_fn(
                f"[FETCH] {entry.filename} ({info.content_length / 1024**2:.1f} MiB) "
                f"from {info.final_host}"
            )
        download_resumable(
            info.url,
            dest,
            expected_size=info.content_length,
            allowed_hosts=allowed_hosts,
            timeout_s=timeout_s,
            max_retries=max_retries,
            progress_fn=progress_fn,
            sleep_fn=sleep_fn,
        )
        digest = sha256_file_stream(dest)
        lock_entries[entry.video_id] = {
            "video_id": entry.video_id,
            "filename": entry.filename,
            "path": str(dest),
            "size_bytes": info.content_length,
            "sha256": digest,
            "url": info.url,
            "final_host": info.final_host,
            "accept_ranges": info.accept_ranges,
            "content_type": info.content_type,
            "fetched_utc": datetime.now(UTC).isoformat(),
            "trust_model": "trust_on_first_use_no_official_checksum",
        }
        lock["schema_version"] = "rei.ava_video_lock/1"
        lock["note"] = (
            "Trust-on-first-use lock: AVA/CVDF does not publish official video SHA-256 checksums."
        )
        _atomic_write_json(lock_path, lock)

    return {
        "dry_run": False,
        "verified_existing": verified_existing,
        "fetched_count": len(heads),
        "total_download_bytes": total_bytes,
        "free_bytes": free_bytes,
        "lock_path": str(lock_path),
    }


def ffmpeg_version_string() -> str:
    proc = subprocess.run(
        ["ffmpeg", "-version"],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    if proc.returncode != 0:
        return "unknown"
    first = proc.stdout.splitlines()[0].strip() if proc.stdout else "unknown"
    return first


def probe_video(
    entry: SubsetEntry,
    video_path: Path,
    *,
    start_time_tol_s: float = DEFAULT_START_TIME_TOL_S,
    min_audio_duration_s: float = DEFAULT_MIN_AUDIO_DURATION_S,
) -> dict[str, Any]:
    """Run ffprobe JSON inspection on a video file and emit alignment diagnostics."""
    if not video_path.exists():
        raise AcquisitionError(f"Video file not found for probe: {video_path}")

    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(video_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
    if proc.returncode != 0:
        raise AcquisitionError(
            f"ffprobe failed on {video_path} (rc={proc.returncode}): {proc.stderr.strip()}"
        )
    raw = json.loads(proc.stdout)
    fmt = raw.get("format", {})
    streams = raw.get("streams", [])

    def _opt_float(val: Any) -> float | None:
        if val is None or val == "N/A":
            return None
        try:
            return float(val)
        except (TypeError, ValueError):
            return None

    fmt_start = _opt_float(fmt.get("start_time"))
    fmt_dur = _opt_float(fmt.get("duration"))
    bit_rate = int(fmt["bit_rate"]) if fmt.get("bit_rate") and str(fmt["bit_rate"]).isdigit() else None

    audio_streams: list[dict[str, Any]] = []
    video_dur: float | None = None
    for st in streams:
        ctype = st.get("codec_type")
        if ctype == "video" and video_dur is None:
            video_dur = _opt_float(st.get("duration")) or fmt_dur
        elif ctype == "audio":
            tags = st.get("tags") or {}
            audio_streams.append(
                {
                    "index": st.get("index"),
                    "codec_name": st.get("codec_name"),
                    "channels": st.get("channels"),
                    "channel_layout": st.get("channel_layout"),
                    "sample_rate": (
                        int(st["sample_rate"])
                        if st.get("sample_rate") and str(st["sample_rate"]).isdigit()
                        else None
                    ),
                    "language": tags.get("language") or tags.get("LANGUAGE"),
                    "title": tags.get("title"),
                    "start_time": _opt_float(st.get("start_time")),
                    "duration": _opt_float(st.get("duration")) or fmt_dur,
                }
            )

    diagnostics: list[dict[str, Any]] = []
    stop_required = False

    if not audio_streams:
        diagnostics.append(
            {
                "code": "NO_AUDIO_STREAM",
                "severity": "error",
                "message": f"{entry.filename} has no audio stream.",
            }
        )
        stop_required = True
    elif len(audio_streams) > 1:
        langs = {s["language"] or "und" for s in audio_streams}
        severity = "error" if len(langs) > 1 else "warning"
        diagnostics.append(
            {
                "code": "MULTIPLE_AUDIO_STREAMS",
                "severity": severity,
                "message": (
                    f"{entry.filename} has {len(audio_streams)} audio streams "
                    f"(languages={sorted(langs)})."
                ),
            }
        )
        stop_required = True

    if fmt_start is not None and abs(fmt_start) > start_time_tol_s:
        diagnostics.append(
            {
                "code": "NONZERO_FORMAT_START_TIME",
                "severity": "warning",
                "message": f"{entry.filename} format.start_time={fmt_start:.6f}s exceeds ±{start_time_tol_s}s.",
            }
        )

    for ast in audio_streams:
        if ast["start_time"] is not None and abs(ast["start_time"]) > start_time_tol_s:
            diagnostics.append(
                {
                    "code": "NONZERO_AUDIO_START_TIME",
                    "severity": "warning",
                    "message": (
                        f"{entry.filename} audio stream {ast['index']} "
                        f"start_time={ast['start_time']:.6f}s exceeds ±{start_time_tol_s}s."
                    ),
                }
            )
        if ast["duration"] is not None and ast["duration"] < min_audio_duration_s:
            diagnostics.append(
                {
                    "code": "AUDIO_SHORTER_THAN_WINDOW",
                    "severity": "error",
                    "message": (
                        f"{entry.filename} audio stream {ast['index']} "
                        f"duration={ast['duration']:.3f}s < {min_audio_duration_s:.1f}s."
                    ),
                }
            )
            stop_required = True

    return {
        "video_id": entry.video_id,
        "filename": entry.filename,
        "split": entry.split,
        "path": str(video_path),
        "container": fmt.get("format_name"),
        "format_start_time": fmt_start,
        "format_duration": fmt_dur,
        "bit_rate": bit_rate,
        "video_stream_duration": video_dur,
        "audio_streams": audio_streams,
        "diagnostics": diagnostics,
        "stop_required": stop_required,
    }


def probe_videos(
    entries: Sequence[SubsetEntry],
    *,
    video_dir: Path = DEFAULT_RAW_VIDEO_DIR,
    probe_path: Path = DEFAULT_PROBE_PATH,
    start_time_tol_s: float = DEFAULT_START_TIME_TOL_S,
    min_audio_duration_s: float = DEFAULT_MIN_AUDIO_DURATION_S,
) -> dict[str, Any]:
    existing = load_json_lock(probe_path)
    results: dict[str, Any] = dict(existing.get("videos", {}))
    for entry in entries:
        results[entry.video_id] = probe_video(
            entry,
            video_dir / entry.filename,
            start_time_tol_s=start_time_tol_s,
            min_audio_duration_s=min_audio_duration_s,
        )
    payload = {
        "schema_version": "rei.ava_probe/1",
        "probed_utc": datetime.now(UTC).isoformat(),
        "videos": results,
    }
    _atomic_write_json(probe_path, payload)
    return payload


def build_extract_command(
    video_path: Path,
    out_wav: Path,
    *,
    seek_s: float = DEFAULT_SEEK_SECONDS,
    duration_s: float = DEFAULT_DURATION_SECONDS,
    audio_stream_spec: str = "0:a:0",
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    channels: int = DEFAULT_CHANNELS,
) -> list[str]:
    """Build the exact fixed FFmpeg extraction argument list (never a shell string)."""
    return [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{seek_s:g}",
        "-i",
        str(video_path),
        "-t",
        f"{duration_s:g}",
        "-map",
        audio_stream_spec,
        "-vn",
        "-sn",
        "-dn",
        "-ac",
        str(channels),
        "-ar",
        str(sample_rate),
        "-c:a",
        "pcm_s16le",
        "-y",
        str(out_wav),
    ]


def extract_video_audio(
    entry: SubsetEntry,
    video_path: Path,
    out_wav: Path,
    *,
    seek_s: float = DEFAULT_SEEK_SECONDS,
    duration_s: float = DEFAULT_DURATION_SECONDS,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    channels: int = DEFAULT_CHANNELS,
    audio_stream_spec: str = "0:a:0",
) -> tuple[list[str], str]:
    """Extract mono 16 kHz PCM-16 WAV atomically via temp file + rename."""
    if not video_path.exists():
        raise AcquisitionError(f"Video file not found for extraction: {video_path}")
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    tmp_wav = out_wav.with_name(f".{out_wav.stem}.{os.getpid()}.tmp.wav")
    cmd = build_extract_command(
        video_path,
        tmp_wav,
        seek_s=seek_s,
        duration_s=duration_s,
        audio_stream_spec=audio_stream_spec,
        sample_rate=sample_rate,
        channels=channels,
    )
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300, check=False)
    if proc.returncode != 0:
        if tmp_wav.exists():
            tmp_wav.unlink()
        raise AcquisitionError(
            f"ffmpeg extraction failed for {entry.filename} (rc={proc.returncode}): "
            f"{proc.stderr.strip()}"
        )
    os.replace(tmp_wav, out_wav)
    # Return command recording the final output path (not temp path).
    final_cmd = build_extract_command(
        video_path,
        out_wav,
        seek_s=seek_s,
        duration_s=duration_s,
        audio_stream_spec=audio_stream_spec,
        sample_rate=sample_rate,
        channels=channels,
    )
    return final_cmd, ffmpeg_version_string()


def _detect_zero_runs(
    samples_i16: np.ndarray,
    sample_rate: int,
    min_run_seconds: float,
) -> tuple[int, float]:
    """Count contiguous exact-zero runs lasting at least ``min_run_seconds``."""
    min_len = max(1, round(min_run_seconds * sample_rate))
    is_zero = samples_i16 == 0
    if not is_zero.any():
        return 0, 0.0
    padded = np.empty(is_zero.size + 2, dtype=np.bool_)
    padded[0] = False
    padded[1:-1] = is_zero
    padded[-1] = False
    diff = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)
    lengths = ends - starts
    long_runs = lengths[lengths >= min_len]
    return int(long_runs.size), float(long_runs.sum() / sample_rate)


def verify_wav(
    video_id: str,
    wav_path: Path,
    *,
    expected_sample_rate: int = DEFAULT_SAMPLE_RATE,
    expected_channels: int = DEFAULT_CHANNELS,
    expected_subtype: str = DEFAULT_SUBTYPE,
    expected_duration_s: float = DEFAULT_DURATION_SECONDS,
    frame_tolerance: int = DEFAULT_FRAME_TOLERANCE,
    min_rms_dbfs: float = DEFAULT_MIN_RMS_DBFS,
    zero_run_seconds: float = DEFAULT_ZERO_RUN_SECONDS,
) -> AudioVerifyResult:
    """Verify WAV format, frame count, RMS, clipping, DC offset, and dropouts."""
    if not wav_path.exists():
        raise AcquisitionError(f"Extracted WAV not found: {wav_path}")

    info = sf.info(wav_path)
    issues: list[str] = []
    if info.samplerate != expected_sample_rate:
        issues.append(f"sample_rate={info.samplerate} != {expected_sample_rate}")
    if info.channels != expected_channels:
        issues.append(f"channels={info.channels} != {expected_channels}")
    if info.subtype != expected_subtype:
        issues.append(f"subtype={info.subtype} != {expected_subtype}")

    expected_frames = round(expected_duration_s * expected_sample_rate)
    frame_diff = int(info.frames - expected_frames)
    if abs(frame_diff) > frame_tolerance:
        issues.append(
            f"frame_count={info.frames} differs from expected={expected_frames} "
            f"by {frame_diff:+d} (tol=±{frame_tolerance})"
        )

    samples_i16, _ = sf.read(wav_path, dtype="int16", always_2d=False)
    arr = np.asarray(samples_i16)
    if arr.ndim > 1:
        arr_flat = arr.reshape(-1)
    else:
        arr_flat = arr

    if arr_flat.size == 0:
        rms_dbfs: float | None = None
        peak_abs = 0.0
        clipping_frac = 0.0
        dc_offset = 0.0
        zero_count, zero_total_s = 0, 0.0
        issues.append("audio_empty")
    else:
        norm = arr_flat.astype(np.float64) / 32768.0
        rms = float(np.sqrt(np.mean(norm * norm)))
        rms_dbfs = float(20.0 * math.log10(rms)) if rms > 0.0 else None
        if rms_dbfs is None or rms_dbfs < min_rms_dbfs:
            issues.append(f"audio_silent (rms_dbfs={rms_dbfs}, floor={min_rms_dbfs})")
        peak_abs = float(np.max(np.abs(norm)))
        clipping_frac = float(np.count_nonzero(np.abs(arr_flat.astype(np.int32)) >= 32767) / arr_flat.size)
        dc_offset = float(np.mean(norm))
        zero_count, zero_total_s = _detect_zero_runs(
            arr_flat, info.samplerate or expected_sample_rate, zero_run_seconds
        )

    digest = sha256_file_stream(wav_path)
    return AudioVerifyResult(
        video_id=video_id,
        wav_path=str(wav_path),
        passed=len(issues) == 0,
        issues=tuple(issues),
        sample_rate=int(info.samplerate),
        channels=int(info.channels),
        subtype=str(info.subtype),
        frames=int(info.frames),
        expected_frames=expected_frames,
        frame_diff=frame_diff,
        duration_s=float(info.duration),
        rms_dbfs=rms_dbfs,
        peak_abs=peak_abs,
        clipping_fraction=clipping_frac,
        dc_offset=dc_offset,
        zero_run_total_s=zero_total_s,
        zero_run_count=zero_count,
        sha256=digest,
        size_bytes=wav_path.stat().st_size,
    )


def extract_and_lock(
    entries: Sequence[SubsetEntry],
    *,
    video_dir: Path = DEFAULT_RAW_VIDEO_DIR,
    audio_dir: Path = DEFAULT_AUDIO_DIR,
    video_lock_path: Path = DEFAULT_VIDEO_LOCK_PATH,
    audio_lock_path: Path = DEFAULT_AUDIO_LOCK_PATH,
    seek_s: float = DEFAULT_SEEK_SECONDS,
    duration_s: float = DEFAULT_DURATION_SECONDS,
    force: bool = False,
    frame_tolerance: int = DEFAULT_FRAME_TOLERANCE,
    min_rms_dbfs: float = DEFAULT_MIN_RMS_DBFS,
    progress_fn: Callable[[str], None] | None = print,
) -> dict[str, Any]:
    """Extract WAVs for entries and record provenance/verification in audio lock."""
    vlock = load_json_lock(video_lock_path).get("entries", {})
    alock = load_json_lock(audio_lock_path)
    aentries: dict[str, Any] = alock.setdefault("entries", {})

    for entry in entries:
        video_path = video_dir / entry.filename
        out_wav = audio_dir / f"{entry.video_id}.wav"
        if out_wav.exists() and not force:
            if progress_fn:
                progress_fn(f"[SKIP] {out_wav} already exists")
            continue
        if progress_fn:
            progress_fn(f"[EXTRACT] {entry.filename} -> {out_wav.name}")
        cmd, ffver = extract_video_audio(
            entry,
            video_path,
            out_wav,
            seek_s=seek_s,
            duration_s=duration_s,
        )
        vmeta = vlock.get(entry.video_id, {})
        verify = verify_wav(
            entry.video_id,
            out_wav,
            expected_duration_s=duration_s,
            frame_tolerance=frame_tolerance,
            min_rms_dbfs=min_rms_dbfs,
        )
        aentries[entry.video_id] = {
            "video_id": entry.video_id,
            "filename": entry.filename,
            "split": entry.split,
            "wav_path": str(out_wav),
            "source_video_sha256": vmeta.get("sha256"),
            "seek_seconds": seek_s,
            "duration_seconds": duration_s,
            "ffmpeg_version": ffver,
            "ffmpeg_command": cmd,
            "extracted_utc": datetime.now(UTC).isoformat(),
            "verification": verify.to_dict(),
            "sha256": verify.sha256,
            "size_bytes": verify.size_bytes,
        }
        alock["schema_version"] = "rei.ava_audio_lock/1"
        _atomic_write_json(audio_lock_path, alock)
        if progress_fn:
            status = "PASS" if verify.passed else f"FAIL ({'; '.join(verify.issues)})"
            progress_fn(
                f"  [{status}] frames={verify.frames} (diff={verify.frame_diff:+d}) "
                f"rms={verify.rms_dbfs:.2f}dBFS sha256={verify.sha256[:12]}"
                if verify.rms_dbfs is not None
                else f"  [{status}] frames={verify.frames} rms=None"
            )
    return alock


def verify_locked_audio(
    entries: Sequence[SubsetEntry],
    *,
    audio_dir: Path = DEFAULT_AUDIO_DIR,
    audio_lock_path: Path = DEFAULT_AUDIO_LOCK_PATH,
    expected_duration_s: float = DEFAULT_DURATION_SECONDS,
    frame_tolerance: int = DEFAULT_FRAME_TOLERANCE,
    min_rms_dbfs: float = DEFAULT_MIN_RMS_DBFS,
) -> list[AudioVerifyResult]:
    """Verify every extracted WAV against format constraints and ``ava_audio_lock.json``."""
    alock = load_json_lock(audio_lock_path).get("entries", {})
    results: list[AudioVerifyResult] = []
    for entry in entries:
        wav_path = audio_dir / f"{entry.video_id}.wav"
        if entry.video_id not in alock:
            raise LockMismatchError(
                f"Missing audio lock entry for {entry.video_id!r} in {audio_lock_path}. "
                "Run: uv run python scripts/ava_prepare.py extract"
            )
        lock_entry = alock[entry.video_id]
        res = verify_wav(
            entry.video_id,
            wav_path,
            expected_duration_s=expected_duration_s,
            frame_tolerance=frame_tolerance,
            min_rms_dbfs=min_rms_dbfs,
        )
        issues = list(res.issues)
        if res.sha256 != lock_entry.get("sha256"):
            issues.append(
                f"sha256_mismatch (disk={res.sha256[:12]} != lock={str(lock_entry.get('sha256'))[:12]})"
            )
        if res.size_bytes != lock_entry.get("size_bytes"):
            issues.append(
                f"size_mismatch (disk={res.size_bytes} != lock={lock_entry.get('size_bytes')})"
            )
        if len(issues) != len(res.issues):
            res = AudioVerifyResult(
                **{
                    **res.to_dict(),
                    "passed": False,
                    "issues": tuple(issues),
                }
            )
        results.append(res)
    return results


def check_extraction_reproducibility(
    entry: SubsetEntry,
    *,
    video_dir: Path = DEFAULT_RAW_VIDEO_DIR,
    audio_dir: Path = DEFAULT_AUDIO_DIR,
    audio_lock_path: Path = DEFAULT_AUDIO_LOCK_PATH,
    temp_dir: Path = Path("data/local"),
    seek_s: float = DEFAULT_SEEK_SECONDS,
    duration_s: float = DEFAULT_DURATION_SECONDS,
) -> dict[str, Any]:
    """Re-extract one video to a temp file and compare bytes/samples against locked WAV."""
    video_path = video_dir / entry.filename
    locked_wav = audio_dir / f"{entry.video_id}.wav"
    temp_dir.mkdir(parents=True, exist_ok=True)
    tmp_wav = temp_dir / f".repro_{entry.video_id}.wav"
    try:
        _, ffver = extract_video_audio(
            entry, video_path, tmp_wav, seek_s=seek_s, duration_s=duration_s
        )
        repro_sha = sha256_file_stream(tmp_wav)
        locked_sha = sha256_file_stream(locked_wav)
        byte_identical = repro_sha == locked_sha
        max_abs_diff = 0
        if not byte_identical:
            a, _ = sf.read(locked_wav, dtype="int16", always_2d=False)
            b, _ = sf.read(tmp_wav, dtype="int16", always_2d=False)
            n = min(len(a), len(b))
            max_abs_diff = int(np.max(np.abs(a[:n].astype(np.int32) - b[:n].astype(np.int32)))) if n else 0
        return {
            "video_id": entry.video_id,
            "ffmpeg_version": ffver,
            "locked_sha256": locked_sha,
            "repro_sha256": repro_sha,
            "byte_identical": byte_identical,
            "max_abs_sample_diff": max_abs_diff,
        }
    finally:
        if tmp_wav.exists():
            tmp_wav.unlink()


def load_subset_and_entries(
    config_path: Path = DEFAULT_SUBSET_CONFIG_PATH,
    *,
    split: str = "all",
    video_id: str | None = None,
) -> tuple[SubsetConfig, list[SubsetEntry]]:
    cfg = load_subset_config(config_path)
    return cfg, select_entries(cfg, split=split, video_id=video_id)
