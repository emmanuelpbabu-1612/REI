"""Offline tests for AVA-Speech acquisition, HTTP Range resume, ffprobe, extract, and verify."""

from __future__ import annotations

import http.server
import shutil
import subprocess
import threading
from typing import ClassVar

import numpy as np
import pytest
import soundfile as sf

from rei.evaluation.datasets.ava_acquire import (
    AcquisitionError,
    DiskPreflightError,
    LockMismatchError,
    NetworkPolicyError,
    download_resumable,
    extract_video_audio,
    fetch_videos,
    probe_video,
    verify_locked_audio,
    verify_wav,
)
from rei.evaluation.datasets.ava_manifest import SubsetEntry

HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None
requires_ffmpeg = pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg/ffprobe not installed on PATH")


class _RangeHandler(http.server.BaseHTTPRequestHandler):
    payloads: ClassVar[dict[str, bytes]] = {}
    fail_counts: ClassVar[dict[str, int]] = {}
    seen_hits: ClassVar[dict[str, int]] = {}
    redirect_map: ClassVar[dict[str, str]] = {}
    truncate_first: ClassVar[set[str]] = set()
    wrong_cl: ClassVar[set[str]] = set()

    def log_message(self, format, *args):
        return

    def _serve(self, head_only: bool) -> None:
        key = self.path.lstrip("/")
        if key in self.redirect_map:
            self.send_response(302)
            self.send_header("Location", self.redirect_map[key])
            self.end_headers()
            return
        if key not in self.payloads:
            self.send_response(404)
            self.end_headers()
            return
        hits = self.seen_hits.get(key, 0) + 1
        self.seen_hits[key] = hits
        if key in self.fail_counts and hits <= self.fail_counts[key]:
            self.send_response(500)
            self.end_headers()
            return

        data = self.payloads[key]
        rng = self.headers.get("Range")
        if rng and rng.startswith("bytes="):
            start_s = rng.split("=", 1)[1].split("-", 1)[0]
            start = int(start_s)
            body = data[start:]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{len(data)-1}/{len(data)}")
            self.send_header("Content-Length", str(len(body)))
        else:
            body = data
            self.send_response(200)
            cl = len(body) + 10 if key in self.wrong_cl else len(body)
            self.send_header("Content-Length", str(cl))
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()
        if head_only:
            return
        if key in self.truncate_first:
            self.truncate_first.remove(key)
            self.wfile.write(body[: len(body) // 2])
            return
        self.wfile.write(body)

    def do_HEAD(self):
        self._serve(head_only=True)

    def do_GET(self):
        self._serve(head_only=False)


@pytest.fixture
def local_server():
    handler = type(
        "_TestHandler",
        (_RangeHandler,),
        {
            "payloads": {},
            "fail_counts": {},
            "seen_hits": {},
            "redirect_map": {},
            "truncate_first": set(),
            "wrong_cl": set(),
        },
    )
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        yield f"http://{host}:{port}", handler
    finally:
        server.shutdown()
        server.server_close()


def test_fetch_full_dryrun_no_overwrite_and_lock_mismatch(tmp_path, local_server):
    base_url, handler = local_server
    handler.payloads["v1.mkv"] = b"0123456789" * 100
    entry = SubsetEntry("v1", "v1.mkv", "development")
    vdir = tmp_path / "videos"
    lock = tmp_path / "lock.json"

    # dry-run writes nothing
    res = fetch_videos(
        [entry],
        base_url=base_url,
        video_dir=vdir,
        lock_path=lock,
        allowed_hosts=frozenset({"127.0.0.1"}),
        min_free_disk_gb=0.0,
        dry_run=True,
        progress_fn=None,
    )
    assert res["dry_run"] is True
    assert not (vdir / "v1.mkv").exists()
    assert not lock.exists()

    # full download + lock
    res = fetch_videos(
        [entry],
        base_url=base_url,
        video_dir=vdir,
        lock_path=lock,
        allowed_hosts=frozenset({"127.0.0.1"}),
        min_free_disk_gb=0.0,
        progress_fn=None,
    )
    assert res["fetched_count"] == 1
    assert (vdir / "v1.mkv").read_bytes() == handler.payloads["v1.mkv"]

    # existing complete file is skipped without overwriting
    res2 = fetch_videos(
        [entry],
        base_url=base_url,
        video_dir=vdir,
        lock_path=lock,
        allowed_hosts=frozenset({"127.0.0.1"}),
        min_free_disk_gb=0.0,
        progress_fn=None,
    )
    assert res2["verified_existing"] == 1
    assert res2["fetched_count"] == 0

    # tamper file -> LockMismatchError
    (vdir / "v1.mkv").write_bytes(b"X" * len(handler.payloads["v1.mkv"]))
    with pytest.raises(LockMismatchError):
        fetch_videos(
            [entry],
            base_url=base_url,
            video_dir=vdir,
            lock_path=lock,
            allowed_hosts=frozenset({"127.0.0.1"}),
            min_free_disk_gb=0.0,
            progress_fn=None,
        )


def test_download_range_resume_and_errors(tmp_path, local_server):
    base_url, handler = local_server
    data = bytes(range(256)) * 4
    handler.payloads["resume.bin"] = data
    handler.truncate_first.add("resume.bin")
    dest = tmp_path / "resume.bin"
    size = download_resumable(
        f"{base_url}/resume.bin",
        dest,
        expected_size=len(data),
        allowed_hosts=frozenset({"127.0.0.1"}),
        max_retries=2,
        sleep_fn=lambda _: None,
    )
    assert size == len(data)
    assert dest.read_bytes() == data

    # Wrong Content-Length / short body fails
    handler.payloads["short.bin"] = b"abc"
    handler.wrong_cl.add("short.bin")
    with pytest.raises(AcquisitionError):
        download_resumable(
            f"{base_url}/short.bin",
            tmp_path / "short.bin",
            expected_size=13,
            allowed_hosts=frozenset({"127.0.0.1"}),
            max_retries=1,
            sleep_fn=lambda _: None,
        )

    # 404 fails cleanly
    with pytest.raises(AcquisitionError, match="404"):
        download_resumable(
            f"{base_url}/missing.bin",
            tmp_path / "missing.bin",
            expected_size=10,
            allowed_hosts=frozenset({"127.0.0.1"}),
            max_retries=0,
            sleep_fn=lambda _: None,
        )

    # 500 with retry then failure
    handler.payloads["err500.bin"] = b"ok"
    handler.fail_counts["err500.bin"] = 10
    with pytest.raises(AcquisitionError, match="500"):
        download_resumable(
            f"{base_url}/err500.bin",
            tmp_path / "err500.bin",
            expected_size=2,
            allowed_hosts=frozenset({"127.0.0.1"}),
            max_retries=1,
            sleep_fn=lambda _: None,
        )


def test_redirect_to_disallowed_host_and_disk_preflight(tmp_path, local_server):
    base_url, handler = local_server
    handler.redirect_map["bad.mkv"] = "http://evil.example.com/bad.mkv"
    entry = SubsetEntry("bad", "bad.mkv", "development")
    with pytest.raises(NetworkPolicyError):
        fetch_videos(
            [entry],
            base_url=base_url,
            video_dir=tmp_path / "v",
            lock_path=tmp_path / "l.json",
            allowed_hosts=frozenset({"127.0.0.1"}),
            min_free_disk_gb=0.0,
            progress_fn=None,
        )

    handler.payloads["ok.mkv"] = b"x" * 1024
    ok_entry = SubsetEntry("ok", "ok.mkv", "development")
    with pytest.raises(DiskPreflightError):
        fetch_videos(
            [ok_entry],
            base_url=base_url,
            video_dir=tmp_path / "v",
            lock_path=tmp_path / "l.json",
            allowed_hosts=frozenset({"127.0.0.1"}),
            min_free_disk_gb=10.0,
            free_bytes_fn=lambda _p: 1024,
            progress_fn=None,
        )


@requires_ffmpeg
@pytest.mark.parametrize("ext,codec", [("mkv", "libopus"), ("mp4", "aac"), ("webm", "libopus")])
def test_probe_and_extract_containers(tmp_path, ext, codec):
    media = tmp_path / f"sample.{ext}"
    # 12s silence + 4s 440Hz tone (tone starts at 12.0s)
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=64x64:d=16:r=10",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=16:sample_rate=48000",
        "-af",
        "volume=enable='between(t,0,12)':volume=0",
        "-c:v",
        "libvpx" if ext == "webm" else "mpeg4",
        "-c:a",
        codec,
        "-y",
        str(media),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        pytest.skip(f"ffmpeg encoder {codec} unavailable: {proc.stderr.strip()}")

    entry = SubsetEntry("t1", media.name, "development")
    probe = probe_video(entry, media, min_audio_duration_s=10.0)
    assert len(probe["audio_streams"]) == 1
    assert not probe["stop_required"]

    out_wav = tmp_path / "t1.wav"
    extract_video_audio(entry, media, out_wav, seek_s=10.0, duration_s=6.0)
    res = verify_wav("t1", out_wav, expected_duration_s=6.0, frame_tolerance=320)
    assert res.passed, res.issues
    assert res.sample_rate == 16000
    assert res.channels == 1

    # Tone should start near t = 2.0s inside extracted audio (12.0 - 10.0)
    samples, sr = sf.read(out_wav, dtype="float32")
    energy = np.abs(samples) > 0.01
    onset_s = float(np.flatnonzero(energy)[0]) / sr
    assert abs(onset_s - 2.0) < 0.15


@requires_ffmpeg
def test_probe_multi_audio_and_no_audio_flags(tmp_path):
    multi = tmp_path / "multi.mkv"
    cmd_multi = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
        "-f", "lavfi", "-i", "sine=frequency=880:duration=2",
        "-map", "0:a", "-map", "1:a",
        "-metadata:s:a:0", "language=eng",
        "-metadata:s:a:1", "language=spa",
        "-y", str(multi),
    ]
    assert subprocess.run(cmd_multi, check=False).returncode == 0
    probe = probe_video(SubsetEntry("m1", "multi.mkv", "development"), multi, min_audio_duration_s=1.0)
    assert probe["stop_required"] is True
    assert any(d["code"] == "MULTIPLE_AUDIO_STREAMS" for d in probe["diagnostics"])

    noaud = tmp_path / "noaud.mp4"
    cmd_noaud = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", "color=c=black:s=64x64:d=2:r=10",
        "-y", str(noaud),
    ]
    assert subprocess.run(cmd_noaud, check=False).returncode == 0
    p_no = probe_video(SubsetEntry("n1", "noaud.mp4", "development"), noaud, min_audio_duration_s=1.0)
    assert p_no["stop_required"] is True
    assert any(d["code"] == "NO_AUDIO_STREAM" for d in p_no["diagnostics"])


def test_verify_wav_detects_silence_clipping_rate_length_and_tamper(tmp_path):
    # Silent
    silent = tmp_path / "silent.wav"
    sf.write(silent, np.zeros(16000, dtype=np.int16), 16000, subtype="PCM_16")
    r_sil = verify_wav("s", silent, expected_duration_s=1.0)
    assert not r_sil.passed
    assert any("audio_silent" in i for i in r_sil.issues)

    # Clipped + wrong sample rate + wrong channels
    bad = tmp_path / "bad.wav"
    sf.write(bad, np.full((8000, 2), 32767, dtype=np.int16), 8000, subtype="PCM_16")
    r_bad = verify_wav("b", bad, expected_duration_s=2.0)
    assert not r_bad.passed
    assert r_bad.clipping_fraction == pytest.approx(1.0)
    assert any("sample_rate" in i for i in r_bad.issues)
    assert any("channels" in i for i in r_bad.issues)
    assert any("frame_count" in i for i in r_bad.issues)

    # Tampered WAV detected via lock
    good = tmp_path / "good.wav"
    tone = (10000 * np.sin(2 * np.pi * 440 * np.arange(16000) / 16000)).astype(np.int16)
    sf.write(good, tone, 16000, subtype="PCM_16")
    ok_res = verify_wav("good", good, expected_duration_s=1.0)
    lock_path = tmp_path / "alock.json"
    import json
    lock_path.write_text(
        json.dumps(
            {
                "entries": {
                    "good": {
                        "sha256": ok_res.sha256,
                        "size_bytes": ok_res.size_bytes,
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    # Tamper one sample
    tone[0] = 1234
    sf.write(good, tone, 16000, subtype="PCM_16")
    res_list = verify_locked_audio(
        [SubsetEntry("good", "good.mkv", "development")],
        audio_dir=tmp_path,
        audio_lock_path=lock_path,
        expected_duration_s=1.0,
    )
    assert not res_list[0].passed
    assert any("sha256_mismatch" in i for i in res_list[0].issues)
