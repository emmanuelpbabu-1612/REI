"""CLI for AVA-Speech video acquisition, probing, audio extraction, and verification.

Exit codes:
  0  Success
  1  Runtime failure
  2  Usage error
  3  Lock or verification mismatch
  7  Disk or budget preflight refused
  8  Network policy violation
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rei.evaluation.datasets.ava_acquire import (
    DEFAULT_ALLOWED_HOSTS,
    DEFAULT_AUDIO_DIR,
    DEFAULT_AUDIO_LOCK_PATH,
    DEFAULT_DURATION_SECONDS,
    DEFAULT_FRAME_TOLERANCE,
    DEFAULT_MIN_RMS_DBFS,
    DEFAULT_PROBE_PATH,
    DEFAULT_RAW_VIDEO_DIR,
    DEFAULT_SEEK_SECONDS,
    DEFAULT_VIDEO_LOCK_PATH,
    EXIT_DISK_OR_BUDGET,
    EXIT_LOCK_MISMATCH,
    EXIT_NETWORK_POLICY,
    EXIT_OK,
    EXIT_RUNTIME,
    AcquisitionError,
    DiskPreflightError,
    LockMismatchError,
    NetworkPolicyError,
    check_extraction_reproducibility,
    extract_and_lock,
    fetch_videos,
    load_json_lock,
    load_subset_and_entries,
    probe_videos,
    verify_locked_audio,
)
from rei.evaluation.datasets.ava_manifest import DEFAULT_SUBSET_CONFIG_PATH


def _print_probe_table(probe_payload: dict) -> bool:
    videos = probe_payload.get("videos", {})
    print()
    print("FFPROBE SUMMARY TABLE")
    print("-" * 120)
    print(
        f"{'Video ID':<12} {'Split':<11} {'Container':<18} {'Start(s)':>9} "
        f"{'Dur(s)':>9} {'Audio Streams (idx:codec:ch:layout:sr:lang:start:dur)'}"
    )
    any_stop = False
    for vid, info in videos.items():
        if info.get("stop_required"):
            any_stop = True
        st_strs = []
        for s in info.get("audio_streams", []):
            st_strs.append(
                f"{s['index']}:{s['codec_name']}:{s['channels']}ch:"
                f"{s['channel_layout'] or '?'}:{s['sample_rate']}Hz:"
                f"{s['language'] or 'und'}:{s['start_time']}:{s['duration']:.1f}s"
                if s.get("duration") is not None
                else f"{s['index']}:{s['codec_name']}:{s['channels']}ch:{s['language'] or 'und'}"
            )
        fstart = info.get("format_start_time")
        fdur = info.get("format_duration")
        print(
            f"{vid:<12} {info.get('split') or '':<11} {str(info.get('container') or '')[:18]:<18} "
            f"{'?' if fstart is None else f'{fstart:.3f}':>9} "
            f"{'?' if fdur is None else f'{fdur:.1f}':>9} "
            f"{'; '.join(st_strs) if st_strs else 'NONE'}"
        )
        for d in info.get("diagnostics", []):
            print(f"   [{d['severity'].upper()}] {d['code']}: {d['message']}")
    return any_stop


def _print_status(entries, video_dir: Path, audio_dir: Path, vlock_path: Path, alock_path: Path) -> None:
    vlock = load_json_lock(vlock_path).get("entries", {})
    alock = load_json_lock(alock_path).get("entries", {})
    print(f"{'Video ID':<12} {'Split':<11} {'File':<18} {'Video':<10} {'VLock':<7} {'Audio':<10} {'ALock':<7}")
    for e in entries:
        vp = video_dir / e.filename
        ap = audio_dir / f"{e.video_id}.wav"
        print(
            f"{e.video_id:<12} {e.split:<11} {e.filename:<18} "
            f"{'present' if vp.exists() else 'missing':<10} "
            f"{'yes' if e.video_id in vlock else 'no':<7} "
            f"{'present' if ap.exists() else 'missing':<10} "
            f"{'yes' if e.video_id in alock else 'no':<7}"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "AVA-Speech acquisition, probing, extraction, and verification. "
            "Exit codes: 0=ok, 1=runtime, 2=usage, 3=lock/verify mismatch, "
            "7=disk/budget refused, 8=network policy violation."
        )
    )
    parser.add_argument(
        "command",
        choices=["status", "fetch", "probe", "extract", "verify", "repro", "all"],
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_SUBSET_CONFIG_PATH)
    parser.add_argument("--split", choices=["development", "held_out", "all"], default="all")
    parser.add_argument("--video", type=str, default=None, help="Restrict to a single video ID")
    parser.add_argument("--video-dir", type=Path, default=DEFAULT_RAW_VIDEO_DIR)
    parser.add_argument("--audio-dir", type=Path, default=DEFAULT_AUDIO_DIR)
    parser.add_argument("--video-lock", type=Path, default=DEFAULT_VIDEO_LOCK_PATH)
    parser.add_argument("--audio-lock", type=Path, default=DEFAULT_AUDIO_LOCK_PATH)
    parser.add_argument("--probe-out", type=Path, default=DEFAULT_PROBE_PATH)
    parser.add_argument("--allowed-host", action="append", dest="allowed_hosts", default=None)
    parser.add_argument("--min-free-disk-gb", type=float, default=30.0)
    parser.add_argument("--seek-seconds", type=float, default=DEFAULT_SEEK_SECONDS)
    parser.add_argument("--duration-seconds", type=float, default=DEFAULT_DURATION_SECONDS)
    parser.add_argument("--frame-tolerance", type=int, default=DEFAULT_FRAME_TOLERANCE)
    parser.add_argument("--min-rms-dbfs", type=float, default=DEFAULT_MIN_RMS_DBFS)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--jobs", type=int, default=1)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.jobs != 1:
        print("Note: --jobs > 1 is intentionally serialized for polite single-stream access.", file=sys.stderr)

    allowed_hosts = (
        frozenset(args.allowed_hosts) if args.allowed_hosts else DEFAULT_ALLOWED_HOSTS
    )
    try:
        cfg, entries = load_subset_and_entries(
            args.config, split=args.split, video_id=args.video
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    try:
        if args.command == "status":
            _print_status(entries, args.video_dir, args.audio_dir, args.video_lock, args.audio_lock)
            return EXIT_OK

        if args.command in ("fetch", "all"):
            fetch_videos(
                entries,
                base_url=cfg.source_base_url,
                video_dir=args.video_dir,
                lock_path=args.video_lock,
                allowed_hosts=allowed_hosts,
                min_free_disk_gb=args.min_free_disk_gb,
                dry_run=args.dry_run,
                force=args.force,
            )
            if args.command == "fetch":
                return EXIT_OK

        if args.command in ("probe", "all"):
            if args.dry_run:
                print("[DRY-RUN] Skipping ffprobe.")
            else:
                payload = probe_videos(
                    entries,
                    video_dir=args.video_dir,
                    probe_path=args.probe_out,
                )
                stop_needed = _print_probe_table(payload)
                if stop_needed:
                    print(
                        "PROBE STOP CONDITION: review flagged stream/duration diagnostics before extracting.",
                        file=sys.stderr,
                    )
                    return EXIT_LOCK_MISMATCH
            if args.command == "probe":
                return EXIT_OK

        if args.command in ("extract", "all"):
            if args.dry_run:
                print("[DRY-RUN] Skipping ffmpeg extraction.")
            else:
                extract_and_lock(
                    entries,
                    video_dir=args.video_dir,
                    audio_dir=args.audio_dir,
                    video_lock_path=args.video_lock,
                    audio_lock_path=args.audio_lock,
                    seek_s=args.seek_seconds,
                    duration_s=args.duration_seconds,
                    force=args.force,
                    frame_tolerance=args.frame_tolerance,
                    min_rms_dbfs=args.min_rms_dbfs,
                )
            if args.command == "extract":
                return EXIT_OK

        if args.command in ("verify", "all"):
            if args.dry_run:
                print("[DRY-RUN] Skipping WAV verification.")
                return EXIT_OK
            results = verify_locked_audio(
                entries,
                audio_dir=args.audio_dir,
                audio_lock_path=args.audio_lock,
                expected_duration_s=args.duration_seconds,
                frame_tolerance=args.frame_tolerance,
                min_rms_dbfs=args.min_rms_dbfs,
            )
            print(
                f"{'Video ID':<12} {'Pass':<5} {'Frames':>10} {'Diff':>6} "
                f"{'RMS dBFS':>9} {'Peak':>6} {'Clip%':>7} {'Zero(s)':>8} {'SHA256':<12}"
            )
            all_ok = True
            for r in results:
                all_ok = all_ok and r.passed
                print(
                    f"{r.video_id:<12} {'YES' if r.passed else 'NO':<5} {r.frames:>10} "
                    f"{r.frame_diff:>+6} "
                    f"{'—' if r.rms_dbfs is None else f'{r.rms_dbfs:.2f}':>9} "
                    f"{r.peak_abs:>6.3f} {r.clipping_fraction * 100:>6.3f}% "
                    f"{r.zero_run_total_s:>8.2f} {r.sha256[:12]}"
                )
                for issue in r.issues:
                    print(f"   [ISSUE] {issue}")
            if not all_ok:
                return EXIT_LOCK_MISMATCH
            return EXIT_OK

        if args.command == "repro":
            if not entries:
                return EXIT_OK
            report = check_extraction_reproducibility(
                entries[0],
                video_dir=args.video_dir,
                audio_dir=args.audio_dir,
                audio_lock_path=args.audio_lock,
                seek_s=args.seek_seconds,
                duration_s=args.duration_seconds,
            )
            print(
                f"Repro {report['video_id']}: byte_identical={report['byte_identical']} "
                f"max_abs_sample_diff={report['max_abs_sample_diff']} "
                f"ffmpeg={report['ffmpeg_version']}"
            )
            print(f"  locked={report['locked_sha256']}")
            print(f"  repro ={report['repro_sha256']}")
            return EXIT_OK

    except NetworkPolicyError as exc:
        print(f"Network policy error: {exc}", file=sys.stderr)
        return EXIT_NETWORK_POLICY
    except DiskPreflightError as exc:
        print(f"Disk preflight refused: {exc}", file=sys.stderr)
        return EXIT_DISK_OR_BUDGET
    except LockMismatchError as exc:
        print(f"Lock/verification mismatch: {exc}", file=sys.stderr)
        return EXIT_LOCK_MISMATCH
    except AcquisitionError as exc:
        print(f"Acquisition error: {exc}", file=sys.stderr)
        return EXIT_RUNTIME

    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
