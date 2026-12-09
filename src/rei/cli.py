import argparse
import json
import sys
from pathlib import Path

from rei.pipeline.runner import run_vad


def build_parser():
    parser = argparse.ArgumentParser(
        prog="rei",
        description="REI - Voice Activity Detection",
    )

    parser.add_argument("audio", type=Path, help="Input WAV audio file")
    parser.add_argument(
        "--engine",
        choices=["energy", "webrtc"],
        default="energy",
        help="VAD engine to use (default: energy)",
    )
    parser.add_argument(
        "--threshold-db",
        type=float,
        default=-40.0,
        help="Energy threshold in dBFS (default: -40)",
    )
    parser.add_argument(
        "--aggressiveness",
        type=int,
        choices=[0, 1, 2, 3],
        default=2,
        help="WebRTC aggressiveness mode (default: 2)",
    )
    parser.add_argument(
        "--frame-ms",
        type=int,
        choices=[10, 20, 30],
        default=20,
        help="Frame duration in milliseconds (default: 20)",
    )
    parser.add_argument(
        "--min-segment-duration",
        type=float,
        default=0.0,
        help="Minimum speech segment duration in seconds",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print results as JSON",
    )
    parser.add_argument(
        "--json-output",
        type=Path,
        help="Save results as a JSON file",
    )

    return parser


def result_to_dict(result):
    return {
        "source_path": str(result.source_path),
        "engine": result.engine,
        "sample_rate": result.sample_rate,
        "frame_ms": result.frame_ms,
        "total_frames": result.total_frames,
        "speech_frame_count": result.speech_frame_count,
        "speech_ratio": result.speech_ratio,
        "total_speech_duration": result.total_speech_duration,
        "speech_segments": [
            {
                "start_time": segment.start_time,
                "end_time": segment.end_time,
                "duration": segment.duration,
            }
            for segment in result.speech_segments
        ],
    }


def format_result(result):
    lines = [
        "",
        "REI - Voice Activity Detection",
        "=" * 36,
        f"Audio file: {result.source_path}",
        f"Engine: {result.engine}",
        f"Sample rate: {result.sample_rate} Hz",
        f"Frame duration: {result.frame_ms} ms",
        f"Frames processed: {result.total_frames}",
        f"Speech frames: {result.speech_frame_count}",
        "",
        "Speech segments:",
    ]

    if not result.speech_segments:
        lines.append("  No speech detected.")
    else:
        for index, segment in enumerate(result.speech_segments, start=1):
            lines.append(
                f"  {index}. {segment.start_time:.2f}s - "
                f"{segment.end_time:.2f}s "
                f"({segment.duration:.2f}s)"
            )

    lines.extend([
        "",
        f"Total speech duration: {result.total_speech_duration:.2f}s",
        f"Speech ratio: {result.speech_ratio:.2%}",
        "",
    ])

    return chr(10).join(lines)


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.min_segment_duration < 0:
        parser.error("--min-segment-duration cannot be negative")

    try:
        result = run_vad(
            file_path=args.audio,
            engine=args.engine,
            threshold_db=args.threshold_db,
            aggressiveness=args.aggressiveness,
            frame_ms=args.frame_ms,
            min_segment_duration=args.min_segment_duration,
        )

        output = result_to_dict(result)
        json_text = json.dumps(output, indent=2)

        if args.json:
            print(json_text)
        else:
            print(format_result(result))

        if args.json_output:
            args.json_output.parent.mkdir(parents=True, exist_ok=True)
            args.json_output.write_text(json_text + chr(10), encoding="utf-8")
            print(f"JSON results saved to: {args.json_output}", file=sys.stderr)

        return 0

    except (OSError, ValueError) as error:
        print(f"REI error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
