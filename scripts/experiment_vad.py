import argparse
import json
from pathlib import Path

from evaluate_vad import calculate_metrics

from rei.pipeline.runner import run_vad

CONFIGURATIONS = [
    {"engine": "energy", "threshold_db": value}
    for value in [-50, -45, -40, -35, -30]
] + [
    {"engine": "webrtc", "aggressiveness": value}
    for value in [0, 1, 2, 3]
]


def evaluate_configuration(config, label_files, audio_dir, frame_ms):
    counts = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    clip_results = {}

    for label_file in label_files:
        labels = json.loads(label_file.read_text(encoding="utf-8"))
        audio_file = audio_dir / labels["audio_file"]

        kwargs = {
            "file_path": audio_file,
            "engine": config["engine"],
            "frame_ms": frame_ms,
        }

        if config["engine"] == "energy":
            kwargs["threshold_db"] = config['threshold_db']
        else:
            kwargs["aggressiveness"] = config['aggressiveness']

        result = run_vad(**kwargs)

        truth = []
        for frame in result.frames:
            midpoint = (frame.start_time + frame.end_time) / 2
            truth.append(
                any(
                    segment["start"] <= midpoint < segment["end"]
                    for segment in labels["speech_segments"]
                )
            )

        metrics = calculate_metrics(truth, result.predictions)

        for key in counts:
            counts[key] += metrics[key]

        clip_results[audio_file.name] = {
            "frames_evaluated": len(truth),
            "metrics": metrics,
        }

    total_frames = sum(
        result["frames_evaluated"]
        for result in clip_results.values()
    )

    truth = (
        [True] * counts["tp"] + [False] * counts["fp"]
        + [True] * counts["fn"] + [False] * counts["tn"]
    )
    predictions = (
        [True] * counts["tp"] + [True] * counts["fp"]
        + [False] * counts["fn"] + [False] * counts["tn"]
    )

    combined = calculate_metrics(truth, predictions)

    return {
        "configuration": config,
        "frames_evaluated": total_frames,
        "clips": clip_results,
        "combined": combined,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Compare REI VAD parameter configurations."
    )
    parser.add_argument(
        "--audio-dir",
        type=Path,
        default=Path("data/processed/fsdd_eval"),
    )
    parser.add_argument(
        "--labels-dir",
        type=Path,
        default=Path("data/labels/fsdd_eval"),
    )
    parser.add_argument("--frame-ms", type=int, choices=[10, 20, 30], default=20)
    parser.add_argument(
        "--json-output",
        type=Path,
        default=Path("outputs/benchmarks/fsdd_experiments.json"),
    )
    args = parser.parse_args()

    label_files = sorted(args.labels_dir.glob("clip_*.json"))
    if not label_files:
        parser.error("No evaluation label files found.")

    results = []

    for index, config in enumerate(CONFIGURATIONS, start=1):
        description = (
            f"Energy threshold {config['threshold_db']} dBFS"
            if config["engine"] == "energy"
            else f"WebRTC aggressiveness {config['aggressiveness']}"
        )
        print(f"[{index}/{len(CONFIGURATIONS)}] {description}")

        results.append(
            evaluate_configuration(
                config,
                label_files,
                args.audio_dir,
                args.frame_ms,
            )
        )

    results.sort(
        key=lambda item: item["combined"]["f1"],
        reverse=True,
    )

    print()
    print("PARAMETER EXPERIMENT RESULTS")
    print("-" * 105)
    header = (
        "{:<9} {:<15} {:>11} {:>9} {:>9} {:>9} {:>9}"
    ).format(
        "Engine", "Configuration", "Precision",
        "Recall", "F1", "FPR", "Frames"
    )
    print(header)

    for item in results:
        config = item["configuration"]
        metrics = item["combined"]

        parameter = (
            f"{config['threshold_db']} dBFS"
            if config["engine"] == "energy"
            else f"Mode {config['aggressiveness']}"
        )

        print(
            "{:<9} {:<15} {:>11.3f} {:>9.3f} {:>9.3f} {:>9.3f} {:>9}".format(
                config["engine"],
                parameter,
                metrics["precision"],
                metrics["recall"],
                metrics["f1"],
                metrics["false_positive_rate"],
                item["frames_evaluated"],
            )
        )

    args.json_output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "frame_ms": args.frame_ms,
        "clips": [path.name for path in label_files],
        "ranking_metric": "micro_f1",
        "results": results,
    }

    args.json_output.write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"\nSaved experiment report to {args.json_output}")

    if results:
        best = results[0]
        print("BEST CONFIGURATION")
        print(json.dumps(best["configuration"], indent=2))
        print(f"F1: {best['combined']['f1']:.3f}")


if __name__ == "__main__":
    main()
