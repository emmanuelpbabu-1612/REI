import argparse
import json
from pathlib import Path

from rei.pipeline.runner import run_vad


def calculate_metrics(truth, predictions):
    if len(truth) != len(predictions):
        raise ValueError("Ground truth and prediction lengths do not match.")

    tp = sum(t and p for t, p in zip(truth, predictions))
    fp = sum(not t and p for t, p in zip(truth, predictions))
    fn = sum(t and not p for t, p in zip(truth, predictions))
    tn = sum(not t and not p for t, p in zip(truth, predictions))

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    fpr = fp / (fp + tn) if fp + tn else 0.0
    accuracy = (tp + tn) / len(truth) if truth else 0.0

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_positive_rate": fpr,
        "accuracy": accuracy,
    }


def add_counts(total, metrics):
    for key in ("tp", "fp", "fn", "tn"):
        total[key] += metrics[key]


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate REI VAD engines against labelled audio."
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
    parser.add_argument(
        "--engines",
        nargs="+",
        choices=["energy", "webrtc"],
        default=["energy", "webrtc"],
    )
    parser.add_argument("--threshold-db", type=float, default=-40.0)
    parser.add_argument("--aggressiveness", type=int, choices=[0, 1, 2, 3], default=2)
    parser.add_argument("--frame-ms", type=int, choices=[10, 20, 30], default=20)
    parser.add_argument("--json-output", type=Path)
    args = parser.parse_args()

    label_files = sorted(args.labels_dir.glob("clip_*.json"))
    if not label_files:
        parser.error("No clip label files found.")

    results = {}
    totals = {
        engine: {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
        for engine in args.engines
    }

    for label_file in label_files:
        labels = json.loads(label_file.read_text(encoding="utf-8"))
        audio_file = args.audio_dir / labels["audio_file"]
        intervals = labels["speech_segments"]

        print(f"Evaluating {audio_file.name}")

        for engine in args.engines:
            result = run_vad(
                file_path=audio_file,
                engine=engine,
                threshold_db=args.threshold_db,
                aggressiveness=args.aggressiveness,
                frame_ms=args.frame_ms,
            )

            truth = []
            for frame in result.frames:
                midpoint = (frame.start_time + frame.end_time) / 2
                is_speech = any(
                    segment["start"] <= midpoint < segment["end"]
                    for segment in intervals
                )
                truth.append(is_speech)

            metrics = calculate_metrics(truth, result.predictions)
            add_counts(totals[engine], metrics)

            results.setdefault(engine, {})[audio_file.name] = {
                "frames_evaluated": len(truth),
                "metrics": metrics,
            }

    print()
    print("PER-CLIP RESULTS")
    print("-" * 100)
    print(
        '{:<9} {:<13} {:>6} {:>6} {:>6} {:>6} {:>11} {:>9} {:>9} {:>9}'.format('Engine', 'Clip', 'TP', 'FP', 'FN', 'TN', 'Precision', 'Recall', 'F1', 'FPR')
    )

    for engine, clips in results.items():
        for clip, data in clips.items():
            m = data["metrics"]
            print(
                f"{engine:<9} {clip:<13} "
                f"{m['tp']:>6} {m['fp']:>6} {m['fn']:>6} {m['tn']:>6} "
                f"{m['precision']:>10.3f} {m['recall']:>9.3f} "
                f"{m['f1']:>9.3f} {m['false_positive_rate']:>9.3f}"
            )

    print()
    print("COMBINED RESULTS")
    print("-" * 100)

    for engine, counts in totals.items():
        total_frames = sum(
            data["frames_evaluated"]
            for data in results[engine].values()
        )
        truth = (
            [True] * counts["tp"] + [False] * counts["fp"]
            + [True] * counts["fn"] + [False] * counts["tn"]
        )
        predictions = (
            [True] * counts["tp"] + [True] * counts["fp"]
            + [False] * counts["fn"] + [False] * counts["tn"]
        )
        metrics = calculate_metrics(truth, predictions)

        print(
            f"{engine:<9} frames={total_frames:<6} "
            f"TP={metrics['tp']:<5} FP={metrics['fp']:<5} "
            f"FN={metrics['fn']:<5} TN={metrics['tn']:<5} "
            f"Precision={metrics['precision']:.3f} "
            f"Recall={metrics['recall']:.3f} "
            f"F1={metrics['f1']:.3f} "
            f"FPR={metrics['false_positive_rate']:.3f}"
        )
        results[engine]["combined"] = {
            "frames_evaluated": total_frames,
            "metrics": metrics,
        }

    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(
            json.dumps(results, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"\nSaved detailed results to {args.json_output}")


if __name__ == "__main__":
    main()
