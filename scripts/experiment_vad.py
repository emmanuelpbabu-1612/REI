"""Compare REI VAD parameter configurations (tuning split only)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rei.evaluation.datasets.fsdd import FSDDAdapter
from rei.evaluation.diagnostics import EvaluationError
from rei.evaluation.evaluator import EngineSpec, Evaluator
from rei.evaluation.guard import HeldOutAccessError
from rei.evaluation.reporting import (
    ReportExistsError,
    build_report,
    write_csv,
    write_report_atomic,
)

CONFIGURATIONS = [
    {"engine": "energy", "threshold_db": value}
    for value in [-50, -45, -40, -35, -30]
] + [
    {"engine": "webrtc", "aggressiveness": value}
    for value in [0, 1, 2, 3]
]

EXIT_OK = 0
EXIT_RUNTIME = 1
EXIT_HELDOUT = 4


def _legacy_metrics_dict(m: dict) -> dict:
    return {
        "tp": m["tp"],
        "fp": m["fp"],
        "fn": m["fn"],
        "tn": m["tn"],
        "precision": 0.0 if m["precision"] is None else m["precision"],
        "recall": 0.0 if m["recall"] is None else m["recall"],
        "f1": 0.0 if m["f1"] is None else m["f1"],
        "false_positive_rate": 0.0 if m["fpr"] is None else m["fpr"],
        "accuracy": 0.0 if m["accuracy"] is None else m["accuracy"],
    }


def _config_to_spec(config: dict, frame_ms: int) -> EngineSpec:
    return EngineSpec(
        engine=config["engine"],
        frame_ms=frame_ms,
        threshold_db=config.get("threshold_db"),
        aggressiveness=config.get("aggressiveness"),
    )


def evaluate_configuration(config, label_files, audio_dir, frame_ms):
    """Backward-compatible single-configuration evaluation helper."""
    adapter = FSDDAdapter(
        audio_dir=audio_dir,
        labels_dir=label_files[0].parent if label_files else Path("data/labels/fsdd_eval"),
    )
    allowed = {p.name for p in label_files}
    items = [item for item in adapter.items() if item.metadata.get("label_file") in allowed]
    spec = _config_to_spec(config, frame_ms)
    run = Evaluator().run(items, [spec], purpose="tuning")
    chash = spec.config_hash
    clips = {
        rec["file_id"]: {
            "frames_evaluated": rec["metrics"]["total_frames"],
            "metrics": _legacy_metrics_dict(rec["metrics"]),
        }
        for rec in run.per_file
    }
    pooled = run.pooled[chash]["0"]
    return {
        "configuration": config,
        "frames_evaluated": pooled["frames_evaluated"],
        "clips": clips,
        "combined": _legacy_metrics_dict(pooled["metrics"]),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare REI VAD parameter configurations (tuning split only)."
    )
    parser.add_argument("--audio-dir", type=Path, default=Path("data/processed/fsdd_eval"))
    parser.add_argument("--labels-dir", type=Path, default=Path("data/labels/fsdd_eval"))
    parser.add_argument("--frame-ms", type=int, choices=[10, 20, 30], default=20)
    parser.add_argument(
        "--json-output",
        type=Path,
        default=Path("outputs/benchmarks/fsdd_experiments.json"),
    )
    parser.add_argument("--report-json", type=Path, default=None)
    parser.add_argument("--csv", type=Path, default=None)
    parser.add_argument("--collar", type=float, nargs="+", default=[0.0])
    parser.add_argument("--segment-metrics", action="store_true")
    parser.add_argument("--error-position", action="store_true")
    parser.add_argument("--bootstrap", type=int, default=None)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    adapter = FSDDAdapter(audio_dir=args.audio_dir, labels_dir=args.labels_dir)
    label_files = adapter.label_files()
    if not label_files:
        parser.error("No evaluation label files found.")

    items = list(adapter.items())
    specs = [_config_to_spec(cfg, args.frame_ms) for cfg in CONFIGURATIONS]

    for index, config in enumerate(CONFIGURATIONS, start=1):
        description = (
            f"Energy threshold {config['threshold_db']} dBFS"
            if config["engine"] == "energy"
            else f"WebRTC aggressiveness {config['aggressiveness']}"
        )
        print(f"[{index}/{len(CONFIGURATIONS)}] {description}")

    try:
        # Parameter search is strictly restricted to purpose="tuning".
        run = Evaluator(strict=args.strict).run(
            items,
            specs,
            purpose="tuning",
            collars=args.collar,
            segment_metrics=args.segment_metrics,
            error_position=args.error_position,
            bootstrap=args.bootstrap,
            argv=sys.argv if argv is None else argv,
        )
    except HeldOutAccessError as exc:
        print(f"Held-out protection error: {exc}", file=sys.stderr)
        return EXIT_HELDOUT
    except EvaluationError as exc:
        print(f"Evaluation aborted (strict mode): {exc}", file=sys.stderr)
        return EXIT_RUNTIME

    primary_collar = f"{float(args.collar[0]):.6g}"
    results = []
    for config, spec in zip(CONFIGURATIONS, specs):
        chash = spec.config_hash
        clips = {
            rec["file_id"]: {
                "frames_evaluated": rec["metrics"]["total_frames"],
                "metrics": _legacy_metrics_dict(rec["metrics"]),
            }
            for rec in run.per_file
            if rec["config_hash"] == chash and f"{rec['collar_s']:.6g}" == primary_collar
        }
        pooled = run.pooled[chash][primary_collar]
        results.append(
            {
                "configuration": config,
                "frames_evaluated": pooled["frames_evaluated"],
                "clips": clips,
                "combined": _legacy_metrics_dict(pooled["metrics"]),
            }
        )

    results.sort(key=lambda item: item["combined"]["f1"], reverse=True)

    print()
    print("PARAMETER EXPERIMENT RESULTS")
    print("-" * 105)
    header = "{:<9} {:<15} {:>11} {:>9} {:>9} {:>9} {:>9}".format(
        "Engine", "Configuration", "Precision", "Recall", "F1", "FPR", "Frames"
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
    legacy_report = {
        "frame_ms": args.frame_ms,
        "clips": [path.name for path in label_files],
        "ranking_metric": "micro_f1",
        "results": results,
    }
    args.json_output.write_text(
        json.dumps(legacy_report, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved experiment report to {args.json_output}")

    if args.report_json or args.csv:
        canonical = build_report(run)
        try:
            if args.report_json:
                write_report_atomic(args.report_json, canonical, overwrite=args.overwrite)
                print(f"Saved canonical report to {args.report_json}")
            if args.csv:
                write_csv(args.csv, canonical, overwrite=args.overwrite)
                print(f"Saved CSV report to {args.csv}")
        except ReportExistsError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return EXIT_RUNTIME

    if results:
        best = results[0]
        print("BEST CONFIGURATION")
        print(json.dumps(best["configuration"], indent=2))
        print(f"F1: {best['combined']['f1']:.3f}")

    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
