"""Compare REI VAD parameter configurations (tuning split only)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rei.evaluation.cache import (
    DEFAULT_CACHE_DIR,
    append_run_index,
    clear_cache,
    make_cached_infer,
    make_parallel_precomputed_infer,
)
from rei.evaluation.datasets.ava_acquire import LockMismatchError
from rei.evaluation.datasets.ava_adapter import AVAAdapter
from rei.evaluation.datasets.fsdd import FSDDAdapter
from rei.evaluation.diagnostics import EvaluationError
from rei.evaluation.evaluator import EngineSpec, Evaluator, default_infer
from rei.evaluation.guard import HeldOutAccessError
from rei.evaluation.reporting import (
    ReportExistsError,
    build_report,
    report_fingerprint,
    write_csv,
    write_report_atomic,
)
from rei.evaluation.tuning import (
    expand_protocol_grid,
    load_tuning_protocol,
    save_frozen_configs,
    select_and_lovo,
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
EXIT_VALIDATION = 3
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


def _run_ava_tuning(args: argparse.Namespace) -> int:
    if args.protocol is None:
        print("Error: --dataset ava requires --protocol <path>", file=sys.stderr)
        return 2
    protocol, protocol_sha = load_tuning_protocol(args.protocol)
    specs = expand_protocol_grid(protocol)
    collars = tuple(float(c) for c in protocol.get("secondary_collars", [0.0]))
    primary_collar = float(protocol.get("selection_collar_s", 0.0))
    if primary_collar not in collars:
        collars = (primary_collar, *collars)
    robustness_delta = float(protocol.get("robustness_delta_mcc", 0.03))
    bootstrap_n = protocol.get("bootstrap_resamples", 1000)

    if args.clear_cache:
        clear_cache(args.cache_dir)

    adapter = AVAAdapter(
        audio_dir=args.ava_audio_dir,
        verify=not args.no_verify,
    )
    try:
        items = list(adapter.items(split="development"))
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_RUNTIME
    except LockMismatchError as exc:
        print(f"Lock verification error: {exc}", file=sys.stderr)
        return EXIT_VALIDATION

    cache_dir = None if args.no_cache else args.cache_dir
    if args.jobs > 1:
        infer_fn = make_parallel_precomputed_infer(
            [item.audio_path for item in items if item.audio_path is not None],
            specs,
            jobs=args.jobs,
            cache_dir=cache_dir,
        )
    elif cache_dir is not None:
        infer_fn = make_cached_infer(cache_dir=cache_dir)
    else:
        infer_fn = default_infer

    print(
        f"Running pre-registered AVA dev sweep: protocol={protocol['protocol_id']} "
        f"sha256={protocol_sha[:12]} configs={len(specs)} videos={len(items)}"
    )
    try:
        run = Evaluator(strict=args.strict, infer=infer_fn).run(
            items,
            specs,
            purpose="tuning",
            collars=collars,
            segment_metrics=args.segment_metrics,
            error_position=args.error_position,
            bootstrap=bootstrap_n,
            bootstrap_seed=int(protocol.get("bootstrap_seed", 12345)),
            argv=sys.argv,
        )
    except HeldOutAccessError as exc:
        print(f"Held-out protection error: {exc}", file=sys.stderr)
        return EXIT_HELDOUT
    except EvaluationError as exc:
        print(f"Evaluation aborted (strict mode): {exc}", file=sys.stderr)
        return EXIT_RUNTIME

    selection = select_and_lovo(
        run.per_file,
        specs,
        collar_s=primary_collar,
        robustness_delta_mcc=robustness_delta,
    )

    report = build_report(run)
    report["provenance"]["protocol_id"] = protocol["protocol_id"]
    report["provenance"]["protocol_sha256"] = protocol_sha
    report["provenance"]["audio_verified"] = not args.no_verify
    report["tuning_selection"] = selection

    fp = report_fingerprint(report)
    try:
        if args.report_json:
            write_report_atomic(args.report_json, report, overwrite=args.overwrite)
            print(f"Saved tuning report to {args.report_json}")
        if args.csv:
            write_csv(args.csv, report, overwrite=args.overwrite)
    except ReportExistsError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return EXIT_RUNTIME

    if args.freeze_out:
        save_frozen_configs(
            args.freeze_out,
            protocol_id=protocol["protocol_id"],
            protocol_sha256=protocol_sha,
            selection=selection,
            confidence_intervals=run.confidence_intervals,
        )
        print(f"Wrote frozen configs to {args.freeze_out}")

    append_run_index(
        run_id=f"{protocol['protocol_id']}_{fp[:8]}",
        purpose="tuning",
        dataset="ava_speech",
        protocol_sha256=protocol_sha,
        config_hashes=[s.config_hash for s in specs],
        report_path=str(args.report_json) if args.report_json else None,
        fingerprint=fp,
        git_commit=report["provenance"].get("git_commit"),
        git_dirty=report["provenance"].get("git_dirty"),
    )

    for eng, info in selection.items():
        ch = info["chosen"]
        pm = ch["pooled_metrics"]
        print(
            f"\n[{eng.upper()}] chosen={ch['config_hash'][:12]} cfg={ch['config']} "
            f"MCC={pm['mcc']:.4f} F1={pm['f1']:.4f} Rec={pm['recall']:.4f} FPR={pm['fpr']:.4f} "
            f"worst_MCC={ch['worst_video_mcc']:.4f} LOVO_oof_MCC={info['oof_mean_mcc']:.4f} "
            f"gap_MCC={info['generalization_gap_mcc']:+.4f}"
        )
    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    parser = build_parser = argparse.ArgumentParser(
        description="Compare REI VAD parameter configurations (tuning split only)."
    )
    parser.add_argument("--dataset", choices=["fsdd", "ava"], default="fsdd")
    parser.add_argument("--protocol", type=Path, default=None)
    parser.add_argument("--ava-audio-dir", type=Path, default=Path("data/processed/ava_speech"))
    parser.add_argument("--audio-dir", type=Path, default=Path("data/processed/fsdd_eval"))
    parser.add_argument("--labels-dir", type=Path, default=Path("data/labels/fsdd_eval"))
    parser.add_argument("--frame-ms", type=int, choices=[10, 20, 30], default=20)
    parser.add_argument(
        "--json-output",
        type=Path,
        default=Path("outputs/benchmarks/fsdd_experiments.json"),
    )
    parser.add_argument("--report-json", type=Path, default=None)
    parser.add_argument("--freeze-out", type=Path, default=None)
    parser.add_argument("--csv", type=Path, default=None)
    parser.add_argument("--collar", type=float, nargs="+", default=[0.0])
    parser.add_argument("--segment-metrics", action="store_true")
    parser.add_argument("--error-position", action="store_true")
    parser.add_argument("--bootstrap", type=int, default=None)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--clear-cache", action="store_true")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--no-verify", action="store_true")
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    del build_parser
    args = parser.parse_args(argv)

    if args.dataset == "ava":
        return _run_ava_tuning(args)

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
