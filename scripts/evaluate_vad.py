"""Evaluate REI VAD engines and manage AVA-Speech validation/manifests.

Exit codes:
  0  Success
  1  Runtime failure or strict-mode abort
  2  Usage error
  3  Dataset validation or lock mismatch
  4  Held-out protection violation
  5  Manifest drift detected
  6  Alignment audit failed
  7  Budget or disk preflight refused
  8  Network policy violation
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rei.evaluation.alignment import run_lag_scan
from rei.evaluation.analysis import export_error_runs, interval_length_stratification
from rei.evaluation.baselines import compute_sanity_baselines
from rei.evaluation.cache import (
    DEFAULT_CACHE_DIR,
    clear_cache,
    make_cached_infer,
    make_parallel_precomputed_infer,
)
from rei.evaluation.datasets.ava_acquire import LockMismatchError
from rei.evaluation.datasets.ava_adapter import AVAAdapter
from rei.evaluation.datasets.ava_manifest import (
    DEFAULT_FILE_NAMES_TXT,
    DEFAULT_LABELS_CSV,
    DEFAULT_MANIFEST_PATH,
    DEFAULT_SUBSET_CONFIG_PATH,
    build_ava_manifest,
    diff_manifest,
    load_subset_config,
    render_manifest_json,
    write_manifest,
)
from rei.evaluation.datasets.ava_speech import check_known_issues, parse_ava_speech
from rei.evaluation.datasets.fsdd import FSDDAdapter
from rei.evaluation.diagnostics import EvaluationError
from rei.evaluation.evaluator import EngineSpec, Evaluator, default_infer
from rei.evaluation.guard import HeldOutAccessError
from rei.evaluation.metrics import add_counts, calculate_metrics
from rei.evaluation.reporting import (
    ReportExistsError,
    build_report,
    format_terminal_report,
    write_csv,
    write_report_atomic,
)
from rei.evaluation.tuning import load_tuning_protocol

# Re-exported for backward compatibility with existing scripts and tests.
__all__ = ["add_counts", "calculate_metrics", "main"]

EXIT_OK = 0
EXIT_RUNTIME = 1
EXIT_USAGE = 2
EXIT_VALIDATION = 3
EXIT_HELDOUT = 4
EXIT_MANIFEST_DRIFT = 5
EXIT_ALIGNMENT_FAILED = 6
EXIT_BUDGET = 7
EXIT_NETWORK_POLICY = 8


def _legacy_metrics_dict(m: dict) -> dict:
    """Map canonical ``Metrics.to_dict()`` onto the legacy script JSON shape."""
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


def _handle_validate_ava(args: argparse.Namespace) -> int:
    result = parse_ava_speech(args.ava_labels_csv, args.ava_file_names)
    tripwire = check_known_issues(result.issues)
    print(f"AVA-Speech validation: {args.ava_labels_csv}")
    print(
        f"Videos: {len(result.videos)} | File names: {len(result.file_names)} | "
        f"Rows: {result.total_rows} (valid={result.valid_rows}, "
        f"invalid={result.invalid_rows}, blank={result.blank_lines})"
    )
    print(
        f"Known issues matched: {len(tripwire.matched)} | "
        f"Unexpected: {len(tripwire.unexpected)} | "
        f"Missing known: {len(tripwire.missing)}"
    )
    for issue in tripwire.matched:
        print(f"  [KNOWN] {issue.code} line={issue.line_no} vid={issue.video_id}: {issue.message}")
    for issue in tripwire.unexpected:
        print(
            f"  [UNEXPECTED] {issue.code} line={issue.line_no} "
            f"vid={issue.video_id}: {issue.message}"
        )
    for missing in tripwire.missing:
        print(
            f"  [MISSING KNOWN] {missing.code} line={missing.line_no} vid={missing.video_id}"
        )
    if not tripwire.passed:
        print("VALIDATION FAILED", file=sys.stderr)
        return EXIT_VALIDATION
    print("VALIDATION PASSED (tripwire matched exact known issues)")
    return EXIT_OK


def _handle_generate_manifest_ava(args: argparse.Namespace) -> int:
    out_path = args.out or DEFAULT_MANIFEST_PATH
    result = parse_ava_speech(args.ava_labels_csv, args.ava_file_names)
    subset_cfg = load_subset_config(args.ava_subset_config)
    manifest = build_ava_manifest(
        result,
        subset_cfg,
        labels_csv_path=str(args.ava_labels_csv),
        file_names_txt_path=str(args.ava_file_names),
    )
    try:
        write_manifest(out_path, manifest, overwrite=args.overwrite)
    except FileExistsError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return EXIT_RUNTIME
    print(f"Wrote AVA manifest to {out_path}")
    return EXIT_OK


def _handle_check_manifest_ava(args: argparse.Namespace) -> int:
    target = args.out or DEFAULT_MANIFEST_PATH
    if not target.exists():
        print(f"Manifest not found at {target}", file=sys.stderr)
        return EXIT_MANIFEST_DRIFT
    result = parse_ava_speech(args.ava_labels_csv, args.ava_file_names)
    subset_cfg = load_subset_config(args.ava_subset_config)
    manifest = build_ava_manifest(
        result,
        subset_cfg,
        labels_csv_path=str(args.ava_labels_csv),
        file_names_txt_path=str(args.ava_file_names),
    )
    expected_text = render_manifest_json(manifest)
    actual_text = target.read_text(encoding="utf-8")
    diffs = diff_manifest(expected_text, actual_text)
    if diffs:
        print(f"MANIFEST DRIFT detected in {target}:", file=sys.stderr)
        for line in diffs[:20]:
            print(f"  - {line}", file=sys.stderr)
        if len(diffs) > 20:
            print(f"  ... ({len(diffs) - 20} more difference(s))", file=sys.stderr)
        return EXIT_MANIFEST_DRIFT
    print(f"Manifest OK: {target} matches regenerated output byte-for-byte.")
    return EXIT_OK


def _handle_list_splits_ava(args: argparse.Namespace) -> int:
    subset_cfg = load_subset_config(args.ava_subset_config)
    print(f"Subset config: {subset_cfg.path}")
    print(f"source_base_url: {subset_cfg.source_base_url}")
    print("development:")
    for e in subset_cfg.development:
        print(f"  - {e.video_id} ({e.filename})")
    print("held_out:")
    for e in subset_cfg.held_out:
        print(f"  - {e.video_id} ({e.filename})")
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate REI VAD engines against labelled audio. "
            "Exit codes: 0=ok, 1=runtime/strict error, 2=usage, "
            "3=validation/lock failure, 4=held-out guard, 5=manifest drift, "
            "6=alignment failed, 7=budget/disk refused, 8=network policy."
        )
    )
    parser.add_argument("--dataset", choices=["fsdd", "ava"], default="fsdd")
    parser.add_argument("--split", choices=["development", "held_out"], default="development")
    parser.add_argument("--audio-dir", type=Path, default=Path("data/processed/fsdd_eval"))
    parser.add_argument("--labels-dir", type=Path, default=Path("data/labels/fsdd_eval"))
    parser.add_argument(
        "--engines",
        nargs="+",
        choices=["energy", "webrtc"],
        default=["energy", "webrtc"],
    )
    parser.add_argument("--threshold-db", type=float, default=-40.0)
    parser.add_argument("--aggressiveness", type=int, choices=[0, 1, 2, 3], default=2)
    parser.add_argument("--frame-ms", type=int, choices=[10, 20, 30], default=20)
    parser.add_argument("--smoothing-window", type=int, default=1)
    parser.add_argument("--hangover-frames", type=int, default=0)
    parser.add_argument("--json-output", type=Path)
    parser.add_argument("--report-json", type=Path)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--purpose", choices=["tuning", "final"], default="tuning")
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--config-id", type=str, default=None)
    parser.add_argument("--protocol", type=Path, default=None)
    parser.add_argument("--collar", type=float, nargs="+", default=[0.0])
    parser.add_argument("--segment-metrics", action="store_true")
    parser.add_argument("--error-position", action="store_true")
    parser.add_argument("--bootstrap", type=int, default=None)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--clear-cache", action="store_true")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--error-analysis", action="store_true")
    parser.add_argument("--no-verify", action="store_true")
    parser.add_argument("--baselines", action="store_true")
    parser.add_argument("--lag-scan", action="store_true")
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--overwrite", action="store_true")

    # AVA-Speech metadata & manifest commands
    parser.add_argument("--validate-dataset", choices=["ava"], default=None)
    parser.add_argument("--generate-manifest", choices=["ava"], default=None)
    parser.add_argument("--check-manifest", choices=["ava"], default=None)
    parser.add_argument("--list-splits", choices=["ava"], default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--ava-labels-csv", type=Path, default=DEFAULT_LABELS_CSV)
    parser.add_argument("--ava-file-names", type=Path, default=DEFAULT_FILE_NAMES_TXT)
    parser.add_argument("--ava-subset-config", type=Path, default=DEFAULT_SUBSET_CONFIG_PATH)
    parser.add_argument("--ava-audio-dir", type=Path, default=Path("data/processed/ava_speech"))
    return parser


def _run_ava(args: argparse.Namespace) -> int:
    purpose = "final" if args.final else args.purpose
    if args.split == "held_out" and (purpose != "final" or not args.config_id or len(args.engines) != 1):
        print(
            "Held-out protection error: --split held_out requires --final, "
            "--config-id <hash>, and exactly one engine.",
            file=sys.stderr,
        )
        return EXIT_HELDOUT

    if args.clear_cache:
        clear_cache(args.cache_dir)

    adapter = AVAAdapter(
        audio_dir=args.ava_audio_dir,
        labels_csv=args.ava_labels_csv,
        file_names_txt=args.ava_file_names,
        subset_config_path=args.ava_subset_config,
        verify=not args.no_verify,
    )
    try:
        items = list(adapter.items(split=args.split))
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_RUNTIME
    except LockMismatchError as exc:
        print(f"Lock verification error: {exc}", file=sys.stderr)
        return EXIT_VALIDATION

    specs = [
        EngineSpec(
            engine=engine,
            frame_ms=args.frame_ms,
            threshold_db=args.threshold_db if engine == "energy" else None,
            aggressiveness=args.aggressiveness if engine == "webrtc" else None,
            smoothing_window=args.smoothing_window,
            hangover_frames=args.hangover_frames,
        )
        for engine in args.engines
    ]

    protocol_sha = None
    if args.protocol is not None:
        _, protocol_sha = load_tuning_protocol(args.protocol)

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

    evaluator = Evaluator(strict=args.strict, infer=infer_fn, keep_masks=args.error_analysis)
    try:
        run = evaluator.run(
            items,
            specs,
            purpose=purpose,
            collars=args.collar,
            segment_metrics=args.segment_metrics,
            error_position=args.error_position,
            bootstrap=args.bootstrap,
            config_id=args.config_id,
            argv=sys.argv,
        )
    except HeldOutAccessError as exc:
        print(f"Held-out protection error: {exc}", file=sys.stderr)
        return EXIT_HELDOUT
    except EvaluationError as exc:
        print(f"Evaluation aborted (strict mode): {exc}", file=sys.stderr)
        return EXIT_RUNTIME

    report = build_report(run)
    report["provenance"]["audio_verified"] = not args.no_verify
    if protocol_sha is not None:
        report["provenance"]["protocol_sha256"] = protocol_sha

    if args.baselines:
        report["sanity_baselines"] = compute_sanity_baselines(items, frame_ms=args.frame_ms)

    if args.lag_scan:
        if args.split == "held_out":
            print("Held-out protection error: lag scan is forbidden on held-out split.", file=sys.stderr)
            return EXIT_HELDOUT
        ref_spec = specs[0]
        preds_by_file = {
            item.file_id: infer_fn(item.audio_path, ref_spec).predictions
            for item in items
            if item.audio_path is not None
        }
        lag_res = run_lag_scan(items, preds_by_file, frame_ms=args.frame_ms)
        report["alignment_audit"] = lag_res
        print(
            f"Alignment lag scan ({ref_spec.engine} {ref_spec.label}): "
            f"verdict={lag_res['verdict']} best_lag={lag_res['pooled_best_lag_s']:+.3f}s "
            f"zero_f1={lag_res['pooled_zero_lag_f1']:.4f} "
            f"best_f1={lag_res['pooled_best_f1']:.4f} "
            f"gain={lag_res['pooled_f1_gain']:+.4f}"
        )
        if lag_res["verdict"] != "confirmed":
            if args.report_json:
                write_report_atomic(args.report_json, report, overwrite=args.overwrite)
            return EXIT_ALIGNMENT_FAILED

    if args.error_analysis:
        out_dir = Path("data/local/error_analysis")
        out_dir.mkdir(parents=True, exist_ok=True)
        for spec in specs:
            preds_by_file = {
                item.file_id: infer_fn(item.audio_path, spec).predictions
                for item in items
                if item.audio_path is not None
            }
            strat = interval_length_stratification(items, preds_by_file, frame_ms=args.frame_ms)
            report.setdefault("interval_length_stratification", {})[spec.config_hash] = strat
            export_error_runs(
                items,
                preds_by_file,
                config_hash=spec.config_hash,
                out_csv=out_dir / f"errors_{args.split}_{spec.engine}_{spec.short_hash}.csv",
                frame_ms=args.frame_ms,
                clips_dir=out_dir / "clips",
            )

    print(format_terminal_report(report))
    try:
        if args.report_json:
            write_report_atomic(args.report_json, report, overwrite=args.overwrite)
            print(f"\nSaved canonical report to {args.report_json}")
        if args.csv:
            write_csv(args.csv, report, overwrite=args.overwrite)
            print(f"Saved CSV report to {args.csv}")
    except ReportExistsError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return EXIT_RUNTIME

    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.validate_dataset == "ava":
        return _handle_validate_ava(args)
    if args.generate_manifest == "ava":
        return _handle_generate_manifest_ava(args)
    if args.check_manifest == "ava":
        return _handle_check_manifest_ava(args)
    if args.list_splits == "ava":
        return _handle_list_splits_ava(args)

    if args.dataset == "ava":
        return _run_ava(args)

    adapter = FSDDAdapter(audio_dir=args.audio_dir, labels_dir=args.labels_dir)
    if not adapter.label_files():
        parser.error("No clip label files found.")

    items = list(adapter.items())
    for item in items:
        print(f"Evaluating {item.file_id}")

    specs = [
        EngineSpec(
            engine=engine,
            frame_ms=args.frame_ms,
            threshold_db=args.threshold_db if engine == "energy" else None,
            aggressiveness=args.aggressiveness if engine == "webrtc" else None,
            smoothing_window=args.smoothing_window,
            hangover_frames=args.hangover_frames,
        )
        for engine in args.engines
    ]
    purpose = "final" if args.final else args.purpose
    evaluator = Evaluator(strict=args.strict)

    try:
        run = evaluator.run(
            items,
            specs,
            purpose=purpose,
            collars=args.collar,
            segment_metrics=args.segment_metrics,
            error_position=args.error_position,
            bootstrap=args.bootstrap,
            config_id=args.config_id,
            argv=sys.argv if argv is None else argv,
        )
    except HeldOutAccessError as exc:
        print(f"Held-out protection error: {exc}", file=sys.stderr)
        return EXIT_HELDOUT
    except EvaluationError as exc:
        print(f"Evaluation aborted (strict mode): {exc}", file=sys.stderr)
        return EXIT_RUNTIME

    # Format legacy stdout & JSON output identically to Milestone 1/2 baseline.
    primary_collar = f"{float(args.collar[0]):.6g}"
    results: dict[str, dict] = {}
    spec_by_engine = {spec.engine: spec for spec in specs}

    for rec in run.per_file:
        if f"{rec['collar_s']:.6g}" != primary_collar:
            continue
        results.setdefault(rec["engine"], {})[rec["file_id"]] = {
            "frames_evaluated": rec["metrics"]["total_frames"],
            "metrics": _legacy_metrics_dict(rec["metrics"]),
        }

    print()
    print("PER-CLIP RESULTS")
    print("-" * 100)
    print(
        "{:<9} {:<13} {:>6} {:>6} {:>6} {:>6} {:>11} {:>9} {:>9} {:>9}".format(
            "Engine", "Clip", "TP", "FP", "FN", "TN", "Precision", "Recall", "F1", "FPR"
        )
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
    for engine in args.engines:
        spec = spec_by_engine[engine]
        pooled_entry = run.pooled[spec.config_hash][primary_collar]
        metrics = _legacy_metrics_dict(pooled_entry["metrics"])
        total_frames = pooled_entry["frames_evaluated"]
        print(
            f"{engine:<9} frames={total_frames:<6} "
            f"TP={metrics['tp']:<5} FP={metrics['fp']:<5} "
            f"FN={metrics['fn']:<5} TN={metrics['tn']:<5} "
            f"Precision={metrics['precision']:.3f} "
            f"Recall={metrics['recall']:.3f} "
            f"F1={metrics['f1']:.3f} "
            f"FPR={metrics['false_positive_rate']:.3f}"
        )
        results.setdefault(engine, {})["combined"] = {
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

    report = build_report(run)
    try:
        if args.report_json:
            write_report_atomic(args.report_json, report, overwrite=args.overwrite)
            print(f"Saved canonical report to {args.report_json}")
        if args.csv:
            write_csv(args.csv, report, overwrite=args.overwrite)
            print(f"Saved CSV report to {args.csv}")
    except ReportExistsError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return EXIT_RUNTIME

    if args.report_json:
        print()
        print(format_terminal_report(report))

    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
