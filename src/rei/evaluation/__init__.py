"""Curated public API for REI's reproducible VAD evaluation framework."""

from rei.evaluation.diagnostics import Diagnostic, EvaluationError
from rei.evaluation.evaluator import EngineSpec, EvaluationRun, Evaluator, VadOutput
from rei.evaluation.guard import HeldOutAccessError, check_split_access
from rei.evaluation.intervals import (
    EPS,
    LabeledInterval,
    ValidationResult,
    align_frames,
    align_labeled_intervals,
    binary_transitions,
    collar_mask,
    frame_midpoints,
    interval_stats,
    validate_intervals,
)
from rei.evaluation.metrics import (
    ConfusionCounts,
    Metrics,
    add_counts,
    calculate_metrics,
    confusion_counts,
    macro_average,
    metrics_from_counts,
)
from rei.evaluation.reporting import (
    REPORT_SCHEMA_VERSION,
    ReportExistsError,
    build_report,
    dumps_strict_json,
    format_terminal_report,
    report_fingerprint,
    write_csv,
    write_report_atomic,
)

__all__ = [
    "EPS",
    "REPORT_SCHEMA_VERSION",
    "ConfusionCounts",
    "Diagnostic",
    "EngineSpec",
    "EvaluationError",
    "EvaluationRun",
    "Evaluator",
    "HeldOutAccessError",
    "LabeledInterval",
    "Metrics",
    "ReportExistsError",
    "VadOutput",
    "ValidationResult",
    "add_counts",
    "align_frames",
    "align_labeled_intervals",
    "binary_transitions",
    "build_report",
    "calculate_metrics",
    "check_split_access",
    "collar_mask",
    "confusion_counts",
    "dumps_strict_json",
    "format_terminal_report",
    "frame_midpoints",
    "interval_stats",
    "macro_average",
    "metrics_from_counts",
    "report_fingerprint",
    "validate_intervals",
    "write_csv",
    "write_report_atomic",
]
