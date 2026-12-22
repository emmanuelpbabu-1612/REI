"""Structured evaluation diagnostics with stable codes and severities."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

Severity = Literal["info", "warning", "error"]

# Interval validation codes
INTERVAL_ZERO_DURATION = "INTERVAL_ZERO_DURATION"
INTERVAL_NEGATIVE_DURATION = "INTERVAL_NEGATIVE_DURATION"
INTERVAL_NON_FINITE = "INTERVAL_NON_FINITE"
INTERVAL_NEGATIVE_START = "INTERVAL_NEGATIVE_START"
INTERVAL_UNKNOWN_LABEL = "INTERVAL_UNKNOWN_LABEL"
INTERVAL_OVERLAP = "INTERVAL_OVERLAP"
INTERVAL_DUPLICATE = "INTERVAL_DUPLICATE"
INTERVAL_CONFLICTING_LABEL = "INTERVAL_CONFLICTING_LABEL"
INTERVAL_GAP = "INTERVAL_GAP"
INTERVAL_OUTSIDE_WINDOW = "INTERVAL_OUTSIDE_WINDOW"

# Alignment and evaluator codes
PREDICTION_LENGTH_TRIMMED = "PREDICTION_LENGTH_TRIMMED"
PREDICTION_LENGTH_MISMATCH = "PREDICTION_LENGTH_MISMATCH"
UNLABELLED_FRAMES_PRESENT = "UNLABELLED_FRAMES_PRESENT"
MISSING_AUDIO = "MISSING_AUDIO"
MISSING_ANNOTATION = "MISSING_ANNOTATION"
UNREADABLE_AUDIO = "UNREADABLE_AUDIO"
DURATION_MISMATCH = "DURATION_MISMATCH"
INVALID_INTERVALS = "INVALID_INTERVALS"
INFERENCE_ERROR = "INFERENCE_ERROR"
SKIPPED_NO_AUDIO = "SKIPPED_NO_AUDIO"

# AVA-Speech parser codes
ROW_COLUMN_COUNT = "ROW_COLUMN_COUNT"
ROW_EMPTY_VIDEO_ID = "ROW_EMPTY_VIDEO_ID"
ROW_BAD_TIMESTAMP = "ROW_BAD_TIMESTAMP"
ROW_NON_FINITE = "ROW_NON_FINITE"
ROW_ZERO_DURATION = "ROW_ZERO_DURATION"
ROW_NEGATIVE_DURATION = "ROW_NEGATIVE_DURATION"
ROW_UNKNOWN_LABEL = "ROW_UNKNOWN_LABEL"
VIDEO_NOT_IN_FILE_LIST = "VIDEO_NOT_IN_FILE_LIST"
DUPLICATE_RECORD = "DUPLICATE_RECORD"
CONFLICTING_LABEL = "CONFLICTING_LABEL"
OVERLAP = "OVERLAP"
GAP = "GAP"
OUTSIDE_WINDOW = "OUTSIDE_WINDOW"
BLANK_LINES_SKIPPED = "BLANK_LINES_SKIPPED"


@dataclass(frozen=True, slots=True)
class Diagnostic:
    """Immutable structured diagnostic emitted during validation or evaluation."""

    code: str
    severity: Severity
    message: str
    context: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize diagnostic to a JSON-friendly dictionary."""
        return {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
            "context": dict(self.context),
        }


class EvaluationError(RuntimeError):
    """Typed exception raised in strict mode, carrying its Diagnostic."""

    def __init__(self, diagnostic: Diagnostic) -> None:
        super().__init__(f"[{diagnostic.code}] {diagnostic.message}")
        self.diagnostic = diagnostic
