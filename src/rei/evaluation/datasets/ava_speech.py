"""AVA-Speech v1.0 parser, validator, known-issue tripwire, and timestamp conversion."""

from __future__ import annotations

import csv
import hashlib
import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rei.evaluation.datasets.base import EvalItem, IntervalTruth
from rei.evaluation.diagnostics import (
    BLANK_LINES_SKIPPED,
    CONFLICTING_LABEL,
    DUPLICATE_RECORD,
    GAP,
    OUTSIDE_WINDOW,
    OVERLAP,
    ROW_BAD_TIMESTAMP,
    ROW_COLUMN_COUNT,
    ROW_EMPTY_VIDEO_ID,
    ROW_NEGATIVE_DURATION,
    ROW_NON_FINITE,
    ROW_UNKNOWN_LABEL,
    ROW_ZERO_DURATION,
    VIDEO_NOT_IN_FILE_LIST,
)
from rei.evaluation.intervals import EPS, LabeledInterval

AVA_WINDOW_START = 900.0
AVA_WINDOW_END = 1800.0

SPEECH_LABEL_MAP: dict[str, bool] = {
    "CLEAN_SPEECH": True,
    "SPEECH_WITH_NOISE": True,
    "SPEECH_WITH_MUSIC": True,
    "NO_SPEECH": False,
}
AVA_LABELS: frozenset[str] = frozenset(SPEECH_LABEL_MAP.keys())
POSITIVE_LABELS: tuple[str, ...] = (
    "CLEAN_SPEECH",
    "SPEECH_WITH_NOISE",
    "SPEECH_WITH_MUSIC",
)
ALL_LABELS_ORDERED: tuple[str, ...] = (
    "CLEAN_SPEECH",
    "SPEECH_WITH_NOISE",
    "SPEECH_WITH_MUSIC",
    "NO_SPEECH",
)


@dataclass(frozen=True, slots=True)
class KnownIssueKey:
    """Stable identifier for an explicitly registered dataset anomaly."""

    code: str
    video_id: str
    line_no: int
    raw_fields: tuple[str, ...]


KNOWN_ISSUES: frozenset[KnownIssueKey] = frozenset(
    {
        KnownIssueKey(
            code=ROW_ZERO_DURATION,
            video_id="uPJPNPbWMFk",
            line_no=17263,
            raw_fields=("uPJPNPbWMFk", "1140", "1140", "NO_SPEECH"),
        )
    }
)


@dataclass(frozen=True, slots=True)
class AVAAnnotation:
    """Single valid AVA-Speech annotation preserving original label and line number."""

    video_id: str
    start: float
    end: float
    label: str
    is_speech: bool
    line_no: int

    def to_labeled_interval(self) -> LabeledInterval:
        return LabeledInterval(
            start=self.start,
            end=self.end,
            label=self.label,
            is_speech=self.is_speech,
        )


@dataclass(frozen=True)
class AVAVideo:
    """Aggregated annotations and metadata for one AVA-Speech video."""

    video_id: str
    filename: str | None
    annotations: tuple[AVAAnnotation, ...]
    invalid_count: int = 0


@dataclass(frozen=True, slots=True)
class AVAValidationIssue:
    """Structured issue emitted while parsing or validating AVA-Speech metadata."""

    path: str
    line_no: int
    video_id: str
    raw_fields: tuple[str, ...]
    code: str
    message: str
    severity: str = "error"

    def to_key(self) -> KnownIssueKey:
        return KnownIssueKey(
            code=self.code,
            video_id=self.video_id,
            line_no=self.line_no,
            raw_fields=self.raw_fields,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "line_no": self.line_no,
            "video_id": self.video_id,
            "raw_fields": list(self.raw_fields),
            "code": self.code,
            "message": self.message,
            "severity": self.severity,
        }


@dataclass(frozen=True)
class AVAParseResult:
    """Complete result of parsing AVA-Speech labels and filename list."""

    videos: dict[str, AVAVideo]
    issues: tuple[AVAValidationIssue, ...]
    total_rows: int
    valid_rows: int
    invalid_rows: int
    blank_lines: int
    file_names: dict[str, str]
    source_hashes: dict[str, dict[str, str]]
    file_names_blank_lines: int = 0


@dataclass(frozen=True)
class TripwireResult:
    """Comparison of observed AVA validation issues against ``KNOWN_ISSUES``."""

    passed: bool
    matched: tuple[AVAValidationIssue, ...]
    unexpected: tuple[AVAValidationIssue, ...]
    missing: tuple[KnownIssueKey, ...]


class TimestampRangeError(ValueError):
    """Raised when converting absolute AVA timestamps yields out-of-range times."""

    def __init__(self, message: str, offenders: Sequence[dict[str, Any]]) -> None:
        super().__init__(message)
        self.offenders = tuple(offenders)


def _file_hashes(path: Path) -> dict[str, str]:
    data = path.read_bytes()
    return {
        "md5": hashlib.md5(data).hexdigest(),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def parse_ava_file_names(file_names_txt: Path) -> tuple[dict[str, str], int]:
    """Parse ``ava_speech_file_names_v1.txt`` defensively.

    Format: one media filename per line (``<video_id>.<ext>``), UTF-8 (BOM
    tolerated), no header. Blank lines are skipped and counted. Duplicate
    entries or conflicting extensions for the same video ID raise ``ValueError``.
    """
    text = file_names_txt.read_text(encoding="utf-8-sig")
    mapping: dict[str, str] = {}
    blank_lines = 0

    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            blank_lines += 1
            continue
        vid = Path(stripped).stem
        if not vid:
            raise ValueError(
                f"Invalid filename at {file_names_txt}:{line_no}: {raw_line!r}"
            )
        if vid in mapping and mapping[vid] != stripped:
            raise ValueError(
                f"Conflicting filenames for video_id {vid!r}: "
                f"{mapping[vid]!r} vs {stripped!r}"
            )
        mapping[vid] = stripped
    return mapping, blank_lines


def parse_ava_speech(
    labels_csv: Path,
    file_names_txt: Path,
    *,
    expected_window: tuple[float, float] = (AVA_WINDOW_START, AVA_WINDOW_END),
) -> AVAParseResult:
    """Parse and validate AVA-Speech CSV and filename list without mutating inputs."""
    labels_csv = Path(labels_csv)
    file_names_txt = Path(file_names_txt)

    file_names, fn_blank_lines = parse_ava_file_names(file_names_txt)
    csv_path_str = str(labels_csv)

    issues: list[AVAValidationIssue] = []
    if fn_blank_lines:
        issues.append(
            AVAValidationIssue(
                path=str(file_names_txt),
                line_no=0,
                video_id="",
                raw_fields=(),
                code=BLANK_LINES_SKIPPED,
                message=f"Skipped {fn_blank_lines} blank line(s) in file names list.",
                severity="warning",
            )
        )

    raw_by_vid: dict[str, list[AVAAnnotation]] = defaultdict(list)
    invalid_by_vid: Counter[str] = Counter()
    total_rows = 0
    valid_rows = 0
    invalid_rows = 0
    blank_lines = 0

    with labels_csv.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        for line_no, raw_row in enumerate(reader, start=1):
            fields = tuple(cell.strip() for cell in raw_row)
            if not raw_row or all(cell == "" for cell in fields):
                blank_lines += 1
                continue

            total_rows += 1
            if len(fields) != 4:
                invalid_rows += 1
                vid = fields[0] if fields else ""
                if vid:
                    invalid_by_vid[vid] += 1
                issues.append(
                    AVAValidationIssue(
                        path=csv_path_str,
                        line_no=line_no,
                        video_id=vid,
                        raw_fields=fields,
                        code=ROW_COLUMN_COUNT,
                        message=f"Expected 4 columns, got {len(fields)}.",
                    )
                )
                continue

            vid, s_str, e_str, label = fields
            if not vid:
                invalid_rows += 1
                issues.append(
                    AVAValidationIssue(
                        path=csv_path_str,
                        line_no=line_no,
                        video_id="",
                        raw_fields=fields,
                        code=ROW_EMPTY_VIDEO_ID,
                        message="Video ID is empty.",
                    )
                )
                continue

            try:
                start = float(s_str)
                end = float(e_str)
            except ValueError:
                invalid_rows += 1
                invalid_by_vid[vid] += 1
                issues.append(
                    AVAValidationIssue(
                        path=csv_path_str,
                        line_no=line_no,
                        video_id=vid,
                        raw_fields=fields,
                        code=ROW_BAD_TIMESTAMP,
                        message=f"Unparseable timestamp(s): {s_str!r}, {e_str!r}.",
                    )
                )
                continue

            if not math.isfinite(start) or not math.isfinite(end):
                invalid_rows += 1
                invalid_by_vid[vid] += 1
                issues.append(
                    AVAValidationIssue(
                        path=csv_path_str,
                        line_no=line_no,
                        video_id=vid,
                        raw_fields=fields,
                        code=ROW_NON_FINITE,
                        message=f"Non-finite timestamp(s): {start}, {end}.",
                    )
                )
                continue

            if end == start:
                invalid_rows += 1
                invalid_by_vid[vid] += 1
                issues.append(
                    AVAValidationIssue(
                        path=csv_path_str,
                        line_no=line_no,
                        video_id=vid,
                        raw_fields=fields,
                        code=ROW_ZERO_DURATION,
                        message=f"Zero-duration interval [{start}, {end}).",
                    )
                )
                continue

            if end < start:
                invalid_rows += 1
                invalid_by_vid[vid] += 1
                issues.append(
                    AVAValidationIssue(
                        path=csv_path_str,
                        line_no=line_no,
                        video_id=vid,
                        raw_fields=fields,
                        code=ROW_NEGATIVE_DURATION,
                        message=f"Negative-duration interval [{start}, {end}).",
                    )
                )
                continue

            if label not in SPEECH_LABEL_MAP:
                invalid_rows += 1
                invalid_by_vid[vid] += 1
                issues.append(
                    AVAValidationIssue(
                        path=csv_path_str,
                        line_no=line_no,
                        video_id=vid,
                        raw_fields=fields,
                        code=ROW_UNKNOWN_LABEL,
                        message=f"Unknown AVA-Speech label: {label!r}.",
                    )
                )
                continue

            if vid not in file_names:
                issues.append(
                    AVAValidationIssue(
                        path=csv_path_str,
                        line_no=line_no,
                        video_id=vid,
                        raw_fields=fields,
                        code=VIDEO_NOT_IN_FILE_LIST,
                        message=f"Video ID {vid!r} not found in file names list.",
                    )
                )

            win_start, win_end = expected_window
            if start < win_start - EPS or end > win_end + EPS:
                issues.append(
                    AVAValidationIssue(
                        path=csv_path_str,
                        line_no=line_no,
                        video_id=vid,
                        raw_fields=fields,
                        code=OUTSIDE_WINDOW,
                        message=(
                            f"Interval [{start}, {end}) falls outside "
                            f"[{win_start}, {win_end}]."
                        ),
                        severity="warning",
                    )
                )

            raw_by_vid[vid].append(
                AVAAnnotation(
                    video_id=vid,
                    start=start,
                    end=end,
                    label=label,
                    is_speech=SPEECH_LABEL_MAP[label],
                    line_no=line_no,
                )
            )
            valid_rows += 1

    if blank_lines:
        issues.append(
            AVAValidationIssue(
                path=csv_path_str,
                line_no=0,
                video_id="",
                raw_fields=(),
                code=BLANK_LINES_SKIPPED,
                message=f"Skipped {blank_lines} blank line(s) in labels CSV.",
                severity="warning",
            )
        )

    # Dataset-level duplicate, conflicting-label, overlap, and gap checks per video.
    videos: dict[str, AVAVideo] = {}
    all_vids = sorted(set(raw_by_vid) | set(invalid_by_vid))
    for vid in all_vids:
        anns = sorted(raw_by_vid.get(vid, []), key=lambda a: (a.start, a.end, a.line_no))
        seen_spans: dict[tuple[float, float], dict[str, AVAAnnotation]] = {}
        prev: AVAAnnotation | None = None
        for ann in anns:
            span = (ann.start, ann.end)
            if span in seen_spans:
                if ann.label in seen_spans[span]:
                    existing = seen_spans[span][ann.label]
                    issues.append(
                        AVAValidationIssue(
                            path=csv_path_str,
                            line_no=ann.line_no,
                            video_id=vid,
                            raw_fields=(vid, str(ann.start), str(ann.end), ann.label),
                            code=DUPLICATE_RECORD,
                            message=(
                                f"Duplicate interval [{ann.start}, {ann.end}) "
                                f"matching line {existing.line_no}."
                            ),
                        )
                    )
                else:
                    existing = next(iter(seen_spans[span].values()))
                    seen_spans[span][ann.label] = ann
                    issues.append(
                        AVAValidationIssue(
                            path=csv_path_str,
                            line_no=ann.line_no,
                            video_id=vid,
                            raw_fields=(vid, str(ann.start), str(ann.end), ann.label),
                            code=CONFLICTING_LABEL,
                            message=(
                                f"Conflicting label {ann.label!r} vs {existing.label!r} "
                                f"at [{ann.start}, {ann.end})."
                            ),
                        )
                    )
            else:
                seen_spans[span] = {ann.label: ann}

            if prev is not None:
                if ann.start < prev.end - EPS:
                    issues.append(
                        AVAValidationIssue(
                            path=csv_path_str,
                            line_no=ann.line_no,
                            video_id=vid,
                            raw_fields=(vid, str(ann.start), str(ann.end), ann.label),
                            code=OVERLAP,
                            message=(
                                f"Interval [{ann.start}, {ann.end}) overlaps "
                                f"[{prev.start}, {prev.end})."
                            ),
                        )
                    )
                elif ann.start > prev.end + EPS:
                    gap_s = ann.start - prev.end
                    issues.append(
                        AVAValidationIssue(
                            path=csv_path_str,
                            line_no=ann.line_no,
                            video_id=vid,
                            raw_fields=(vid, str(ann.start), str(ann.end), ann.label),
                            code=GAP,
                            message=(
                                f"Gap of {gap_s:.6f}s between {prev.end} "
                                f"and {ann.start}."
                            ),
                            severity="warning",
                        )
                    )
            prev = ann if prev is None or ann.end >= prev.end else prev

        videos[vid] = AVAVideo(
            video_id=vid,
            filename=file_names.get(vid),
            annotations=tuple(anns),
            invalid_count=invalid_by_vid[vid],
        )

    source_hashes = {
        "labels_csv": _file_hashes(labels_csv),
        "file_names_txt": _file_hashes(file_names_txt),
    }

    return AVAParseResult(
        videos=videos,
        issues=tuple(issues),
        total_rows=total_rows,
        valid_rows=valid_rows,
        invalid_rows=invalid_rows,
        blank_lines=blank_lines,
        file_names=file_names,
        source_hashes=source_hashes,
        file_names_blank_lines=fn_blank_lines,
    )


def check_known_issues(
    issues: Iterable[AVAValidationIssue],
    known_issues: frozenset[KnownIssueKey] = KNOWN_ISSUES,
    *,
    ignore_codes: frozenset[str] = frozenset({BLANK_LINES_SKIPPED}),
) -> TripwireResult:
    """Compare observed issues against ``known_issues``.

    Passes only when every observed issue is registered AND every registered
    issue was observed.
    """
    matched: list[AVAValidationIssue] = []
    unexpected: list[AVAValidationIssue] = []
    matched_keys: set[KnownIssueKey] = set()

    for issue in issues:
        if issue.code in ignore_codes:
            continue
        key = issue.to_key()
        if key in known_issues:
            matched.append(issue)
            matched_keys.add(key)
        else:
            unexpected.append(issue)

    missing = tuple(sorted(known_issues - matched_keys, key=lambda k: (k.line_no, k.code)))
    passed = len(unexpected) == 0 and len(missing) == 0
    return TripwireResult(
        passed=passed,
        matched=tuple(matched),
        unexpected=tuple(unexpected),
        missing=missing,
    )


def to_relative(
    annotations: Sequence[AVAAnnotation],
    *,
    offset_s: float = AVA_WINDOW_START,
    duration_s: float = 900.0,
    tol: float = 1e-6,
) -> tuple[AVAAnnotation, ...]:
    """Convert absolute source-video timestamps into extracted-audio relative times.

    Raises ``TimestampRangeError`` listing all offending intervals rather than
    silently clamping out-of-range values.
    """
    converted: list[AVAAnnotation] = []
    offenders: list[dict[str, Any]] = []

    for ann in annotations:
        rel_start = ann.start - offset_s
        rel_end = ann.end - offset_s
        if rel_start < -tol or rel_end > duration_s + tol or rel_end <= rel_start:
            offenders.append(
                {
                    "video_id": ann.video_id,
                    "line_no": ann.line_no,
                    "abs_start": ann.start,
                    "abs_end": ann.end,
                    "rel_start": rel_start,
                    "rel_end": rel_end,
                    "label": ann.label,
                }
            )
            continue
        converted.append(
            AVAAnnotation(
                video_id=ann.video_id,
                start=rel_start,
                end=rel_end,
                label=ann.label,
                is_speech=ann.is_speech,
                line_no=ann.line_no,
            )
        )

    if offenders:
        raise TimestampRangeError(
            f"{len(offenders)} annotation(s) fall outside relative range "
            f"[0.0, {duration_s}] (offset={offset_s}, tol={tol}).",
            offenders=offenders,
        )
    return tuple(converted)


def ava_video_to_eval_item(
    video: AVAVideo,
    audio_path: Path | None = None,
    *,
    split: str | None = None,
    offset_s: float = AVA_WINDOW_START,
    duration_s: float = 900.0,
    tol: float = 1e-6,
) -> EvalItem:
    """Convert an ``AVAVideo`` into a generic ``EvalItem`` with relative intervals."""
    rel_anns = to_relative(
        video.annotations,
        offset_s=offset_s,
        duration_s=duration_s,
        tol=tol,
    )
    intervals = tuple(ann.to_labeled_interval() for ann in rel_anns)
    container = Path(video.filename).suffix.lstrip(".") if video.filename else None
    return EvalItem(
        dataset="ava_speech",
        file_id=video.video_id,
        audio_path=audio_path,
        truth=IntervalTruth(intervals=intervals),
        split=split,
        expected_duration_s=duration_s,
        metadata={
            "filename": video.filename,
            "container": container,
            "invalid_count": video.invalid_count,
            "offset_s": offset_s,
        },
    )
