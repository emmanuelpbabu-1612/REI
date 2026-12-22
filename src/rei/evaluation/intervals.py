"""Interval validation, frame timeline alignment, and boundary collars.

CONVENTIONS:
- All intervals are half-open ``[start, end)`` in seconds (``float``).
- Frame ``i`` covers ``[i * hop_s, min(i * hop_s + frame_s, duration_s))``.
  Frames with ``start >= duration_s`` do not exist; the final frame may be partial.
- Midpoint rule: a frame is labelled by the interval containing its midpoint.
  A midpoint exactly at ``start`` is inside; exactly at ``end`` is outside.
- Midpoint modes:
  - ``"nominal"``: ``mid = i * hop_s + frame_s / 2`` (matches legacy FSDD logic).
  - ``"actual"``:  ``mid = (frame_start + min(frame_start + frame_s, duration_s)) / 2``
    (default for AVA and new datasets).
- All floating-point boundary comparisons use the single module constant ``EPS``.

KERNEL CONTRACT (align_frames, collar_mask):
- Backend hook: ``KERNEL_BACKEND = "python"``.
- ``align_frames`` inputs:
  - ``starts``, ``ends``: 1D float64 arrays, equal length, sorted ascending by
    ``starts`` (and non-overlapping when exact matching is expected), ``starts < ends``.
  - ``label_idx``: 1D int16 array of the same length with non-negative class IDs.
  - ``n_frames``: non-negative int; ``hop_s > 0``, ``frame_s > 0``, ``duration_s >= 0``.
  - ``mode``: ``"actual"`` or ``"nominal"``.
- ``align_frames`` output: 1D ``int16`` array of length ``n_frames``; ``-1`` means
  unlabelled (no interval covered the frame midpoint).
- ``collar_mask`` inputs:
  - ``midpoints``: 1D float64 array (sorted ascending).
  - ``transitions``: 1D float64 array of binary transition timestamps (sorted ascending).
  - ``collar_s``: non-negative float (``0.0`` returns all ``False``).
- ``collar_mask`` output: 1D ``bool`` array of length ``len(midpoints)`` where
  ``True`` indicates the frame is excluded (within ``+-collar_s`` inclusive of
  a transition, within ``EPS`` tolerance).
- Pure functions: no dataclasses, I/O, logging, or global mutable state.
"""

from __future__ import annotations

import math
import statistics
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from rei.evaluation.diagnostics import (
    INTERVAL_CONFLICTING_LABEL,
    INTERVAL_DUPLICATE,
    INTERVAL_GAP,
    INTERVAL_NEGATIVE_DURATION,
    INTERVAL_NEGATIVE_START,
    INTERVAL_NON_FINITE,
    INTERVAL_OUTSIDE_WINDOW,
    INTERVAL_OVERLAP,
    INTERVAL_UNKNOWN_LABEL,
    INTERVAL_ZERO_DURATION,
    PREDICTION_LENGTH_MISMATCH,
    PREDICTION_LENGTH_TRIMMED,
    Diagnostic,
)

KERNEL_BACKEND = "python"
EPS = 1e-9
MidpointMode = Literal["nominal", "actual"]


@dataclass(frozen=True, slots=True)
class LabeledInterval:
    """Immutable half-open labelled interval ``[start, end)`` in seconds."""

    start: float
    end: float
    label: str
    is_speech: bool


@dataclass(frozen=True, slots=True)
class ValidationResult:
    """Result of validating a collection of intervals without mutating input."""

    valid: tuple[LabeledInterval, ...]
    issues: tuple[Diagnostic, ...]


def validate_intervals(
    intervals: Iterable[LabeledInterval],
    *,
    require_non_overlap: bool = True,
    expected_window: tuple[float, float] | None = None,
    allowed_labels: frozenset[str] | set[str] | None = None,
) -> ValidationResult:
    """Validate intervals and return sorted valid intervals plus diagnostics."""
    valid_list: list[LabeledInterval] = []
    issues: list[Diagnostic] = []

    for idx, interval in enumerate(intervals):
        s, e = interval.start, interval.end
        if not math.isfinite(s) or not math.isfinite(e):
            issues.append(
                Diagnostic(
                    code=INTERVAL_NON_FINITE,
                    severity="error",
                    message=f"Interval {idx} has non-finite timestamp(s): [{s}, {e}).",
                    context={"index": idx, "start": str(s), "end": str(e)},
                )
            )
            continue

        if s < -EPS:
            issues.append(
                Diagnostic(
                    code=INTERVAL_NEGATIVE_START,
                    severity="error",
                    message=f"Interval {idx} has negative start timestamp: {s}.",
                    context={"index": idx, "start": s, "end": e},
                )
            )
            continue

        if e < s:
            issues.append(
                Diagnostic(
                    code=INTERVAL_NEGATIVE_DURATION,
                    severity="error",
                    message=f"Interval {idx} has negative duration: [{s}, {e}).",
                    context={"index": idx, "start": s, "end": e},
                )
            )
            continue

        if abs(e - s) <= 0.0:
            issues.append(
                Diagnostic(
                    code=INTERVAL_ZERO_DURATION,
                    severity="error",
                    message=f"Interval {idx} has zero duration: [{s}, {e}).",
                    context={"index": idx, "start": s, "end": e},
                )
            )
            continue

        if allowed_labels is not None and interval.label not in allowed_labels:
            issues.append(
                Diagnostic(
                    code=INTERVAL_UNKNOWN_LABEL,
                    severity="error",
                    message=f"Interval {idx} has unknown label: {interval.label!r}.",
                    context={"index": idx, "label": interval.label},
                )
            )
            continue

        if expected_window is not None:
            win_start, win_end = expected_window
            if s < win_start - EPS or e > win_end + EPS:
                issues.append(
                    Diagnostic(
                        code=INTERVAL_OUTSIDE_WINDOW,
                        severity="warning",
                        message=(
                            f"Interval {idx} [{s}, {e}) falls outside expected "
                            f"window [{win_start}, {win_end}]."
                        ),
                        context={
                            "index": idx,
                            "start": s,
                            "end": e,
                            "window_start": win_start,
                            "window_end": win_end,
                        },
                    )
                )

        valid_list.append(interval)

    valid_list.sort(key=lambda iv: (iv.start, iv.end, iv.label))

    # Dataset-level duplicate / conflict / overlap / gap checks on sorted valid list.
    seen_spans: dict[tuple[float, float], set[str]] = {}
    prev: LabeledInterval | None = None
    deduped: list[LabeledInterval] = []
    for interval in valid_list:
        span_key = (interval.start, interval.end)
        if span_key in seen_spans:
            if interval.label in seen_spans[span_key]:
                issues.append(
                    Diagnostic(
                        code=INTERVAL_DUPLICATE,
                        severity="warning",
                        message=(
                            f"Duplicate interval [{interval.start}, {interval.end}) "
                            f"label={interval.label!r}."
                        ),
                        context={
                            "start": interval.start,
                            "end": interval.end,
                            "label": interval.label,
                        },
                    )
                )
                continue
            existing_label = min(seen_spans[span_key])
            seen_spans[span_key].add(interval.label)
            issues.append(
                Diagnostic(
                    code=INTERVAL_CONFLICTING_LABEL,
                    severity="error",
                    message=(
                        f"Conflicting labels for [{interval.start}, {interval.end}): "
                        f"{existing_label!r} vs {interval.label!r}."
                    ),
                    context={
                        "start": interval.start,
                        "end": interval.end,
                        "existing_label": existing_label,
                        "label": interval.label,
                    },
                )
            )
        else:
            seen_spans[span_key] = {interval.label}

        if prev is not None:
            if interval.start < prev.end - EPS:
                if require_non_overlap:
                    issues.append(
                        Diagnostic(
                            code=INTERVAL_OVERLAP,
                            severity="error",
                            message=(
                                f"Overlapping intervals [{prev.start}, {prev.end}) "
                                f"and [{interval.start}, {interval.end})."
                            ),
                            context={
                                "prev_end": prev.end,
                                "start": interval.start,
                                "overlap_s": prev.end - interval.start,
                            },
                        )
                    )
            elif interval.start > prev.end + EPS:
                gap_s = interval.start - prev.end
                issues.append(
                    Diagnostic(
                        code=INTERVAL_GAP,
                        severity="warning",
                        message=(
                            f"Gap of {gap_s:.6f}s between {prev.end} "
                            f"and {interval.start}."
                        ),
                        context={
                            "prev_end": prev.end,
                            "start": interval.start,
                            "gap_s": gap_s,
                        },
                    )
                )
        deduped.append(interval)
        prev = interval if prev is None or interval.end >= prev.end else prev

    return ValidationResult(valid=tuple(deduped), issues=tuple(issues))


def frame_midpoints(
    n_frames: int,
    hop_s: float,
    frame_s: float,
    duration_s: float,
    mode: MidpointMode = "actual",
) -> np.ndarray:
    """Compute frame midpoint timestamps in seconds for ``n_frames`` frames."""
    if n_frames < 0:
        raise ValueError(f"n_frames must be non-negative, got {n_frames}.")
    if hop_s <= 0.0 or frame_s <= 0.0:
        raise ValueError("hop_s and frame_s must be positive.")
    if duration_s < 0.0:
        raise ValueError("duration_s must be non-negative.")
    if mode not in ("nominal", "actual"):
        raise ValueError(f"Unknown midpoint mode: {mode!r}.")
    if n_frames == 0:
        return np.empty(0, dtype=np.float64)

    indices = np.arange(n_frames, dtype=np.float64)
    starts = indices * hop_s
    if mode == "nominal":
        return starts + 0.5 * frame_s
    ends = np.minimum(starts + frame_s, duration_s)
    return 0.5 * (starts + ends)


def align_frames(
    starts: np.ndarray,
    ends: np.ndarray,
    label_idx: np.ndarray,
    n_frames: int,
    hop_s: float,
    frame_s: float,
    duration_s: float,
    mode: MidpointMode = "actual",
) -> np.ndarray:
    """Linear-time two-pointer alignment of sorted half-open intervals to frames.

    Returns an ``int16`` array of shape ``(n_frames,)`` with the class index of
    the interval containing each frame midpoint, or ``-1`` when unlabelled.
    """
    out = np.full(n_frames, -1, dtype=np.int16)
    n_intervals = starts.shape[0]
    if n_frames == 0 or n_intervals == 0:
        return out

    mids = frame_midpoints(n_frames, hop_s, frame_s, duration_s, mode=mode)
    j = 0
    for i in range(n_frames):
        mid = float(mids[i])
        while j < n_intervals and float(ends[j]) <= mid + EPS:
            j += 1
        if j < n_intervals and float(starts[j]) <= mid + EPS < float(ends[j]) + EPS:
            # Strict half-open upper check when not within EPS of start/end ambiguity.
            if mid < float(ends[j]) - EPS:
                out[i] = label_idx[j]
            else:
                # Midpoint is effectively at ends[j]; advance to next interval if adjacent.
                k = j + 1
                while k < n_intervals and float(ends[k]) <= mid + EPS:
                    k += 1
                if k < n_intervals and float(starts[k]) <= mid + EPS < float(ends[k]) - EPS:
                    out[i] = label_idx[k]
                j = k
    return out


def align_labeled_intervals(
    intervals: Sequence[LabeledInterval],
    *,
    label_to_id: dict[str, int],
    n_frames: int,
    hop_s: float,
    frame_s: float,
    duration_s: float,
    mode: MidpointMode = "actual",
) -> np.ndarray:
    """Convenience wrapper converting ``LabeledInterval`` sequence to kernel arrays."""
    if not intervals:
        return np.full(n_frames, -1, dtype=np.int16)
    ordered = sorted(intervals, key=lambda iv: (iv.start, iv.end))
    starts = np.fromiter((iv.start for iv in ordered), dtype=np.float64, count=len(ordered))
    ends = np.fromiter((iv.end for iv in ordered), dtype=np.float64, count=len(ordered))
    label_idx = np.fromiter(
        (label_to_id[iv.label] for iv in ordered), dtype=np.int16, count=len(ordered)
    )
    return align_frames(starts, ends, label_idx, n_frames, hop_s, frame_s, duration_s, mode)


def merge_binary_segments(
    intervals: Sequence[LabeledInterval],
) -> tuple[np.ndarray, np.ndarray]:
    """Merge adjacent or overlapping positive speech intervals into ``(starts, ends)``."""
    positives = sorted(
        (iv for iv in intervals if iv.is_speech),
        key=lambda iv: (iv.start, iv.end),
    )
    if not positives:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    merged_starts: list[float] = [positives[0].start]
    merged_ends: list[float] = [positives[0].end]
    for iv in positives[1:]:
        if iv.start <= merged_ends[-1] + EPS:
            merged_ends[-1] = max(merged_ends[-1], iv.end)
        else:
            merged_starts.append(iv.start)
            merged_ends.append(iv.end)
    return (
        np.asarray(merged_starts, dtype=np.float64),
        np.asarray(merged_ends, dtype=np.float64),
    )


def binary_transitions(intervals: Sequence[LabeledInterval]) -> np.ndarray:
    """Return sorted timestamps of binary speech <-> non-speech transitions.

    Transitions between two positive conditions (e.g. ``CLEAN_SPEECH`` ->
    ``SPEECH_WITH_MUSIC``) do NOT produce a binary transition.
    """
    if not intervals:
        return np.empty(0, dtype=np.float64)
    ordered = sorted(intervals, key=lambda iv: (iv.start, iv.end))
    times: list[float] = []
    prev_end = ordered[0].end
    prev_speech = ordered[0].is_speech

    for iv in ordered[1:]:
        if iv.start > prev_end + EPS:
            # Unlabelled gap between prev and iv: treat edges of speech segments.
            if prev_speech:
                times.append(prev_end)
            if iv.is_speech:
                times.append(iv.start)
        elif iv.is_speech != prev_speech:
            times.append(iv.start)
        prev_end = max(prev_end, iv.end)
        prev_speech = iv.is_speech

    if not times:
        return np.empty(0, dtype=np.float64)
    # Deduplicate timestamps within EPS
    deduped = [times[0]]
    for t in times[1:]:
        if t - deduped[-1] > EPS:
            deduped.append(t)
    return np.asarray(deduped, dtype=np.float64)


def collar_mask(
    midpoints: np.ndarray,
    transitions: np.ndarray,
    collar_s: float,
) -> np.ndarray:
    """Return boolean mask marking frames within ``+-collar_s`` of any transition."""
    if collar_s < 0.0 or not math.isfinite(collar_s):
        raise ValueError(f"collar_s must be finite and non-negative, got {collar_s}.")
    n_frames = midpoints.shape[0]
    if n_frames == 0 or transitions.shape[0] == 0 or collar_s == 0.0:
        return np.zeros(n_frames, dtype=np.bool_)

    idx = np.searchsorted(transitions, midpoints, side="left")
    dist = np.full(n_frames, np.inf, dtype=np.float64)

    has_right = idx < transitions.shape[0]
    if has_right.any():
        dist[has_right] = np.minimum(
            dist[has_right],
            np.abs(transitions[idx[has_right]] - midpoints[has_right]),
        )
    has_left = idx > 0
    if has_left.any():
        dist[has_left] = np.minimum(
            dist[has_left],
            np.abs(midpoints[has_left] - transitions[idx[has_left] - 1]),
        )
    return dist <= collar_s + EPS


def check_prediction_length(
    pred_len: int,
    expected_len: int,
) -> tuple[int, Diagnostic | None]:
    """Compare prediction length against expected frame count.

    A ±1 frame discrepancy is resolved by trimming to ``min(pred_len, expected_len)``
    with a warning diagnostic. Larger discrepancies raise ``ValueError``.
    """
    diff = pred_len - expected_len
    if diff == 0:
        return pred_len, None
    if abs(diff) == 1:
        target = min(pred_len, expected_len)
        return target, Diagnostic(
            code=PREDICTION_LENGTH_TRIMMED,
            severity="warning",
            message=(
                f"Prediction length ({pred_len}) differed from expected ({expected_len}) "
                f"by {diff:+d} frame; trimmed to {target}."
            ),
            context={
                "pred_len": pred_len,
                "expected_len": expected_len,
                "trimmed_to": target,
            },
        )
    raise ValueError(
        f"[{PREDICTION_LENGTH_MISMATCH}] Prediction length ({pred_len}) does not match "
        f"expected frame count ({expected_len})."
    )


def interval_stats(intervals: Sequence[LabeledInterval]) -> dict[str, Any]:
    """Compute summary statistics over validated intervals."""
    if not intervals:
        return {
            "count": 0,
            "total_duration_s": 0.0,
            "speech_duration_s": 0.0,
            "non_speech_duration_s": 0.0,
            "speech_ratio": None,
            "per_label_duration_s": {},
            "per_label_count": {},
            "min_duration_s": None,
            "median_duration_s": None,
            "max_duration_s": None,
            "transition_count": 0,
        }

    durations = [iv.end - iv.start for iv in intervals]
    per_label_dur: dict[str, float] = {}
    per_label_cnt: Counter[str] = Counter()
    speech_dur = 0.0
    non_speech_dur = 0.0

    for iv, dur in zip(intervals, durations):
        per_label_dur[iv.label] = per_label_dur.get(iv.label, 0.0) + dur
        per_label_cnt[iv.label] += 1
        if iv.is_speech:
            speech_dur += dur
        else:
            non_speech_dur += dur

    total_dur = speech_dur + non_speech_dur
    return {
        "count": len(intervals),
        "total_duration_s": total_dur,
        "speech_duration_s": speech_dur,
        "non_speech_duration_s": non_speech_dur,
        "speech_ratio": speech_dur / total_dur if total_dur > 0.0 else None,
        "per_label_duration_s": dict(sorted(per_label_dur.items())),
        "per_label_count": dict(sorted(per_label_cnt.items())),
        "min_duration_s": min(durations),
        "median_duration_s": statistics.median(durations),
        "max_duration_s": max(durations),
        "transition_count": int(binary_transitions(intervals).shape[0]),
    }
