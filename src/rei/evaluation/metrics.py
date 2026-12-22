"""Count-based VAD evaluation metrics and backward-compatible helpers.

Undefined-value convention for ``Metrics`` / ``metrics_from_counts``:
- ``precision``: ``None`` when ``tp + fp == 0``.
- ``recall`` / ``fnr``: ``None`` when ``tp + fn == 0``.
- ``fpr`` / ``specificity``: ``None`` when ``fp + tn == 0``.
- ``f1``: ``None`` if ``precision`` or ``recall`` is ``None``; ``0.0`` if both
  are defined and equal to ``0.0``.
- ``accuracy`` / ``predicted_speech_ratio`` / ``truth_speech_ratio``: ``None``
  when ``total_frames == 0``.
- ``balanced_accuracy`` / ``hter``: ``None`` when either ``recall`` or
  ``specificity`` / ``fpr`` is ``None``.
- ``mcc``: ``None`` when any marginal sum is zero; computed using exact Python
  integer arithmetic to avoid overflow or underflow for large frame counts.

The legacy compatibility helper ``calculate_metrics`` preserves the original
script convention of returning ``0.0`` for undefined values and naming FPR
``false_positive_rate``.

KERNEL CONTRACT (confusion_counts):
- Backend hook: ``KERNEL_BACKEND = "python"``.
- Inputs: ``truth`` and ``predictions`` as 1D equal-length arrays (bool or
  convertible to bool without NaN; explicit coercion performed at API edge).
- Returns: ``(tp, fp, fn, tn)`` as non-negative Python ``int`` 4-tuple.
- Pure function: no dataclasses, I/O, logging, or global mutable state.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

KERNEL_BACKEND = "python"


def _as_bool_array(values: Sequence[Any] | np.ndarray, name: str) -> np.ndarray:
    """Explicitly coerce a 1D sequence/array to a boolean NumPy array.

    Accepts bool arrays directly; integer/float arrays are converted via
    ``astype(bool)`` after validating 1D shape and finiteness for floats.
    """
    arr = np.asarray(values)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {arr.shape}.")
    if arr.dtype == np.bool_:
        return arr
    if np.issubdtype(arr.dtype, np.floating) and not np.isfinite(arr).all():
        raise ValueError(f"{name} contains NaN or infinite values.")
    if arr.size == 0:
        return np.empty(0, dtype=np.bool_)
    if not (
        np.issubdtype(arr.dtype, np.integer)
        or np.issubdtype(arr.dtype, np.floating)
        or arr.dtype == object
    ):
        raise ValueError(f"{name} has unsupported dtype {arr.dtype}.")
    return arr.astype(np.bool_, copy=False)


def confusion_counts(
    truth: np.ndarray,
    predictions: np.ndarray,
) -> tuple[int, int, int, int]:
    """Compute binary confusion counts ``(tp, fp, fn, tn)`` from 1D bool arrays."""
    if truth.shape[0] != predictions.shape[0]:
        raise ValueError(
            "Ground truth and prediction lengths do not match: "
            f"truth={truth.shape[0]}, predictions={predictions.shape[0]}."
        )
    if truth.shape[0] == 0:
        return (0, 0, 0, 0)

    tp = int(np.count_nonzero(truth & predictions))
    fp = int(np.count_nonzero((~truth) & predictions))
    fn = int(np.count_nonzero(truth & (~predictions)))
    tn = int(np.count_nonzero((~truth) & (~predictions)))
    return (tp, fp, fn, tn)


@dataclass(frozen=True, slots=True)
class ConfusionCounts:
    """Validated non-negative binary confusion-matrix counts."""

    tp: int
    fp: int
    fn: int
    tn: int

    def __post_init__(self) -> None:
        for field_name in ("tp", "fp", "fn", "tn"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise TypeError(f"{field_name} must be an integer, got {type(value)}.")
            int_value = int(value)
            if int_value < 0:
                raise ValueError(f"{field_name} must be non-negative, got {int_value}.")
            object.__setattr__(self, field_name, int_value)

    def __add__(self, other: ConfusionCounts) -> ConfusionCounts:
        if not isinstance(other, ConfusionCounts):
            return NotImplemented
        return ConfusionCounts(
            tp=self.tp + other.tp,
            fp=self.fp + other.fp,
            fn=self.fn + other.fn,
            tn=self.tn + other.tn,
        )

    @property
    def total(self) -> int:
        return self.tp + self.fp + self.fn + self.tn

    @classmethod
    def zero(cls) -> ConfusionCounts:
        return cls(tp=0, fp=0, fn=0, tn=0)

    @classmethod
    def from_arrays(
        cls,
        truth: Sequence[Any] | np.ndarray,
        predictions: Sequence[Any] | np.ndarray,
    ) -> ConfusionCounts:
        t_arr = _as_bool_array(truth, "truth")
        p_arr = _as_bool_array(predictions, "predictions")
        tp, fp, fn, tn = confusion_counts(t_arr, p_arr)
        return cls(tp=tp, fp=fp, fn=fn, tn=tn)

    def to_metrics(self) -> Metrics:
        return metrics_from_counts(self.tp, self.fp, self.fn, self.tn)


@dataclass(frozen=True, slots=True)
class Metrics:
    """Complete binary VAD metrics derived from confusion-matrix counts."""

    tp: int
    fp: int
    fn: int
    tn: int
    total_frames: int
    precision: float | None
    recall: float | None
    f1: float | None
    fpr: float | None
    fnr: float | None
    specificity: float | None
    accuracy: float | None
    balanced_accuracy: float | None
    hter: float | None
    mcc: float | None
    predicted_speech_ratio: float | None
    truth_speech_ratio: float | None

    def to_dict(self) -> dict[str, int | float | None]:
        """Serialize metrics to a JSON-friendly dictionary."""
        return {
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "tn": self.tn,
            "total_frames": self.total_frames,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "fpr": self.fpr,
            "fnr": self.fnr,
            "specificity": self.specificity,
            "accuracy": self.accuracy,
            "balanced_accuracy": self.balanced_accuracy,
            "hter": self.hter,
            "mcc": self.mcc,
            "predicted_speech_ratio": self.predicted_speech_ratio,
            "truth_speech_ratio": self.truth_speech_ratio,
        }


def _safe_mcc(tp: int, fp: int, fn: int, tn: int) -> float | None:
    """Compute Matthews correlation coefficient using exact Python int arithmetic."""
    m1 = tp + fp
    m2 = tp + fn
    m3 = tn + fp
    m4 = tn + fn
    if m1 == 0 or m2 == 0 or m3 == 0 or m4 == 0:
        return None
    numerator = tp * tn - fp * fn
    denom_sq = m1 * m2 * m3 * m4
    # Exact arbitrary-precision scaling avoids float overflow for huge counts.
    return float(numerator / math.sqrt(float(denom_sq))) if denom_sq < 10**300 else (
        float(numerator) / math.exp(
            0.5 * (math.log(m1) + math.log(m2) + math.log(m3) + math.log(m4))
        )
    )


def metrics_from_counts(tp: int, fp: int, fn: int, tn: int) -> Metrics:
    """Derive all binary VAD metrics from integer confusion-matrix counts."""
    counts = ConfusionCounts(tp=tp, fp=fp, fn=fn, tn=tn)
    tp, fp, fn, tn = counts.tp, counts.fp, counts.fn, counts.tn
    total = counts.total

    pred_pos = tp + fp
    truth_pos = tp + fn
    truth_neg = fp + tn

    precision = tp / pred_pos if pred_pos else None
    recall = tp / truth_pos if truth_pos else None
    fnr = fn / truth_pos if truth_pos else None
    fpr = fp / truth_neg if truth_neg else None
    specificity = tn / truth_neg if truth_neg else None

    if precision is None or recall is None:
        f1 = None
    elif precision + recall == 0.0:
        f1 = 0.0
    else:
        f1 = 2.0 * precision * recall / (precision + recall)

    accuracy = (tp + tn) / total if total else None
    balanced_accuracy = (
        (recall + specificity) / 2.0
        if recall is not None and specificity is not None
        else None
    )
    hter = (fpr + fnr) / 2.0 if fpr is not None and fnr is not None else None
    mcc = _safe_mcc(tp, fp, fn, tn)
    predicted_speech_ratio = pred_pos / total if total else None
    truth_speech_ratio = truth_pos / total if total else None

    return Metrics(
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        total_frames=total,
        precision=precision,
        recall=recall,
        f1=f1,
        fpr=fpr,
        fnr=fnr,
        specificity=specificity,
        accuracy=accuracy,
        balanced_accuracy=balanced_accuracy,
        hter=hter,
        mcc=mcc,
        predicted_speech_ratio=predicted_speech_ratio,
        truth_speech_ratio=truth_speech_ratio,
    )


_MACRO_FIELDS = (
    "precision",
    "recall",
    "f1",
    "fpr",
    "fnr",
    "specificity",
    "accuracy",
    "balanced_accuracy",
    "hter",
    "mcc",
    "predicted_speech_ratio",
    "truth_speech_ratio",
)


def macro_average(
    per_file_metrics: Iterable[Metrics | Mapping[str, Any]],
) -> dict[str, dict[str, float | int | None]]:
    """Secondary view: unweighted mean of defined per-file metrics.

    Never use this as the headline metric; pooled metrics must be computed from
    summed confusion counts via ``ConfusionCounts`` and ``metrics_from_counts``.
    """
    rows = [
        m.to_dict() if isinstance(m, Metrics) else dict(m)
        for m in per_file_metrics
    ]
    summary: dict[str, dict[str, float | int | None]] = {}
    for field_name in _MACRO_FIELDS:
        defined = [
            float(row[field_name])
            for row in rows
            if row.get(field_name) is not None
        ]
        summary[field_name] = {
            "mean": sum(defined) / len(defined) if defined else None,
            "n_files": len(defined),
        }
    return summary


def calculate_metrics(
    truth: Sequence[Any] | np.ndarray,
    predictions: Sequence[Any] | np.ndarray,
) -> dict[str, int | float]:
    """Backward-compatible metric function matching ``scripts/evaluate_vad.py``.

    Returns ``0.0`` for mathematically undefined denominators and uses the
    legacy ``false_positive_rate`` key name.
    """
    counts = ConfusionCounts.from_arrays(truth, predictions)
    m = counts.to_metrics()
    return {
        "tp": m.tp,
        "fp": m.fp,
        "fn": m.fn,
        "tn": m.tn,
        "precision": 0.0 if m.precision is None else m.precision,
        "recall": 0.0 if m.recall is None else m.recall,
        "f1": 0.0 if m.f1 is None else m.f1,
        "false_positive_rate": 0.0 if m.fpr is None else m.fpr,
        "accuracy": 0.0 if m.accuracy is None else m.accuracy,
    }


def add_counts(total: dict[str, int], metrics: Mapping[str, int | float]) -> None:
    """Backward-compatible in-place confusion-count accumulator."""
    for key in ("tp", "fp", "fn", "tn"):
        total[key] += int(metrics[key])
