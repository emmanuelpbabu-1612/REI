"""Empirical label-audio lag scan for development-split alignment auditing."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from rei.evaluation.datasets.base import EvalItem, IntervalTruth
from rei.evaluation.guard import HeldOutAccessError, _is_held_out
from rei.evaluation.intervals import align_labeled_intervals
from rei.evaluation.metrics import ConfusionCounts, metrics_from_counts

DEFAULT_MAX_LAG_S = 3.0
DEFAULT_STEP_S = 0.05
DEFAULT_MAX_CONFIRMED_LAG_S = 0.10
DEFAULT_MAX_CONFIRMED_F1_GAIN = 0.01


def _align_shifted_intervals(
    item: EvalItem,
    lag_s: float,
    n_frames: int,
    hop_s: float,
    duration_s: float,
) -> tuple[np.ndarray, np.ndarray]:
    assert isinstance(item.truth, IntervalTruth)
    labels = sorted({iv.label for iv in item.truth.intervals})
    label_to_id = {lbl: idx for idx, lbl in enumerate(labels)}
    is_speech_map = {iv.label: iv.is_speech for iv in item.truth.intervals}

    shifted = []
    for iv in item.truth.intervals:
        ns = iv.start + lag_s
        ne = iv.end + lag_s
        if ne <= 0.0 or ns >= duration_s:
            continue
        shifted.append(
            type(iv)(
                start=max(0.0, ns),
                end=min(duration_s, ne),
                label=iv.label,
                is_speech=iv.is_speech,
            )
        )

    aligned = align_labeled_intervals(
        shifted,
        label_to_id=label_to_id,
        n_frames=n_frames,
        hop_s=hop_s,
        frame_s=hop_s,
        duration_s=duration_s,
        mode="actual",
    )
    labelled = aligned >= 0
    speech_ids = [idx for lbl, idx in label_to_id.items() if is_speech_map[lbl]]
    truth_speech = np.isin(aligned, speech_ids) if speech_ids else np.zeros(n_frames, dtype=np.bool_)
    return truth_speech, labelled


def run_lag_scan(
    items: Sequence[EvalItem],
    predictions_by_file: dict[str, np.ndarray],
    *,
    frame_ms: int = 20,
    max_lag_s: float = DEFAULT_MAX_LAG_S,
    step_s: float = DEFAULT_STEP_S,
    max_confirmed_lag_s: float = DEFAULT_MAX_CONFIRMED_LAG_S,
    max_confirmed_f1_gain: float = DEFAULT_MAX_CONFIRMED_F1_GAIN,
) -> dict[str, Any]:
    """Scan ground-truth lag in ``[-max_lag_s, +max_lag_s]`` on development items only.

    Raises ``HeldOutAccessError`` if any item belongs to the held-out split.
    """
    held_out = [item.file_id for item in items if _is_held_out(item.split)]
    if held_out:
        raise HeldOutAccessError(
            "Refusing empirical lag scan on held-out split item(s): "
            f"{', '.join(held_out)}. Lag scans use labels and are restricted to dev."
        )

    n_steps = round(max_lag_s / step_s)
    lags = [round(i * step_s, 6) for i in range(-n_steps, n_steps + 1)]
    hop_s = frame_ms / 1000.0

    per_video_curves: dict[str, list[dict[str, Any]]] = {}
    pooled_counts_by_lag: dict[float, ConfusionCounts] = {
        lag: ConfusionCounts.zero() for lag in lags
    }

    for item in items:
        preds = np.asarray(predictions_by_file[item.file_id], dtype=np.bool_)
        n_frames = preds.shape[0]
        duration_s = (
            float(item.expected_duration_s)
            if item.expected_duration_s is not None
            else n_frames * hop_s
        )
        curve: list[dict[str, Any]] = []
        for lag in lags:
            truth, labelled = _align_shifted_intervals(item, lag, n_frames, hop_s, duration_s)
            c = ConfusionCounts.from_arrays(truth[labelled], preds[labelled])
            pooled_counts_by_lag[lag] = pooled_counts_by_lag[lag] + c
            m = c.to_metrics()
            curve.append({"lag_s": lag, "f1": m.f1, "mcc": m.mcc})
        per_video_curves[item.file_id] = curve

    pooled_curve: list[dict[str, Any]] = []
    for lag in lags:
        c = pooled_counts_by_lag[lag]
        m = metrics_from_counts(c.tp, c.fp, c.fn, c.tn)
        pooled_curve.append({"lag_s": lag, "f1": m.f1, "mcc": m.mcc})

    zero_entry = next(pt for pt in pooled_curve if abs(pt["lag_s"]) < 1e-9)
    zero_f1 = zero_entry["f1"] or 0.0
    best_entry = max(pooled_curve, key=lambda pt: (pt["f1"] or -1.0, -abs(pt["lag_s"])))
    best_lag_s = float(best_entry["lag_s"])
    best_f1 = float(best_entry["f1"] or 0.0)
    f1_gain = best_f1 - zero_f1

    per_video_best: dict[str, dict[str, Any]] = {}
    for vid, curve in per_video_curves.items():
        z = next(pt for pt in curve if abs(pt["lag_s"]) < 1e-9)
        b = max(curve, key=lambda pt: (pt["f1"] or -1.0, -abs(pt["lag_s"])))
        per_video_best[vid] = {
            "zero_lag_f1": z["f1"],
            "zero_lag_mcc": z["mcc"],
            "best_lag_s": b["lag_s"],
            "best_f1": b["f1"],
            "best_mcc": b["mcc"],
            "f1_gain": (b["f1"] or 0.0) - (z["f1"] or 0.0),
        }

    confirmed = (
        abs(best_lag_s) <= max_confirmed_lag_s + 1e-9
        and f1_gain < max_confirmed_f1_gain
    )
    return {
        "verdict": "confirmed" if confirmed else "failed",
        "max_lag_s": max_lag_s,
        "step_s": step_s,
        "thresholds": {
            "max_confirmed_lag_s": max_confirmed_lag_s,
            "max_confirmed_f1_gain": max_confirmed_f1_gain,
        },
        "pooled_zero_lag_f1": zero_f1,
        "pooled_zero_lag_mcc": zero_entry["mcc"],
        "pooled_best_lag_s": best_lag_s,
        "pooled_best_f1": best_f1,
        "pooled_best_mcc": best_entry["mcc"],
        "pooled_f1_gain": f1_gain,
        "per_video_best": per_video_best,
        "pooled_curve": pooled_curve,
        "per_video_curves": per_video_curves,
    }
