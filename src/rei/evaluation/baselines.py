"""Metric sanity baselines: all-speech, all-non-speech, prior-random, oracle-jitter."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from rei.evaluation.datasets.base import EvalItem, FrameMaskTruth, IntervalTruth
from rei.evaluation.intervals import align_labeled_intervals, frame_midpoints
from rei.evaluation.metrics import ConfusionCounts, metrics_from_counts


def _item_truth_and_mids(
    item: EvalItem,
    duration_s: float,
    frame_ms: int = 20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    hop_s = frame_ms / 1000.0
    frame_s = hop_s
    n_frames = math.floor(duration_s / hop_s + 1e-9)
    mids = frame_midpoints(n_frames, hop_s, frame_s, duration_s, mode="actual")

    if isinstance(item.truth, FrameMaskTruth):
        raw = np.asarray(item.truth.mask)[:n_frames]
        if raw.dtype == np.bool_:
            return raw, np.ones(raw.shape[0], dtype=np.bool_), mids[: raw.shape[0]]
        return raw == 1, raw >= 0, mids[: raw.shape[0]]

    if not isinstance(item.truth, IntervalTruth):
        raise TypeError(f"Unsupported truth type: {type(item.truth)}")

    labels = sorted({iv.label for iv in item.truth.intervals})
    label_to_id = {lbl: idx for idx, lbl in enumerate(labels)}
    is_speech_map = {iv.label: iv.is_speech for iv in item.truth.intervals}
    aligned = align_labeled_intervals(
        item.truth.intervals,
        label_to_id=label_to_id,
        n_frames=n_frames,
        hop_s=hop_s,
        frame_s=frame_s,
        duration_s=duration_s,
        mode="actual",
    )
    labelled = aligned >= 0
    speech_ids = [idx for lbl, idx in label_to_id.items() if is_speech_map[lbl]]
    truth_speech = np.isin(aligned, speech_ids) if speech_ids else np.zeros(n_frames, dtype=np.bool_)
    return truth_speech, labelled, mids


def _shift_mask(mask: np.ndarray, shift_frames: int) -> np.ndarray:
    if shift_frames == 0 or mask.size == 0:
        return mask.copy()
    out = np.zeros_like(mask, dtype=np.bool_)
    if shift_frames > 0:
        if shift_frames < mask.size:
            out[shift_frames:] = mask[:-shift_frames]
    else:
        k = -shift_frames
        if k < mask.size:
            out[:-k] = mask[k:]
    return out


def compute_sanity_baselines(
    items: Sequence[EvalItem],
    *,
    frame_ms: int = 20,
    seed: int = 12345,
    jitter_frames: Sequence[int] = (1, 2, 5, 10),
) -> dict[str, Any]:
    """Compute trivial reference baselines pooled across ``items``."""
    rng = np.random.default_rng(seed)

    per_item_truth: list[tuple[np.ndarray, np.ndarray]] = []
    total_speech = 0
    total_labelled = 0
    for item in items:
        dur = item.expected_duration_s if item.expected_duration_s is not None else 900.0
        truth, labelled, _ = _item_truth_and_mids(item, dur, frame_ms=frame_ms)
        per_item_truth.append((truth, labelled))
        total_speech += int(np.count_nonzero(truth & labelled))
        total_labelled += int(np.count_nonzero(labelled))

    speech_prior = total_speech / total_labelled if total_labelled else 0.0

    def _pool_pred(pred_fn) -> dict[str, Any]:
        counts = ConfusionCounts.zero()
        for truth, labelled in per_item_truth:
            preds = pred_fn(truth)
            counts = counts + ConfusionCounts.from_arrays(truth[labelled], preds[labelled])
        return metrics_from_counts(counts.tp, counts.fp, counts.fn, counts.tn).to_dict()

    results: dict[str, Any] = {
        "frame_ms": frame_ms,
        "speech_prior": speech_prior,
        "seed": seed,
        "all_speech": _pool_pred(lambda t: np.ones_like(t, dtype=np.bool_)),
        "all_non_speech": _pool_pred(lambda t: np.zeros_like(t, dtype=np.bool_)),
        "prior_random": _pool_pred(
            lambda t: rng.random(t.shape[0]) < speech_prior
        ),
        "oracle_with_jitter": {},
    }

    for k in jitter_frames:
        results["oracle_with_jitter"][f"+{k}"] = _pool_pred(
            lambda t, shift=k: _shift_mask(t, shift)
        )
        results["oracle_with_jitter"][f"-{k}"] = _pool_pred(
            lambda t, shift=-k: _shift_mask(t, shift)
        )
    return results
