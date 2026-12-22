"""Tests for segment-level diagnostics and operating-point Pareto flags."""

import numpy as np
import pytest

from rei.evaluation.segments import (
    compute_operating_points,
    compute_segment_metrics,
    extract_segments_from_mask,
)


def test_extract_segments_from_mask():
    mask = np.asarray([False, True, True, False, True], dtype=np.bool_)
    starts, ends = extract_segments_from_mask(mask, hop_s=0.02, frame_s=0.02, duration_s=0.095)
    assert starts.tolist() == pytest.approx([0.02, 0.08])
    assert ends.tolist() == pytest.approx([0.06, 0.095])


def test_segment_metrics_hand_computed():
    # GT: [1.0, 2.0), [4.0, 5.0)
    # Pred: [1.1, 1.3), [1.5, 1.9), [8.0, 8.5)
    # Segment 0: overlapped by 2 preds (0.2 + 0.4 = 0.6 >= 50%), frag=2, onset=+0.1, offset=-0.1
    # Segment 1: missed -> onset/offset unmatched
    # Pred 2: spurious
    seg = compute_segment_metrics(
        gt_starts=np.asarray([1.0, 4.0]),
        gt_ends=np.asarray([2.0, 5.0]),
        pred_starts=np.asarray([1.1, 1.5, 8.0]),
        pred_ends=np.asarray([1.3, 1.9, 8.5]),
        edge_window_s=1.0,
    )
    assert seg["gt_segments"] == 2
    assert seg["pred_segments"] == 3
    assert seg["recall_any"] == pytest.approx(0.5)
    assert seg["recall_50"] == pytest.approx(0.5)
    assert seg["spurious_segments"] == 1
    assert seg["fragmentation"]["mean"] == pytest.approx(2.0)
    assert seg["fragmentation"]["max"] == 2
    assert seg["onset_error"]["matched_count"] == 1
    assert seg["onset_error"]["unmatched_count"] == 1
    assert seg["onset_error"]["median_s"] == pytest.approx(0.1)
    assert seg["offset_error"]["median_s"] == pytest.approx(-0.1)


def test_operating_points_pareto_flags():
    entries = [
        {"config_hash": "a", "engine": "e", "metrics": {"fpr": 0.1, "recall": 0.9, "f1": 0.9}},
        {"config_hash": "b", "engine": "e", "metrics": {"fpr": 0.2, "recall": 0.8, "f1": 0.7}},
        {"config_hash": "c", "engine": "e", "metrics": {"fpr": 0.01, "recall": 0.6, "f1": 0.7}},
    ]
    pts = compute_operating_points(entries)
    flags = {p["config_hash"]: p["pareto_optimal"] for p in pts}
    assert flags == {"a": True, "b": False, "c": True}
