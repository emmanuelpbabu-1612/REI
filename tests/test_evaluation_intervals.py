"""Tests for interval validation, midpoint modes, alignment edges, and stats."""

import math

import numpy as np
import pytest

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
)
from rei.evaluation.intervals import (
    LabeledInterval,
    align_frames,
    align_labeled_intervals,
    check_prediction_length,
    frame_midpoints,
    interval_stats,
    validate_intervals,
)


def _iv(s, e, label="SPEECH", speech=True):
    return LabeledInterval(start=s, end=e, label=label, is_speech=speech)


def test_validate_intervals_all_error_and_warning_codes():
    raw = [
        _iv(1.0, 2.0),
        _iv(2.0, 2.0),  # zero duration
        _iv(3.0, 2.0),  # negative/reversed duration
        _iv(-0.5, 0.5),  # negative start
        _iv(math.nan, 1.0),  # NaN
        _iv(0.0, math.inf),  # inf
        _iv(0.0, 0.5, label="BOGUS"),  # unknown label
        _iv(1.0, 2.0),  # duplicate
        _iv(1.0, 2.0, label="NO_SPEECH", speech=False),  # conflicting label
        _iv(1.5, 2.5),  # overlap
        _iv(3.5, 4.0),  # gap & outside window
    ]
    res = validate_intervals(
        raw,
        require_non_overlap=True,
        expected_window=(0.0, 3.0),
        allowed_labels={"SPEECH", "NO_SPEECH"},
    )
    codes = {d.code for d in res.issues}
    assert INTERVAL_ZERO_DURATION in codes
    assert INTERVAL_NEGATIVE_DURATION in codes
    assert INTERVAL_NEGATIVE_START in codes
    assert INTERVAL_NON_FINITE in codes
    assert INTERVAL_UNKNOWN_LABEL in codes
    assert INTERVAL_DUPLICATE in codes
    assert INTERVAL_CONFLICTING_LABEL in codes
    assert INTERVAL_OVERLAP in codes
    assert INTERVAL_GAP in codes
    assert INTERVAL_OUTSIDE_WINDOW in codes
    # Input list is untouched and output valid tuple is sorted.
    assert len(raw) == 11
    assert isinstance(res.valid, tuple)


def test_midpoint_exact_start_and_end_half_open():
    # Single interval [0.03, 0.07)
    # Frame midpoints at 0.01, 0.03 (exact start -> IN), 0.05 (IN), 0.07 (exact end -> OUT), 0.09
    out = align_frames(
        starts=np.asarray([0.03], dtype=np.float64),
        ends=np.asarray([0.07], dtype=np.float64),
        label_idx=np.asarray([1], dtype=np.int16),
        n_frames=5,
        hop_s=0.02,
        frame_s=0.02,
        duration_s=0.10,
        mode="actual",
    )
    assert out.tolist() == [-1, 1, 1, -1, -1]


def test_adjacent_boundary_assigns_right_interval():
    out = align_frames(
        starts=np.asarray([0.0, 0.05], dtype=np.float64),
        ends=np.asarray([0.05, 0.10], dtype=np.float64),
        label_idx=np.asarray([0, 1], dtype=np.int16),
        n_frames=5,
        hop_s=0.02,
        frame_s=0.02,
        duration_s=0.10,
        mode="actual",
    )
    # Midpoints: 0.01(0), 0.03(0), 0.05(1!), 0.07(1), 0.09(1)
    assert out.tolist() == [0, 0, 1, 1, 1]


def test_partial_final_frame_nominal_vs_actual():
    # duration=0.044s, hop=frame=0.02s -> 3 frames: [0,0.02), [0.02,0.04), [0.04,0.044)
    # nominal mid of frame 2 = 0.05; actual mid of frame 2 = 0.042
    # interval [0.04, 0.044) -> actual mid 0.042 IN, nominal mid 0.05 OUT
    mids_nom = frame_midpoints(3, 0.02, 0.02, 0.044, mode="nominal")
    mids_act = frame_midpoints(3, 0.02, 0.02, 0.044, mode="actual")
    assert mids_nom[2] == pytest.approx(0.05)
    assert mids_act[2] == pytest.approx(0.042)

    out_nom = align_frames(
        np.asarray([0.04]), np.asarray([0.044]), np.asarray([1], dtype=np.int16),
        3, 0.02, 0.02, 0.044, mode="nominal",
    )
    out_act = align_frames(
        np.asarray([0.04]), np.asarray([0.044]), np.asarray([1], dtype=np.int16),
        3, 0.02, 0.02, 0.044, mode="actual",
    )
    assert out_nom.tolist() == [-1, -1, -1]
    assert out_act.tolist() == [-1, -1, 1]


def test_short_interval_and_empty_and_beyond_duration():
    # Interval shorter than one frame centered between midpoints -> missed
    out_short = align_frames(
        np.asarray([0.022]), np.asarray([0.026]), np.asarray([1], dtype=np.int16),
        3, 0.02, 0.02, 0.06, mode="actual",
    )
    assert out_short.tolist() == [-1, -1, -1]

    # Empty interval list -> all -1
    out_empty = align_labeled_intervals(
        [], label_to_id={}, n_frames=4, hop_s=0.02, frame_s=0.02, duration_s=0.08
    )
    assert out_empty.tolist() == [-1, -1, -1, -1]

    # Interval extending past audio duration still covers frames inside duration
    out_beyond = align_frames(
        np.asarray([0.02]), np.asarray([5.0]), np.asarray([1], dtype=np.int16),
        3, 0.02, 0.02, 0.06, mode="actual",
    )
    assert out_beyond.tolist() == [-1, 1, 1]


def test_check_prediction_length_tolerance():
    n, diag = check_prediction_length(100, 100)
    assert n == 100 and diag is None
    n, diag = check_prediction_length(101, 100)
    assert n == 100 and diag is not None and diag.code == "PREDICTION_LENGTH_TRIMMED"
    n, diag = check_prediction_length(99, 100)
    assert n == 99 and diag is not None
    with pytest.raises(ValueError, match="PREDICTION_LENGTH_MISMATCH"):
        check_prediction_length(102, 100)


def test_interval_stats():
    ivs = [
        _iv(0.0, 1.0, "NO_SPEECH", False),
        _iv(1.0, 2.5, "CLEAN_SPEECH", True),
        _iv(2.5, 3.0, "SPEECH_WITH_MUSIC", True),
        _iv(3.0, 4.0, "NO_SPEECH", False),
    ]
    st = interval_stats(ivs)
    assert st["count"] == 4
    assert st["total_duration_s"] == pytest.approx(4.0)
    assert st["speech_duration_s"] == pytest.approx(2.0)
    assert st["non_speech_duration_s"] == pytest.approx(2.0)
    assert st["speech_ratio"] == pytest.approx(0.5)
    assert st["transition_count"] == 2
