"""Tests for boundary-collar masking and transition rules."""

import numpy as np

from rei.evaluation.intervals import (
    LabeledInterval,
    binary_transitions,
    collar_mask,
    frame_midpoints,
)


def test_collar_zero_excludes_nothing():
    mids = frame_midpoints(20, 0.02, 0.02, 0.40, mode="actual")
    tr = np.asarray([0.10, 0.25], dtype=np.float64)
    mask = collar_mask(mids, tr, collar_s=0.0)
    assert not mask.any()


def test_positive_to_positive_transition_ignored():
    ivs = [
        LabeledInterval(0.0, 1.0, "NO_SPEECH", False),
        LabeledInterval(1.0, 2.0, "CLEAN_SPEECH", True),
        LabeledInterval(2.0, 3.0, "SPEECH_WITH_MUSIC", True),
        LabeledInterval(3.0, 4.0, "SPEECH_WITH_NOISE", True),
        LabeledInterval(4.0, 5.0, "NO_SPEECH", False),
    ]
    tr = binary_transitions(ivs)
    # Only 1.0 (off->on) and 4.0 (on->off), NOT 2.0 or 3.0!
    assert tr.tolist() == [1.0, 4.0]


def test_collar_excludes_symmetric_window_around_transitions():
    mids = np.asarray([0.05, 0.09, 0.10, 0.11, 0.15, 0.20], dtype=np.float64)
    tr = np.asarray([0.10], dtype=np.float64)
    mask = collar_mask(mids, tr, collar_s=0.02)
    assert mask.tolist() == [False, True, True, True, False, False]
    assert int(np.count_nonzero(mask)) == 3
