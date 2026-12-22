"""Tests for vectorised FP/FN error-position distance binning."""

import numpy as np

from rei.evaluation.segments import error_position_counts


def test_error_position_bins_exact():
    # Transition at t = 1.0
    mids = np.asarray([1.05, 1.30, 2.00, 3.50, 0.92, 0.70, 0.20], dtype=np.float64)
    # First 4 are FP (dist: 0.05, 0.30, 1.00, 2.50); last 3 are FN (dist: 0.08, 0.30, 0.80)
    truth = np.asarray([False, False, False, False, True, True, True], dtype=np.bool_)
    preds = np.asarray([True, True, True, True, False, False, False], dtype=np.bool_)
    tr = np.asarray([1.0], dtype=np.float64)

    res = error_position_counts(mids, truth, preds, tr)
    assert res["fp"] == {
        "le_0.1s": 1,
        "0.1_to_0.5s": 1,
        "0.5_to_2.0s": 1,
        "gt_2.0s": 1,
    }
    assert res["fn"] == {
        "le_0.1s": 1,
        "0.1_to_0.5s": 1,
        "gt_0.5s": 1,
    }
    assert res["fp_total"] == 4
    assert res["fn_total"] == 3


def test_error_position_no_transitions():
    mids = np.asarray([0.1, 0.2], dtype=np.float64)
    res = error_position_counts(
        mids,
        np.asarray([False, True]),
        np.asarray([True, False]),
        np.empty(0, dtype=np.float64),
    )
    assert res["fp_no_transition"] == 1
    assert res["fn_no_transition"] == 1
