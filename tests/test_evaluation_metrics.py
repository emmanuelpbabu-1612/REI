"""Tests for count-based metrics, undefined conventions, MCC, and pooling."""

import math

import numpy as np
import pytest

from rei.evaluation.metrics import (
    ConfusionCounts,
    add_counts,
    calculate_metrics,
    confusion_counts,
    macro_average,
    metrics_from_counts,
)


def test_metrics_perfect():
    m = metrics_from_counts(tp=10, fp=0, fn=0, tn=15)
    assert m.total_frames == 25
    assert m.precision == 1.0
    assert m.recall == 1.0
    assert m.f1 == 1.0
    assert m.fpr == 0.0
    assert m.fnr == 0.0
    assert m.specificity == 1.0
    assert m.accuracy == 1.0
    assert m.balanced_accuracy == 1.0
    assert m.hter == 0.0
    assert m.mcc == pytest.approx(1.0)
    assert m.predicted_speech_ratio == pytest.approx(0.4)
    assert m.truth_speech_ratio == pytest.approx(0.4)


def test_metrics_all_fp():
    m = metrics_from_counts(tp=0, fp=5, fn=0, tn=0)
    assert m.precision == 0.0
    assert m.recall is None
    assert m.f1 is None
    assert m.fpr == 1.0
    assert m.fnr is None
    assert m.specificity == 0.0
    assert m.accuracy == 0.0
    assert m.balanced_accuracy is None
    assert m.hter is None
    assert m.mcc is None


def test_metrics_all_fn():
    m = metrics_from_counts(tp=0, fp=0, fn=7, tn=0)
    assert m.precision is None
    assert m.recall == 0.0
    assert m.f1 is None
    assert m.fpr is None
    assert m.fnr == 1.0
    assert m.specificity is None
    assert m.accuracy == 0.0
    assert m.mcc is None


def test_metrics_no_positive_truth():
    m = metrics_from_counts(tp=0, fp=2, fn=0, tn=8)
    assert m.precision == 0.0
    assert m.recall is None
    assert m.f1 is None
    assert m.fpr == pytest.approx(0.2)
    assert m.specificity == pytest.approx(0.8)
    assert m.mcc is None


def test_metrics_no_predicted_positives():
    m = metrics_from_counts(tp=0, fp=0, fn=3, tn=7)
    assert m.precision is None
    assert m.recall == 0.0
    assert m.f1 is None
    assert m.fpr == 0.0
    assert m.fnr == 1.0
    assert m.mcc is None


def test_metrics_zero_tp_with_defined_precision_and_recall_gives_f1_zero():
    m = metrics_from_counts(tp=0, fp=3, fn=4, tn=5)
    assert m.precision == 0.0
    assert m.recall == 0.0
    assert m.f1 == 0.0
    assert m.mcc is not None and m.mcc < 0.0


def test_metrics_empty_arrays():
    counts = ConfusionCounts.from_arrays([], [])
    assert counts == ConfusionCounts(0, 0, 0, 0)
    m = counts.to_metrics()
    assert m.total_frames == 0
    assert m.precision is None
    assert m.recall is None
    assert m.f1 is None
    assert m.fpr is None
    assert m.fnr is None
    assert m.specificity is None
    assert m.accuracy is None
    assert m.balanced_accuracy is None
    assert m.hter is None
    assert m.mcc is None
    assert m.predicted_speech_ratio is None
    assert m.truth_speech_ratio is None


def test_length_mismatch_reports_both_lengths():
    with pytest.raises(ValueError, match="truth=3, predictions=2"):
        ConfusionCounts.from_arrays([True, False, True], [True, False])


def test_confusion_counts_add_and_validation():
    a = ConfusionCounts(1, 2, 3, 4)
    b = ConfusionCounts(5, 6, 7, 8)
    assert a + b == ConfusionCounts(6, 8, 10, 12)
    assert (a + b).total == 36
    with pytest.raises(ValueError, match="non-negative"):
        ConfusionCounts(-1, 0, 0, 0)
    with pytest.raises(TypeError, match="integer"):
        ConfusionCounts(True, 0, 0, 0)


def test_mcc_large_counts_no_overflow():
    scale = 10**100
    m = metrics_from_counts(tp=3 * scale, fp=1 * scale, fn=1 * scale, tn=5 * scale)
    expected = (15 - 1) / math.sqrt(4 * 4 * 6 * 6)
    assert m.mcc == pytest.approx(expected, rel=1e-12)


def test_count_pooling_differs_from_f1_averaging():
    # File 1: tiny clip (F1 = 1.0); File 2: huge clip (F1 = 0.2)
    c1 = ConfusionCounts(tp=1, fp=0, fn=0, tn=1)
    c2 = ConfusionCounts(tp=10, fp=40, fn=40, tn=10)
    pooled = (c1 + c2).to_metrics()
    macro = macro_average([c1.to_metrics(), c2.to_metrics()])
    assert macro["f1"]["mean"] == pytest.approx(0.6)
    assert macro["f1"]["n_files"] == 2
    assert pooled.f1 == pytest.approx(22 / (22 + 80))
    assert pooled.f1 != pytest.approx(macro["f1"]["mean"])


def test_macro_average_skips_undefined():
    m1 = metrics_from_counts(tp=0, fp=0, fn=0, tn=10)  # recall undefined
    m2 = metrics_from_counts(tp=4, fp=0, fn=1, tn=5)  # recall 0.8
    macro = macro_average([m1, m2])
    assert macro["recall"]["mean"] == pytest.approx(0.8)
    assert macro["recall"]["n_files"] == 1


def test_legacy_calculate_metrics_returns_zero_for_undefined():
    empty = calculate_metrics([], [])
    assert empty["precision"] == 0.0
    assert empty["recall"] == 0.0
    assert empty["f1"] == 0.0
    assert empty["false_positive_rate"] == 0.0
    assert empty["accuracy"] == 0.0
    total = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    add_counts(total, calculate_metrics([True, False], [True, True]))
    assert total == {"tp": 1, "fp": 1, "fn": 0, "tn": 0}


def test_accepts_numpy_arrays_and_coerces_int():
    t = np.asarray([1, 0, 1, 0], dtype=np.int32)
    p = np.asarray([1, 1, 0, 0], dtype=np.int32)
    assert ConfusionCounts.from_arrays(t, p) == ConfusionCounts(1, 1, 1, 1)
    tp, fp, fn, tn = confusion_counts(t.astype(bool), p.astype(bool))
    assert (tp, fp, fn, tn) == (1, 1, 1, 1)
