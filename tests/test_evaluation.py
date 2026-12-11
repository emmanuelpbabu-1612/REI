import pytest

from scripts.evaluate_vad import calculate_metrics


def test_calculate_metrics_basic():
    truth = [True, True, False, False]
    predictions = [True, False, True, False]

    metrics = calculate_metrics(truth, predictions)

    assert metrics["tp"] == 1
    assert metrics["fp"] == 1
    assert metrics["fn"] == 1
    assert metrics["tn"] == 1
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 0.5
    assert metrics["f1"] == 0.5
    assert metrics["false_positive_rate"] == 0.5
    assert metrics["accuracy"] == 0.5


def test_calculate_metrics_perfect_predictions():
    truth = [True, True, False, False]

    metrics = calculate_metrics(truth, truth)

    assert metrics["tp"] == 2
    assert metrics["fp"] == 0
    assert metrics["fn"] == 0
    assert metrics["tn"] == 2
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["false_positive_rate"] == 0.0
    assert metrics["accuracy"] == 1.0


def test_calculate_metrics_empty_input():
    metrics = calculate_metrics([], [])

    assert metrics["tp"] == 0
    assert metrics["fp"] == 0
    assert metrics["fn"] == 0
    assert metrics["tn"] == 0
    assert metrics["precision"] == 0.0
    assert metrics["recall"] == 0.0
    assert metrics["f1"] == 0.0
    assert metrics["false_positive_rate"] == 0.0
    assert metrics["accuracy"] == 0.0


def test_calculate_metrics_rejects_length_mismatch():
    with pytest.raises(ValueError, match="lengths do not match"):
        calculate_metrics([True, False], [True])
