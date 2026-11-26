import pytest

from rei.postprocessing.smoothing import smooth_predictions


def test_smoothing_removes_isolated_speech_frame():
    predictions = [False, False, True, False, False]

    result = smooth_predictions(predictions, window_size=3)

    assert result == [False, False, False, False, False]


def test_smoothing_fills_single_frame_gap():
    predictions = [True, True, False, True, True]

    result = smooth_predictions(predictions, window_size=3)

    assert result == [True, True, True, True, True]


def test_smoothing_preserves_continuous_speech():
    predictions = [False, True, True, True, False]

    result = smooth_predictions(predictions, window_size=3)

    assert result == [False, True, True, True, False]


def test_smoothing_handles_empty_predictions():
    assert smooth_predictions([]) == []


def test_smoothing_rejects_even_window():
    with pytest.raises(ValueError):
        smooth_predictions([True, False], window_size=2)


def test_smoothing_rejects_zero_window():
    with pytest.raises(ValueError):
        smooth_predictions([True, False], window_size=0)
