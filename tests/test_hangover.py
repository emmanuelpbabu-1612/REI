import pytest

from rei.postprocessing.hangover import apply_hangover


def test_hangover_extends_speech():
    predictions = [False, True, False, False, False]

    result = apply_hangover(predictions, hangover_frames=2)

    assert result == [False, True, True, True, False]


def test_hangover_resets_after_new_speech():
    predictions = [True, False, True, False, False]

    result = apply_hangover(predictions, hangover_frames=2)

    assert result == [True, True, True, True, True]


def test_hangover_zero_preserves_predictions():
    predictions = [False, True, False, True, False]

    result = apply_hangover(predictions, hangover_frames=0)

    assert result == predictions


def test_hangover_handles_empty_predictions():
    assert apply_hangover([], hangover_frames=2) == []


def test_hangover_rejects_negative_frames():
    with pytest.raises(ValueError):
        apply_hangover([True, False], hangover_frames=-1)
