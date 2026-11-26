import numpy as np
import pytest

from rei.audio.normalize import normalize_audio, to_mono


def test_mono_audio_remains_unchanged():
    samples = np.array([0.1, 0.2, -0.3], dtype=np.float32)

    result = to_mono(samples)

    np.testing.assert_array_equal(result, samples)


def test_stereo_audio_converts_to_mono():
    samples = np.array(
        [[0.2, 0.4], [0.6, 0.8]],
        dtype=np.float32,
    )

    result = to_mono(samples)

    expected = np.array([0.3, 0.7], dtype=np.float32)

    assert result.ndim == 1
    np.testing.assert_allclose(result, expected)


def test_normalization_reaches_target_peak():
    samples = np.array([0.2, -0.4, 0.8], dtype=np.float32)

    result = normalize_audio(samples)

    assert np.max(np.abs(result)) == pytest.approx(0.95)


def test_silent_audio_remains_silent():
    samples = np.zeros(100, dtype=np.float32)

    result = normalize_audio(samples)

    np.testing.assert_array_equal(result, samples)


def test_invalid_audio_dimensions_are_rejected():
    samples = np.zeros((2, 2, 2), dtype=np.float32)

    with pytest.raises(ValueError):
        to_mono(samples)


def test_invalid_target_peak_is_rejected():
    samples = np.array([0.2, 0.4], dtype=np.float32)

    with pytest.raises(ValueError):
        normalize_audio(samples, target_peak=1.5)
