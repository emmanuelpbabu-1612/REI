import numpy as np
import pytest

from rei.audio.resample import resample_audio


def test_resample_44100_to_16000():
    samples = np.zeros(44100, dtype=np.float32)

    result = resample_audio(samples, 44100, 16000)

    assert len(result) == 16000
    assert result.dtype == np.float32


def test_resample_16000_to_48000():
    samples = np.zeros(16000, dtype=np.float32)

    result = resample_audio(samples, 16000, 48000)

    assert len(result) == 48000


def test_same_sample_rate_returns_copy():
    samples = np.array([0.1, 0.2, 0.3], dtype=np.float32)

    result = resample_audio(samples, 16000, 16000)

    np.testing.assert_array_equal(result, samples)
    assert result is not samples


def test_empty_audio_is_rejected():
    samples = np.array([], dtype=np.float32)

    with pytest.raises(ValueError):
        resample_audio(samples, 16000, 48000)


def test_invalid_sample_rate_is_rejected():
    samples = np.zeros(100, dtype=np.float32)

    with pytest.raises(ValueError):
        resample_audio(samples, 0, 16000)


def test_stereo_audio_is_rejected():
    samples = np.zeros((100, 2), dtype=np.float32)

    with pytest.raises(ValueError):
        resample_audio(samples, 16000, 48000)


def test_non_finite_audio_is_rejected():
    samples = np.array([0.1, np.nan, 0.3], dtype=np.float32)

    with pytest.raises(ValueError):
        resample_audio(samples, 16000, 48000)
