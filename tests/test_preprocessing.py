import numpy as np
import pytest
import soundfile as sf

from rei.audio.preprocessing import preprocess_audio


def test_preprocess_mono_audio(tmp_path):
    sample_rate = 44100
    samples = np.random.default_rng(42).uniform(
        -0.5, 0.5, sample_rate
    ).astype(np.float32)

    audio_path = tmp_path / "mono.wav"
    sf.write(audio_path, samples, sample_rate)

    result = preprocess_audio(audio_path, target_rate=16000)

    assert result.sample_rate == 16000
    assert result.samples.ndim == 1
    assert len(result.samples) == 16000
    assert result.duration == pytest.approx(1.0)
    assert result.source_path == audio_path
    assert np.max(np.abs(result.samples)) == pytest.approx(0.95, abs=1e-4)


def test_preprocess_stereo_audio(tmp_path):
    sample_rate = 44100
    samples = np.random.default_rng(42).uniform(
        -0.5, 0.5, (sample_rate, 2)
    ).astype(np.float32)

    audio_path = tmp_path / "stereo.wav"
    sf.write(audio_path, samples, sample_rate)

    result = preprocess_audio(audio_path, target_rate=16000)

    assert result.sample_rate == 16000
    assert result.samples.ndim == 1
    assert len(result.samples) == 16000


def test_preprocess_preserves_silent_audio(tmp_path):
    sample_rate = 16000
    samples = np.zeros(sample_rate, dtype=np.float32)

    audio_path = tmp_path / "silent.wav"
    sf.write(audio_path, samples, sample_rate)

    result = preprocess_audio(audio_path)

    np.testing.assert_array_equal(
        result.samples,
        np.zeros(sample_rate, dtype=np.float32),
    )


def test_preprocess_missing_file():
    with pytest.raises(FileNotFoundError):
        preprocess_audio("missing_audio.wav")


def test_preprocess_invalid_target_rate(tmp_path):
    samples = np.zeros(16000, dtype=np.float32)
    audio_path = tmp_path / "audio.wav"
    sf.write(audio_path, samples, 16000)

    with pytest.raises(ValueError):
        preprocess_audio(audio_path, target_rate=0)


def test_preprocess_custom_target_peak(tmp_path):
    sample_rate = 16000
    samples = np.array([0.2, -0.4, 0.8, -0.1], dtype=np.float32)

    audio_path = tmp_path / "custom.wav"
    sf.write(audio_path, samples, sample_rate)

    result = preprocess_audio(audio_path, target_peak=0.8)

    assert np.max(np.abs(result.samples)) == pytest.approx(0.8, abs=1e-4)
