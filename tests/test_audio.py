
import numpy as np
import pytest
import soundfile as sf

from rei.audio.io import load_audio


def test_load_mono_audio(tmp_path):
    sample_rate = 16000

    samples = np.random.uniform(
        -1, 1, sample_rate
    ).astype(np.float32)

    file_path = tmp_path / "mono.wav"
    sf.write(file_path, samples, sample_rate)

    audio = load_audio(file_path)

    assert audio.sample_rate == sample_rate
    assert audio.num_samples == sample_rate
    assert audio.num_channels == 1
    assert audio.duration == pytest.approx(1.0)


def test_load_stereo_audio(tmp_path):
    sample_rate = 16000

    samples = np.random.uniform(
        -1, 1, (sample_rate, 2)
    ).astype(np.float32)

    file_path = tmp_path / "stereo.wav"
    sf.write(file_path, samples, sample_rate)

    audio = load_audio(file_path)

    assert audio.num_channels == 2
    assert audio.num_samples == sample_rate


def test_missing_audio_file():
    with pytest.raises(FileNotFoundError):
        load_audio("nonexistent.wav")


def test_empty_audio_file(tmp_path):
    file_path = tmp_path / "empty.wav"

    sf.write(
        file_path,
        np.array([], dtype=np.float32),
        16000,
    )

    with pytest.raises(ValueError):
        load_audio(file_path)
