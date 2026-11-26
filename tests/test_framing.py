import numpy as np
import pytest

from rei.audio.framing import frame_audio


def test_frame_count_without_overlap():
    samples = np.zeros(1600, dtype=np.float32)

    frames = frame_audio(samples, sample_rate=16000, frame_ms=20)

    assert len(frames) == 5


def test_frame_dimensions():
    samples = np.zeros(1600, dtype=np.float32)

    frames = frame_audio(samples, sample_rate=16000, frame_ms=20)

    assert all(len(frame.samples) == 320 for frame in frames)


def test_frame_overlap():
    samples = np.zeros(1600, dtype=np.float32)

    frames = frame_audio(
        samples,
        sample_rate=16000,
        frame_ms=20,
        overlap_ms=10,
    )

    assert len(frames) == 9
    assert frames[0].start_time == pytest.approx(0.0)
    assert frames[1].start_time == pytest.approx(0.01)


def test_frame_timestamps():
    samples = np.zeros(1600, dtype=np.float32)

    frames = frame_audio(samples, sample_rate=16000, frame_ms=20)

    assert frames[0].start_time == pytest.approx(0.0)
    assert frames[0].end_time == pytest.approx(0.02)
    assert frames[1].start_time == pytest.approx(0.02)
    assert frames[1].end_time == pytest.approx(0.04)


def test_incomplete_trailing_frame_is_discarded():
    samples = np.zeros(400, dtype=np.float32)

    frames = frame_audio(samples, sample_rate=16000, frame_ms=20)

    assert len(frames) == 1


def test_invalid_frame_duration_is_rejected():
    samples = np.zeros(1600, dtype=np.float32)

    with pytest.raises(ValueError):
        frame_audio(samples, sample_rate=16000, frame_ms=15)


def test_invalid_overlap_is_rejected():
    samples = np.zeros(1600, dtype=np.float32)

    with pytest.raises(ValueError):
        frame_audio(
            samples,
            sample_rate=16000,
            frame_ms=20,
            overlap_ms=20,
        )


def test_stereo_audio_is_rejected():
    samples = np.zeros((1600, 2), dtype=np.float32)

    with pytest.raises(ValueError):
        frame_audio(samples, sample_rate=16000)


def test_invalid_sample_rate_is_rejected():
    samples = np.zeros(1600, dtype=np.float32)

    with pytest.raises(ValueError):
        frame_audio(samples, sample_rate=0)
